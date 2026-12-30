"""Run the two HTTP servers sequentially. Write measurements outside the checkout."""

import argparse
import contextlib
import json
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from tokenizers import Tokenizer

from d3loom.assets import GGUF, VISION, acquire
from d3loom.protocol import MODEL, pixels, prompt

from .cases import choice, corpus, image, invalid, length_case, request

KFD = Path("/sys/class/kfd/kfd/proc")
BUSY = Path("/sys/class/drm/card1/device/gpu_busy_percent")


def as_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def fetch(port, data=None, path="/health", timeout=120):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = time.perf_counter_ns()
        if data is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST",
                "/v1/systemone" if path == "/health" else path,
                data,
                {"Content-Type": "application/json"},
            )
        res = conn.getresponse()
        raw = res.read()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        return res.status, json.loads(raw), elapsed
    finally:
        conn.close()


def number(path):
    try:
        return int(path.read_text())
    except (ValueError, OSError):
        return None


def monitor(pid, stats, stop):
    # KFD attributes on an APU report per-process GPU allocations backed by
    # system RAM. Do not add them to resident host memory.
    proc = KFD / str(pid)
    while not stop.is_set():
        amount = sum(number(p) or 0 for p in proc.glob("vram_*"))
        stats["kfd_bytes"] = max(stats["kfd_bytes"], amount)
        own = any(number(p) for p in proc.glob("stats_*/cu_occupancy"))
        other = any(
            number(p) for p in KFD.glob("*/stats_*/cu_occupancy") if p.parent.parent != proc
        )
        stats["active_samples"] += int(own)
        stats["other_active_samples"] += int(other)
        stats["samples"] += 1
        stop.wait(0.01)


def command(kind, port, args):
    if kind == "loom":
        return [
            sys.executable,
            "-m",
            "d3loom.server",
            "--models",
            str(args.models),
            "--port",
            str(port),
        ]
    return [
        args.llama,
        "-m",
        str(args.models / GGUF),
        "--mmproj",
        str(args.models / VISION),
        "-c",
        "8192",
        "-b",
        "8192",
        "-ub",
        "8192",
        "-np",
        "1",
        "-ngl",
        "all",
        "--device",
        "ROCm0",
        "--mmproj-device",
        "ROCm0",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-warmup",
        "--verbosity",
        "4",
        "--alias",
        MODEL,
    ]


@contextlib.contextmanager
def server(kind, args, stats):
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    with tempfile.TemporaryFile() as log:
        stats.update(
            kfd_bytes=0,
            samples=0,
            active_samples=0,
            other_active_samples=0,
            pre_start_busy_percent=number(BUSY),
        )
        start = time.monotonic()
        proc = subprocess.Popen(command(kind, port, args), stdout=log, stderr=subprocess.STDOUT)
        stop = threading.Event()
        watcher = threading.Thread(target=monitor, args=(proc.pid, stats, stop))
        watcher.start()
        try:
            while time.monotonic() - start < 120:
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1600:])
                try:
                    if fetch(port, timeout=1)[0] == 200:
                        break
                except (OSError, HTTPException):
                    pass
                time.sleep(0.02)
            else:
                raise TimeoutError("server readiness timeout")
            stats["ready_ms"] = (time.monotonic() - start) * 1000
            yield port
            if kind == "loom":
                health = fetch(port)[1]
                if not health["launches"] or health["target"] != "gfx1151":
                    raise RuntimeError("missing GPU launches")
                stats["gpu"] = health
            status = Path(f"/proc/{proc.pid}/status").read_text()
            stats["rss_peak_kib"] = int(re.search(r"VmHWM:\s+(\d+)", status)[1])
        finally:
            stop.set()
            watcher.join()
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if kind == "llama":
            log.seek(0)
            report = log.read().decode(errors="replace")
            for flag in (
                "offloaded 25/25 layers to GPU",
                "using ROCm0 backend",
                "decision model type: vllm-d3",
                "prompt cache is disabled",
            ):
                if flag not in report:
                    raise RuntimeError("baseline missing evidence: " + flag)
            cached = list(map(int, re.findall(r"cached n_tokens = (\d+)", report)))
            if not cached or max(cached) or "truncated = 1" in report:
                raise RuntimeError("cache/truncation check failed")
            stats["gpu"] = dict(
                layers=25,
                vision="ROCm0",
                cache_checks=len(cached),
                build=re.search(r"build (\d+ \(\w+\))", report)[1],
            )


def wait_for_idle(deadline):
    # APU-wide busy counters include unrelated engines. Inspect process-level
    # KFD compute occupancy instead. Do not modify any other client.
    quiet = 0
    while quiet < 20:
        if time.monotonic() >= deadline:
            raise TimeoutError("no quiet KFD window")
        busy = any(number(p) for p in KFD.glob("*/stats_*/cu_occupancy"))
        quiet = 0 if busy else quiet + 1
        time.sleep(0.05)


def verify_tokenizers(root, port):
    # Check the host-rendered prompt (image positions represented by pad
    # tokens) against llama.cpp's GGUF tokenizer. This is untimed.
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    codes = json.loads((root / "decision_config.json").read_text())["codes"]
    count = 0
    for item in corpus().values():
        images = list(map(pixels, item.get("images", [])))
        for q in item["questions"].values():
            _, (ids, _, _, _) = prompt(tok, codes, item["state"], q, images)
            text = tok.decode(ids, skip_special_tokens=False)
            code, value, _ = fetch(
                port,
                as_json(dict(content=text, add_special=False, parse_special=True)),
                path="/tokenize",
            )
            if code != 200 or value.get("tokens") != ids:
                raise ValueError("GGUF and HF prompt tokenizers disagree")
            count += 1
    return count


def run(args):
    acquire(args.models)
    inputs = {k: as_json(v) for k, v in corpus().items()}
    runs = []
    deadline = time.monotonic() + args.wait
    iteration = retries = 0
    while iteration < args.rounds:
        order = list(inputs)
        random.Random(iteration + 395).shuffle(order)
        for kind in ("llama", "loom"):
            if args.wait:
                wait_for_idle(deadline)
            print(f"round {iteration + 1} {kind}", flush=True)
            stats, samples = {}, {}
            run = dict(engine=kind, round=iteration, stats=stats, samples=samples)
            with server(kind, args, stats) as port:
                for key in ("en", "red"):
                    code, _, ms = fetch(port, inputs[key])
                    if code != 200:
                        raise RuntimeError(f"first {key} returned {code}")
                    stats["first_" + key + "_ms"] = ms
                for key in order:
                    code, value, ms = fetch(port, inputs[key])
                    if code != 200:
                        raise RuntimeError(f"{key} HTTP {code}: {str(value)[:200]}")
                    samples[key] = dict(ms=ms, response=value)
                if iteration == 0 and args.edges:
                    if kind == "llama":
                        stats["tokenizer_checks"] = verify_tokenizers(args.models, port)
                    extra = {
                        "max_choice": request(
                            "Bin 217", q=choice("Which bin?", *map(str, range(255)))
                        ),
                        "one_option": request("Only", q=choice("Choose", "only")),
                        "max_length": length_case(8192 - 97),
                        "over_length": length_case(8193 - 97),
                        "resize": dict(
                            corpus()["left"],
                            images=[image("white", size=(301, 267), circle="left")],
                        ),
                        **invalid(),
                    }
                    run["edges"] = {}
                    for key, item in extra.items():
                        code, value, ms = fetch(port, as_json(item))
                        run["edges"][key] = dict(
                            status=code, ms=ms, response=value if code == 200 else None
                        )
                        print(key, code, value.get("usage"), round(ms, 2), flush=True)
            if args.wait and (not stats["kfd_bytes"] or not stats["active_samples"]):
                raise RuntimeError("KFD allocation/activity counters unavailable")
            print(stats, flush=True)
            runs.append(run)
            time.sleep(0.5)
        if args.wait and any(
            r["stats"]["other_active_samples"] > 0.02 * r["stats"]["samples"] for r in runs[-2:]
        ):
            print("Other KFD clients active in >2% of samples, retrying entire pair", flush=True)
            del runs[-2:]
            retries += 1
            continue
        iteration += 1
        args.out.write_text(
            json.dumps(dict(rejected_pairs=retries, runs=runs), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--llama", default="/usr/bin/llama-server")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument(
        "--edges", action="store_true", help="extra limits and negative probes in round one"
    )
    parser.add_argument(
        "--wait",
        type=int,
        default=0,
        help="KFD idle filter with this many seconds total budget, Linux only",
    )
    run(parser.parse_args())
