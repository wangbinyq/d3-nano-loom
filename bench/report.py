"""Reduce the local measurements to a shareable table with no prompts or logs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cases import corpus


def require(ok, message):
    if not ok:
        raise ValueError(message)


def distribution(v):
    if v["type"] == "noul":
        return {"false": 1 - v["noul"], "true": v["noul"]}
    return v["probabilities"]


def compare(a, b, tag):
    require(a["usage"] == b["usage"] and a["usage"]["output_tokens"] == 0, tag + " token mismatch")
    require(list(a["answers"]) == list(b["answers"]), tag + " question mismatch")
    for key, x in a["answers"].items():
        y = b["answers"][key]
        p, q = distribution(x), distribution(y)
        require(x["type"] == y["type"] and list(p) == list(q), tag + " schema mismatch")
        require(x.get("legend") == y.get("legend"), tag + " score legend mismatch")
        for ans, prob in ((x, p), (y, q)):
            require(
                all(0 <= v <= 1 for v in prob.values()) and abs(sum(prob.values()) - 1) < 1e-6, tag
            )
            if ans["type"] == "score":
                expected = sum(int(i) * v for i, v in prob.items())
                require(abs(ans["score"] - expected) < 1e-6, tag + " invalid score")
            if ans["type"] == "choice":
                require(ans["choice"] == max(prob, key=prob.get), tag + " invalid choice")
        yield dict(
            question=key,
            kind=x["type"],
            llama_top=max(p, key=p.get),
            loom_top=max(q, key=q.get),
            prob_abs=[abs(p[i] - q[i]) for i in p],
            score_abs=abs(x["score"] - y["score"]) if "score" in x else None,
        )


def quantiles(values):
    median, tail = np.percentile(values, [50, 95], method="linear")
    return dict(n=len(values), p50=round(float(median), 4), p95=round(float(tail), 4))


def correct(values):
    prob = [v for r in values for v in r["prob_abs"]]
    scores = [r["score_abs"] for r in values if r["score_abs"] is not None]
    return dict(
        questions=len(values),
        matched=sum(r["loom_top"] == r["llama_top"] for r in values),
        options=len(prob),
        prob_mae=sum(prob) / len(prob),
        max_prob_abs=max(prob),
        scores=len(scores),
        score_mae=sum(scores) / len(scores) if scores else None,
        max_score_abs=max(scores, default=None),
    )


def summarize(data):
    runs = data["runs"]
    require(runs and len(runs) % 2 == 0, "incomplete pair")
    inputs = corpus()
    groups = dict(
        all=list(inputs),
        text=[k for k, v in inputs.items() if "images" not in v],
        image=[k for k, v in inputs.items() if "images" in v],
        single_short=[
            k
            for k, v in inputs.items()
            if "images" not in v
            and len(v["questions"]) == 1
            and k not in ("mid", "long", "longer", "many")
        ],
    )
    result = dict(
        rounds=len(runs) // 2, rejected_pairs=data["rejected_pairs"], startup={}, warm={}, cases={}
    )
    diffs = defaultdict(list)
    for a, b in zip(runs[::2], runs[1::2]):
        require(
            (a["engine"], b["engine"]) == ("llama", "loom") and a["round"] == b["round"],
            "pair order",
        )
        require(
            list(a["samples"]) == list(b["samples"]) and a["samples"].keys() == inputs.keys(),
            "missing samples",
        )
        for name, item in a["samples"].items():
            x, y = item["response"], b["samples"][name]["response"]
            require(list(x["answers"]) == list(inputs[name]["questions"]), name)
            diffs[name].extend(compare(x, y, name))
    for engine in ("llama", "loom"):
        stats = [r["stats"] for r in runs if r["engine"] == engine]
        result["startup"][engine] = {
            **{
                k: quantiles([s[k] for s in stats])
                for k in ("ready_ms", "first_en_ms", "first_red_ms")
            },
            "max_kfd_mib": max(s["kfd_bytes"] for s in stats) / 2**20,
            "max_rss_mib": max(s["rss_peak_kib"] for s in stats) / 1024,
            **{
                k: sum(s[k] for s in stats)
                for k in ("samples", "active_samples", "other_active_samples")
            },
            "pre_start_busy_percent": [s["pre_start_busy_percent"] for s in stats],
            "gpu": stats[0]["gpu"],
        }
    for label, names in [*groups.items(), *((name, [name]) for name in inputs)]:
        line = {}
        for engine in ("llama", "loom"):
            samples = [
                run["samples"][name] for run in runs if run["engine"] == engine for name in names
            ]
            ms = [sample["ms"] for sample in samples]
            tokens = sum(s["response"]["usage"]["input_tokens"] for s in samples)
            seconds = sum(ms) / 1000
            line[engine] = dict(
                ms=quantiles(ms),
                requests_s=len(samples) / seconds,
                tokens_s=tokens / seconds,
                tokens=tokens,
            )
        line["p50_ratio"] = line["llama"]["ms"]["p50"] / line["loom"]["ms"]["p50"]
        line["throughput_ratio"] = line["loom"]["requests_s"] / line["llama"]["requests_s"]
        line["agreement"] = correct([r for k in names for r in diffs[k]])
        if label in groups:
            result["warm"][label] = line
        else:
            # One pair of distributions for inspection. Agreement above uses every run.
            for run in runs[:2]:
                engine = run["engine"]
                line[engine]["first_answers"] = run["samples"][label]["response"]["answers"]
            for engine in ("llama", "loom"):
                observations = [r["samples"][label] for r in runs if r["engine"] == engine]
                line[engine]["per_round_ms"] = [s["ms"] for s in observations]
                line[engine]["tokens_per_request"] = observations[0]["response"]["usage"][
                    "input_tokens"
                ]
                probabilities = defaultdict(list)
                for obs in observations:
                    for key, ans in obs["response"]["answers"].items():
                        for k, p in distribution(ans).items():
                            probabilities[(key, k)].append(p)
                line[engine]["max_repeat_span"] = max(
                    max(v) - min(v) for v in probabilities.values()
                )
            result["cases"][label] = line
    return result


def boundaries(data):
    out = {}
    for a, b in zip(data["runs"][::2], data["runs"][1::2]):
        if "edges" not in a:
            continue
        out["tokenizer_checks"] = a["stats"].get("tokenizer_checks")
        out["rejected_pairs"] = data["rejected_pairs"]
        out["other_active_samples"] = [r["stats"]["other_active_samples"] for r in (a, b)]
        for key, x in a["edges"].items():
            y = b["edges"][key]
            row = dict(llama=x["status"], loom=y["status"])
            if x["status"] == y["status"] == 200:
                row["input_tokens"] = x["response"]["usage"]["input_tokens"]
                row["agreement"] = correct(list(compare(x["response"], y["response"], key)))
                row["llama_ms"] = x["ms"]
                row["loom_ms"] = y["ms"]
            out[key] = row
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--edges", type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.measurements.read_text()))
    if args.edges:
        result["boundaries"] = boundaries(json.loads(args.edges.read_text()))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
