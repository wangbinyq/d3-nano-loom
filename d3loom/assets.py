"""Fetch immutable public inputs, or verify an existing directory without network."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

GGUF = "d3-nano-Q8_0.gguf"
VISION = "mmproj-d3-nano-F16.gguf"
GG = ("vllm-sr/d3-nano-GGUF", "56a4b83f62b792430b36cfb3a02d47fe328068de")
HF = ("vllm-sr/d3-nano", "8198c9f763b046605b2f4827b4999971fa2c92c4")
FILES = {
    GGUF: (GG, 2552361920, "fd4fac76e7b139d4afc4806f18df23a9fe585a03e02df77e671cd1840846d61b"),
    VISION: (GG, 668227200, "e216b720fa749f3c5d6208779bb6be18dbfef3f1887c9e7f3a6b98b7350fb58e"),
    "tokenizer.json": (
        HF,
        12807982,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
    "decision_config.json": (
        HF,
        5502,
        "9175a0f42d5886def9c8429fdf8b0be58a3c97d106b94520e2ac38fe326302bf",
    ),
}


def check(file, name):
    _, size, expected = FILES[name]
    if file.stat().st_size != size:
        raise ValueError(f"size mismatch for {name}")
    with file.open("rb") as fp:
        actual = hashlib.file_digest(fp, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")


def acquire(root, download=False):
    if download:
        root.mkdir(exist_ok=True, parents=True)
    for name, ((repo, revision), _, _) in FILES.items():
        file = root / name
        if not file.exists() and download:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with tempfile.NamedTemporaryFile(dir=root) as tmp:
                subprocess.run(["curl", "-fL", "--retry", "4", url], stdout=tmp, check=True)
                check(Path(tmp.name), name)
                file.hardlink_to(tmp.name)
        else:
            check(file, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true", help="offline verification only")
    args = parser.parse_args()
    acquire(args.directory, not args.verify)
    for key, (_, _, digest) in FILES.items():
        print(digest, key)
