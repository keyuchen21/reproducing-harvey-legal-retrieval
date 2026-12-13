"""Explicitly fetch or verify the pinned MiniLM files and MLEB data.

Only the 'download' command is allowed to access the network. Both modes
check all SHA-256 digests, including those of previously downloaded files.
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE / ".local"
MANIFEST = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
BASE = MANIFEST["model"]["repo"]
REV = MANIFEST["model"]["revision"]
MODEL = LOCAL / "model" / REV
SMOKE_TASKS = {"uk-legislative-long-titles", "contractual-clause-retrieval"}


def tasks_for(stage):
    return [task for task in MANIFEST["tasks"]
            if stage != "smoke" or task["name"] in SMOKE_TASKS]


def data_path(task, part):
    return LOCAL / "data" / task["revision"] / (part + ".jsonl")


def read_rows(task, part):
    with data_path(task, part).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(tasks):
    for name, digest in MANIFEST["model"]["sha256"].items():
        yield MODEL / name, f"https://huggingface.co/{BASE}/resolve/{REV}/{name}", digest
    for task in tasks:
        prefix = f"https://huggingface.co/datasets/{task['repo']}/resolve/{task['revision']}"
        for part, digest in task["sha256"].items():
            name = task.get("filename", "{part}.jsonl").format(part=part)
            yield data_path(task, part), f"{prefix}/{name}", digest


def check_sources(tasks, *, download=False):
    for path, url, expected in files(tasks):
        if path.exists() and sha256(path) == expected:
            continue
        if not download:
            raise ValueError(f"Missing or changed file {path}. Run 'python mleb/sources.py download'.")
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Fetching", path.relative_to(LOCAL), flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / "download"
            subprocess.run(
                ["curl", "-q", "--fail", "--silent", "--show-error", "--location",
                 "--proto", "=https", "--retry", "3", "--connect-timeout", "30",
                 "--max-time", "600", "--output", str(tmp), url],
                check=True,
            )
            if sha256(tmp) != expected:
                raise ValueError(f"SHA-256 mismatch for {url}. Local file left untouched.")
            tmp.replace(path)
    print(f"Verified MiniLM and {len(tasks)} tasks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "verify"))
    parser.add_argument("--smoke", action="store_true", help="Only the two smallest-run tasks")
    args = parser.parse_args()
    check_sources(tasks_for("smoke" if args.smoke else "full"),
                  download=args.action == "download")
