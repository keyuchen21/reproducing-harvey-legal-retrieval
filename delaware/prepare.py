"""Build a pinned, read-only-for-training Delaware corpus without shipping opinions."""
import argparse
from contextlib import closing
from datetime import date
import gzip
import json
import sqlite3
import subprocess

from tokenizers import Tokenizer
from corpus import DB, SOURCE, TOKENIZER, WORK, connect, digest, validate

DATA_REV = "580d64358204360c7e8b2ff5a190188183e66179"
TOKENIZER_REV = "70cddd3786bb2d033367b1d67646ea9fdc2aa5b9"
DATA_URL = f"https://huggingface.co/datasets/docketx/us-caselaw-de/resolve/{DATA_REV}/data/{SOURCE.name}"
TOKENIZER_URL = f"https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/resolve/{TOKENIZER_REV}/tokenizer.json"
SOURCE_SHA = "abd46655c931f5902f036756497b8213357c782ae395da8e1ea5034ed1f3d9cf"
TOKENIZER_SHA = "797410dfb649a5b9ba92bc4fef7dbf4022d00e73de6867c4ac199a8846439421"


def ensure(path, url, expected, download):
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Place {path.name} in delaware/work/ or run prepare.py --download")
        tmp = path.with_suffix(path.suffix + ".partial")
        try:
            subprocess.run(["curl", "-fSL", "--retry", "3", url, "-o", str(tmp)], check=True)
            if digest(tmp) != expected:
                raise ValueError(f"Downloaded {path.name} has an unexpected SHA-256")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    elif digest(path) != expected:
        raise ValueError(f"Check the revision and SHA-256 of {path.name}")


def iter_chunks(source, tokenizer):
    tokenizer.no_truncation()
    tokenizer.no_padding()
    chunk_id = 0
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            cluster = row["extra"].get("cluster_id")
            if not all((row["date"], row["text"].strip(), cluster)):
                continue
            if date.fromisoformat(row["date"]) >= date(2024, 3, 1):
                continue
            offsets = tokenizer.encode(row["text"], add_special_tokens=False).offsets
            header = f'{row["title"]} | {row["court"]} | {row["date"]}\n'
            for start in range(0, len(offsets), 750):
                end = min(len(offsets), start + 1000)
                text = header + row["text"][offsets[start][0]:offsets[end - 1][1]]
                yield chunk_id, str(cluster), str(row["extra"]["cl_opinion_id"]), start, text
                chunk_id += 1
                if end == len(offsets):
                    break


def build(con, source=SOURCE, tokenizer=TOKENIZER):
    con.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, cluster TEXT, opinion TEXT, start INTEGER, text TEXT)")
    rows = iter_chunks(source, Tokenizer.from_file(str(tokenizer)))
    con.executemany("INSERT INTO chunks VALUES(?,?,?,?,?)", rows)
    con.execute("CREATE INDEX cluster_index ON chunks(cluster)")
    con.execute("CREATE UNIQUE INDEX source_location ON chunks(opinion, start)")
    con.commit()
    validate(con)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned source and tokenizer")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even when a local database exists")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    ensure(TOKENIZER, TOKENIZER_URL, TOKENIZER_SHA, args.download)
    if DB.is_file() and not args.rebuild:
        with closing(connect()) as con:
            validate(con)
        return
    ensure(SOURCE, DATA_URL, SOURCE_SHA, args.download)
    temp = DB.with_suffix(".building")
    temp.unlink(missing_ok=True)
    try:
        with closing(sqlite3.connect(temp)) as con:
            build(con)
        temp.replace(DB)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
