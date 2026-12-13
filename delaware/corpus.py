"""Recover the frozen questions and evidence from locally prepared source material."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
WORK = HERE / "work"
DB = WORK / "corpus.sqlite3"
TOKENIZER = WORK / "tokenizer.json"
SOURCE = WORK / "opinions-2026-06-30.jsonl.gz"

# Hash the logical rows, independent of SQLite version or physical page layout.
CORPUS_SHA = "002ba949a24986dbb67cd7a574e629fd3510d83d8ef3bdef645bb3571a6fa769"
INPUT_HASHES = {
    "train.jsonl": "cb6b20c05220d8d0724a6cfdd336915de624927d88d3f9937bf9dd777d42a6ad",
    "test.jsonl": "b6468f3c7bc839cfb445507c0426f499b670fd4eec760d849f42276909e2d736",
    "candidates.json": "0cd2d628dab23a513ebfe9ab4b87180e0a74033a429b5befa7a4e96ac1aa71d8",
    "blocked.json": "d053f10a80de7511a7ee1d0f9e5a36d27ef318e21c8fefed4bc519d98d5d3315",
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_input(filename):
    text = (INPUTS / filename).read_text(encoding="utf-8")
    if text_hash(text) != INPUT_HASHES[filename]:
        raise ValueError(f"Unexpected contents in inputs/{filename}")
    return text


def connect(path=DB):
    if not path.is_file():
        raise FileNotFoundError("Run delaware/prepare.py before reading the corpus")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def read_split(name, con=None):
    """Restore exact text in memory. Spans are half-open Python character offsets."""
    if name not in ("train", "test"):
        raise ValueError("Expected train or test")
    if con is None:
        with closing(connect()) as db:
            return read_split(name, db)
    records = []
    for number, line in enumerate(read_input(name + ".jsonl").splitlines(), 1):
        row = json.loads(line)
        match = con.execute(
            "SELECT cluster, text FROM chunks WHERE opinion=? AND start=?",
            (str(row["opinion"]), row["start_token"]),
        ).fetchone()
        if not match or match[0] != row["case"]:
            raise ValueError(f"{name} row {number} has no matching source chunk")
        document = match[1]
        spans = row.get("question_spans", [])
        question = row["question"].format(*(document[a:b] for a, b in spans))
        start, end = row["evidence_span"]
        evidence = " ".join(document.split())[start:end]
        for field, text in [("question", question), ("document", document), ("evidence", evidence)]:
            if not text or text_hash(text) != row[field + "_sha256"]:
                raise ValueError(f"{name} row {number} has a mismatched {field}")
        row.update(document=document, question=question, evidence=evidence)
        records.append(row)
    return records


def read_candidates():
    return json.loads(read_input("candidates.json"))


def blocked_cases():
    return set(json.loads(read_input("blocked.json")))


def validate(con):
    """Check every candidate against the original ordering and source exclusions."""
    hasher = hashlib.sha256()
    cases = []
    for row in con.execute("SELECT id, cluster, opinion, start, text FROM chunks ORDER BY id"):
        if row[0] != len(cases):
            raise ValueError("Chunk IDs must be consecutive, starting at 0")
        cases.append(row[1])
        hasher.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    if hasher.hexdigest() != CORPUS_SHA:
        raise ValueError("Source text, chunk IDs or segmentation differ from the frozen corpus")
    train, test = read_split("train", con), read_split("test", con)
    candidates, blocked = read_candidates(), blocked_cases()
    if (len(train), len(test), len(candidates), len(blocked)) != (1000, 99, 1000, 151):
        raise ValueError("Unexpected split sizes")
    if len({r["case"] for r in train + test}) != 1099 or not all(r["case"] in blocked for r in test):
        raise ValueError("Invalid held-out cases")
    for i, (r, ids) in enumerate(zip(train, candidates), 1):
        if len(ids) != 9 or not all(0 <= idx < len(cases) for idx in ids):
            raise ValueError(f"Invalid chunk IDs on row {i}")
        group = {cases[idx] for idx in ids}
        positive = con.execute("SELECT id FROM chunks WHERE opinion=? AND start=?",
                               (str(r["opinion"]), r["start_token"])).fetchone()[0]
        if ids[0] != positive or len(group) != 9 or not blocked.isdisjoint(group):
            raise ValueError(f"Invalid positive or negative cases on row {i}")
    print(f"Verified {len(cases):,} chunks, {len(set(cases)):,} cases, "
          f"{len(train)} training queries, {len(test)} tests and {8 * len(train):,} negative slots.")
