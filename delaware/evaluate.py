"""Build a pseudonymous ranking trace. Does not write case texts or queries."""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from replay import SYSTEMS, evaluate, read_trace, table


def pack(test, runs, grades):
    """Numbers are local to one query. A case can have multiple different chunks."""
    queries = {r["case"] for r in test}
    if not set(grades) <= queries or set(runs) != set(SYSTEMS):
        raise ValueError("Wrong queries or systems")
    for ranked in runs.values():
        if set(ranked) != queries:
            raise ValueError("Runs must use the same query set")
    for n, row in enumerate(test, 1):
        q = row["case"]
        cases, indices, chunks, orders = {}, {}, [], {}

        def key(case):
            return cases.setdefault(case, f"c{len(cases)}")

        for name in SYSTEMS:
            order = []
            for hit in runs[name][q]:
                entry = [key(hit["case"]), hit["tokens"]]
                idx = indices.setdefault(hit["chunk"], len(chunks))
                if idx == len(chunks):
                    chunks.append(entry)
                elif chunks[idx] != entry:
                    raise ValueError("Chunk metadata differs across systems")
                order.append(idx)
            orders[name] = order
        result = dict(id=f"q{n:03}", gold={key(q): 2}, chunks=chunks, orders=orders)
        if q in grades:
            result["graded"] = {key(case): grade for case, grade in grades[q].items()}
        yield result


def export(path, test, runs, grades):
    data = pack(test, runs, grades)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in data:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    rows = read_trace(tmp)
    print(table(evaluate(rows)))
    tmp.replace(path)


def main():
    from tokenizers import Tokenizer
    from corpus import DB, INPUTS, WORK, TOKENIZER, read_split
    from rerank import digest, read, rerank, retrieve

    con = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)
    test = read_split("test", con)
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    meta = read(WORK / "rerank-manifest.json")
    for field, filename in (("encoder_sha256", "embedder/model.safetensors"),
                            ("index_sha256", "index-tuned.npy"),
                            ("reranker_sha256", "reranker/model.safetensors")):
        if meta[field] != digest(WORK / filename):
            raise ValueError("Model or index changed since training")
    info = {}

    def chunk(i):
        if i not in info:
            case, text = con.execute("SELECT cluster,text FROM chunks WHERE id=?", (i,)).fetchone()
            length = len(tok.encode(text, add_special_tokens=False).ids)
            info[i] = dict(case=case, chunk=i, tokens=length)
        return info[i]

    runs = {}
    for label in ("base", "tuned"):
        ids = retrieve(test, WORK, WORK / f"index-{label}.npy", label == "tuned", 100)
        pool = {r["case"]: [chunk(i) for i in order]
                for r, order in zip(test, ids, strict=True)}
        runs[label + "_only"] = pool
        runs[label + "_base"] = rerank(con, test, pool, WORK, False)
    runs["tuned_tuned"] = rerank(con, test, runs["tuned_only"], WORK, True)
    export(WORK / "local.jsonl", test, runs, read(INPUTS / "graded.json"))


if __name__ == "__main__":
    main()
