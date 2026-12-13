"""Mine two hard negatives, train TinyBERT, and reorder the locked top 100.

The two high-scoring negatives are weak labels. No model judge is called.
"""
import argparse
import hashlib
import json
import re
import sqlite3

import numpy as np
import torch

from embedding import embed, load_encoder
from train import cross_scores, fetch, fit_cross, load_cross


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ordered_ids(scores, k):
    """Break ties at the cutoff by chunk ID."""
    if len(scores) < k or not np.isfinite(scores).all():
        raise ValueError("Invalid score vector")
    threshold = np.partition(scores, -k)[-k]
    ids = np.flatnonzero(scores >= threshold)
    return ids[np.argsort(-scores[ids], kind="stable")[:k]].tolist()


def signature(doc):
    body = " ".join(doc.partition("\n")[2].casefold().split())
    if len(body) < 100 or ("no opinion found" in body and "view source material" in body):
        return None
    words = re.findall("[a-z0-9]+", body)
    return body, set(zip(*(words[i:] for i in range(5))))


def duplicate(sig, earlier):
    if sig is None:
        return True
    body, grams = sig
    for other, prior in earlier:
        if body == other:
            return True
        if min(len(grams), len(prior)) >= 50 and len(grams & prior) >= 0.8 * len(grams | prior):
            return True
    return False


@torch.inference_mode()
def retrieve(rows, model_dir, index, tuned, k):
    model = load_encoder(tuned, model_dir=model_dir).eval()
    vecs = np.load(index, mmap_mode="r")
    if vecs.shape != (136800, 384):
        raise ValueError("The expected collection contains 136,800 chunks")
    for start in range(0, len(rows), 32):
        questions = [r["question"] for r in rows[start:start+32]]
        scores = embed(model, questions).cpu().numpy() @ vecs.T
        for row in scores:
            yield ordered_ids(row, k)


def mine(con, rows, groups, blocked, model_dir, index):
    """Keep six random documents from each audited group; mine within the same index."""
    cases = [r[0] for r in con.execute("SELECT cluster FROM chunks ORDER BY id")]
    ranked = retrieve(rows, model_dir, index, True, 300)
    output = []
    for row, group, ids in zip(rows, groups, ranked, strict=True):
        if len(group) != 9 or cases[group[0]] != row["case"]:
            raise ValueError("Bad positive or input order")
        base = group[:7]
        used = {cases[i] for i in base}
        docs = fetch(con, base)
        if len(used) != 7 or not used.isdisjoint(blocked) or docs[0] != row["document"]:
            raise ValueError("Positive mismatch, repeated case or held-out input")
        earlier = [sig for doc in docs if (sig := signature(doc)) is not None]
        hard = []
        for i in ids:
            if cases[i] in used or cases[i] in blocked:
                continue
            sig = signature(fetch(con, [i])[0])
            if duplicate(sig, earlier):
                continue
            hard.append(i)
            used.add(cases[i])
            earlier.append(sig)
            if len(hard) == 2:
                break
        if len(hard) != 2:
            raise ValueError("Too few distinct hard negatives")
        output.append([base[0], *hard, *base[1:]])
    return output


def fit(con, rows, groups, blocked, model_dir, index, out, *, frozen=None):
    if len(rows) != 1000 or len({r["case"] for r in rows}) != 1000:
        raise ValueError("Expected 1,000 distinct training cases")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "reranker").exists() or (out / "rerank-history.json").exists():
        raise FileExistsError("Existing reranker. Use a fresh output directory.")
    torch.set_num_threads(4)
    if frozen is None:
        candidates = mine(con, rows, groups, blocked, model_dir, index)
    else:
        if digest(frozen) != "d1ac6540f1dd7a82258e817e95fd53565d7873149344ac8ee58e6379be9faaf0":
            raise ValueError("Wrong frozen reranker candidate file")
        candidates = read(frozen)
    cases = [r[0] for r in con.execute("SELECT cluster FROM chunks ORDER BY id")]
    for group, ids, row in zip(groups, candidates, rows, strict=True):
        if (len(ids) != 9 or len({cases[i] for i in ids}) != 9 or
                not blocked.isdisjoint(cases[i] for i in ids) or
                group[:7] != ids[:1] + ids[3:] or cases[ids[0]] != row["case"]):
            raise ValueError("Unexpected positive, repeated case or held-out negative")
    save(out / "rerank-candidates.json", candidates)
    print("Prepared 2,000 cross-case hard negatives.", flush=True)
    torch.manual_seed(42)
    fit_cross(con, rows, candidates, output=out, windows=True)
    history = read(out / "rerank-history.json")
    if len(history) != 1750 or not np.isfinite(history).all():
        raise ValueError("Training did not complete")
    save(out / "rerank-manifest.json", {
        "updates": len(history), "seed": 42, "negatives": "2 mined + 6 random",
        "encoder_sha256": digest(model_dir / "embedder/model.safetensors"),
        "index_sha256": digest(index),
        "candidates_sha256": digest(out / "rerank-candidates.json"),
        "reranker_sha256": digest(out / "reranker/model.safetensors"),
    })


@torch.inference_mode()
def rerank(con, test, pool, model_dir, tuned):
    if set(pool) != {r["case"] for r in test}:
        raise ValueError("Candidate pool does not match the evaluation queries")
    model, tok = load_cross(tuned, model_dir=model_dir)
    model.eval()
    output = {}
    for row in test:
        hits = pool[row["case"]]
        if len(hits) != 100 or len({h["chunk"] for h in hits}) != 100:
            raise ValueError("Each query must have 100 unique candidates")
        scores = []
        for start in range(0, 100, 20):
            docs = fetch(con, [h["chunk"] for h in hits[start:start+20]])
            scores.extend(cross_scores(model, tok, [row["question"]]*len(docs), docs, windows=True).tolist())
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite cross-encoder score")
        scored = [dict(h, score=s) for h, s in zip(hits, scores, strict=True)]
        output[row["case"]] = sorted(scored, key=lambda h: (-h["score"], h["chunk"]))
    return output


if __name__ == "__main__":
    from corpus import DB, INPUTS, WORK, read_split, read_candidates, blocked_cases
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", action="store_true",
                        help="Use the reference hard negatives instead of mining them again")
    args = parser.parse_args()
    db = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)
    train = read_split("train", db)
    blocked = blocked_cases()
    if not all(r["case"] in blocked for r in read_split("test", db)):
        raise ValueError("Missing test exclusion")
    meta = read(WORK / "index-tuned.json")
    if meta["checkpoint"] != digest(WORK / "embedder/model.safetensors"):
        raise ValueError("The document index and encoder must share a checkpoint")
    fit(db, train, read_candidates(), blocked, WORK, WORK / "index-tuned.npy", WORK,
        frozen=INPUTS / "rerank-candidates.json" if args.frozen else None)
