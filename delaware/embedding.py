"""Windowed MiniLM encoding and resumable cosine indices for Delaware."""
import argparse
from contextlib import closing
import json
import os

from corpus import DB, WORK, connect, digest

# Set before importing the model libraries. Offline users can reuse their regular cache.
if os.environ.get("HF_HUB_OFFLINE") != "1":
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))

import numpy as np
import torch
from torch.nn import functional as F
from sentence_transformers import SentenceTransformer

BASE = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_encoder(tuned=False, *, model_dir=WORK):
    if tuned:
        path = model_dir / "embedder"
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError("Run delaware/train.py embed first")
        return SentenceTransformer(str(path), device=device())
    return SentenceTransformer(BASE, revision=REV, device=device())


def embed(model, texts):
    """Encode short windows, then weight each by its non-special token count."""
    tok = model.tokenizer
    batch = tok(texts, padding=True, truncation=True, max_length=512,
                return_tensors="pt", return_overflowing_tokens=True)
    mapping = batch.pop("overflow_to_sample_mapping").tolist()
    features = {k: v.to(model.device) for k, v in batch.items()}
    weights = (features["attention_mask"].sum(1) - tok.num_special_tokens_to_add(False)).clamp_min(1)
    vectors = model(features)["sentence_embedding"].float() * weights[:, None]
    counts = np.bincount(mapping, minlength=len(texts)).tolist()
    pooled = torch.stack([chunk.sum(0) for chunk in vectors.split(counts)])
    return F.normalize(pooled, dim=1)


def save_metadata(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value))
    temp.replace(path)


@torch.inference_mode()
def build_index(tuned, *, model_dir=WORK, db=DB):
    """Existing partial indices can resume only with the same encoder weights."""
    with closing(connect(db)) as con:
        n = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if n != 136800:
            raise ValueError("Run delaware/prepare.py to validate the source corpus")
        label = "tuned" if tuned else "base"
        prefix = model_dir / f"index-{label}"
        checkpoint = digest(model_dir / "embedder/model.safetensors") if tuned else REV
        meta, dest = prefix.with_suffix(".json"), prefix.with_suffix(".npy")
        expected = {"rows": n, "checkpoint": checkpoint}
        if dest.exists() and meta.exists() and json.loads(meta.read_text()) == expected:
            if np.load(dest, mmap_mode="r").shape == (n, 384):
                return
        model = load_encoder(tuned, model_dir=model_dir).eval()
        part = prefix.with_suffix(".partial.npy")
        progress = prefix.with_suffix(".progress")
        resume = json.loads(progress.read_text()) if progress.exists() else {}
        start = resume.get("next", 0) if resume.get("checkpoint") == checkpoint and part.exists() else 0
        matrix = np.lib.format.open_memmap(part, mode="r+" if start else "w+",
                                           dtype=np.float16, shape=(n, 384))
        cursor = con.execute("SELECT id,text FROM chunks WHERE id>=? ORDER BY id", (start,))
        while rows := cursor.fetchmany(16):
            ids, texts = zip(*rows)
            stop = ids[-1] + 1
            matrix[ids[0]:stop] = embed(model, list(texts)).cpu().numpy()
            if stop % 1024 == 0 or stop == n:
                matrix.flush()
                save_metadata(progress, {"next": stop, "checkpoint": checkpoint})
                print(label, stop, n, flush=True)
        del matrix
        part.replace(dest)
        save_metadata(meta, expected)
        progress.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuned", action="store_true", help="Index the fine-tuned encoder")
    build_index(parser.parse_args().tuned)
