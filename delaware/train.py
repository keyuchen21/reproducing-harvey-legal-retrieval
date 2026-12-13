"""Fit rank-16 LoRA on MiniLM, or use the shared TinyBERT training functions."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import random

from corpus import WORK, connect, read_candidates, read_split, validate
from embedding import build_index, device, embed, load_encoder

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CROSS = "cross-encoder/ms-marco-TinyBERT-L2-v2"
CROSS_REV = "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"


class LowRank(nn.Module):
    """A frozen projection plus a trainable low-rank update, with scale 1."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 16, bias=False, device=base.weight.device)
        self.up = nn.Linear(16, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.up(self.down(inputs))

    @torch.no_grad()
    def merge(self):
        self.base.weight.add_(self.up.weight @ self.down.weight)
        return self.base


def groups(con, records, excluded, hard=None, *, rng=None):
    """Optional negative sampling helper. The main experiment uses frozen IDs."""
    by_case = defaultdict(list)
    for idx, case in con.execute("SELECT id,cluster FROM chunks ORDER BY id"):
        if case not in excluded:
            by_case[case].append(idx)
    pool = list(by_case)
    rng = rng or random.Random(42)
    out = []
    for i, record in enumerate(records):
        positive, case, text = con.execute(
            "SELECT id,cluster,text FROM chunks WHERE opinion=? AND start=?",
            (str(record["opinion"]), record["start_token"]),
        ).fetchone()
        if case not in by_case or case != record["case"] or text != record["document"] or len(pool) < 9:
            raise ValueError("Invalid positive or insufficient distinct cases")
        used, candidates = {case}, [positive]
        if hard is not None:
            for idx in hard[i]:
                other = con.execute("SELECT cluster FROM chunks WHERE id=?", (idx,)).fetchone()[0]
                if other in by_case and other not in used:
                    candidates.append(idx)
                    used.add(other)
                if len(candidates) == 3:
                    break
            if len(candidates) != 3:
                raise ValueError("Need two distinct hard negatives")
        while len(candidates) < 9:
            other = rng.choice(pool)
            if other not in used:
                used.add(other)
                candidates.append(rng.choice(by_case[other]))
        out.append(candidates)
    return out


def fetch(con, ids):
    return [con.execute("SELECT text FROM chunks WHERE id=?", (int(i),)).fetchone()[0] for i in ids]


def fit_encoder(con, rows, candidates, *, output=WORK, kl_weight=1.0, passes=1,
                ordered=False, after_step=None, on_demand=False):
    """Keep the first document positive. Each query has its own eight negatives."""
    if not np.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("Expected a finite non-negative KL weight")
    if not isinstance(passes, int) or passes < 1:
        raise ValueError("Expected positive training passes")
    if not rows or len(rows) != len(candidates) or any(len(c) != 9 for c in candidates):
        raise ValueError("Each training row needs exactly nine document IDs")
    output.mkdir(exist_ok=True, parents=True)
    model = load_encoder()
    model.requires_grad_(False)
    projections = []
    for block in model[0].auto_model.encoder.layer:
        attn = block.attention
        for parent, attr in [(attn.self, "query"), (attn.self, "key"), (attn.self, "value"),
                             (attn.output, "dense"), (block.intermediate, "dense"), (block.output, "dense")]:
            setattr(parent, attr, LowRank(getattr(parent, attr)))
            projections.append((parent, attr))
    if len(projections) != 36:
        raise ValueError("Unexpected MiniLM architecture")
    model.eval()  # Disable dropout. Autograd still follows the LoRA paths.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    if on_demand:
        frozen = load_encoder().eval().requires_grad_(False)
    else:
        base = np.load(output / "index-base.npy", mmap_mode="r")

    order = list(range(len(rows))) if ordered else random.Random(42).sample(range(len(rows)), len(rows))
    batches = [order[step:step + 8] for step in range(0, len(order), 8)]
    history = []
    for batch in batches * passes:
        optimizer.zero_grad()
        losses = []
        for i in batch:
            ids = candidates[i]
            texts = fetch(con, ids)
            q = embed(model, [rows[i]["question"]])
            docs = embed(model, texts)
            if on_demand:
                anchors = embed(frozen, texts).half().float()
            else:
                anchors = torch.tensor(base[ids], device=model.device, dtype=torch.float32)
            reference = F.normalize(anchors, dim=1)
            # Retrieval objective. Column zero is the source document.
            logits = q @ docs.T / 0.05
            ce = -logits.log_softmax(dim=1)[0, 0]
            # Local approximation to document regularization using nine frozen anchors.
            teacher = (reference @ reference.T / 0.2).softmax(dim=1)
            student = (docs @ reference.T / 0.2).log_softmax(dim=1)
            kl = F.kl_div(student, teacher, reduction="batchmean")
            loss = ce + kl_weight * kl
            (loss / len(batch)).backward()
            losses.append(torch.stack((ce.detach(), kl.detach())))
        optimizer.step()
        avg = torch.stack(losses).mean(0).tolist()
        if not np.isfinite(avg).all():
            raise ValueError("Non-finite training loss")
        history.append(dict(step=len(history) + 1, ce=avg[0], kl=avg[1]))
        if after_step is not None:
            after_step(model, history)
        if len(history) % 5 == 0 or len(history) == 1:
            print(history[-1], flush=True)
    for parent, attr in projections:
        setattr(parent, attr, getattr(parent, attr).merge())
    model.save_pretrained(str(output / "embedder"))
    (output / "embedding-history.json").write_text(json.dumps(history, indent=2))


def cross_scores(model, tok, questions, docs, *, windows=False):
    if windows:
        # Repeat the question for each window of a long passage. Keep the best score.
        pairs = tok(questions, docs, padding=True, truncation="only_second", stride=64,
                    max_length=512, return_overflowing_tokens=True, return_tensors="pt")
        mapping = pairs.pop("overflow_to_sample_mapping")
        counts = torch.bincount(mapping, minlength=len(questions)).tolist()
        if not all(counts) or mapping.tolist() != sorted(mapping.tolist()):
            raise ValueError("Unexpected tokenizer window order")
        logits = model(**pairs.to(model.device)).logits[:, 0]
        return torch.stack([v.max() for v in logits.split(counts)])
    inputs = tok(questions, docs, padding=True, truncation=True, max_length=512,
                 return_tensors="pt").to(model.device)
    return model(**inputs).logits[:, 0]


def load_cross(tuned=False, *, model_dir=WORK):
    path = str(model_dir / "reranker") if tuned else CROSS
    rev = None if tuned else CROSS_REV
    tok = AutoTokenizer.from_pretrained(path, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(path, revision=rev)
    return model.to(device()), tok


def fit_cross(con, rows, candidates, *, output=WORK, windows=False):
    if not rows or len(rows) != len(candidates) or any(len(c) != 9 for c in candidates):
        raise ValueError("Each training row needs exactly nine document IDs")
    output.mkdir(exist_ok=True, parents=True)
    model, tok = load_cross()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6)
    rng = random.Random(42)
    history = []
    for epoch in range(7):
        order = rng.sample(range(len(rows)), len(rows))
        for offset in range(0, len(rows), 4):
            batch = order[offset:offset + 4]
            questions = [rows[i]["question"] for i in batch for _ in range(9)]
            documents = fetch(con, [idx for i in batch for idx in candidates[i]])
            logits = cross_scores(model, tok, questions, documents, windows=windows).view(len(batch), 9)
            loss = F.softplus(logits[:, 1:] - logits[:, :1]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(loss.item())
        print(epoch + 1, len(history), np.mean(history[-((len(rows) + 3) // 4):]), flush=True)
    if not np.isfinite(history).all():
        raise ValueError("Non-finite training loss")
    model.save_pretrained(output / "reranker")
    tok.save_pretrained(output / "reranker")
    (output / "rerank-history.json").write_text(json.dumps(history))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["embed"])
    parser.add_argument("--smoke", action="store_true", help="One update, eight queries, no full index")
    args = parser.parse_args()
    out = WORK / "smoke" if args.smoke else WORK
    if (out / "embedder").exists() or (out / "embedding-history.json").exists():
        raise FileExistsError("An encoder already exists. Save it elsewhere before training again.")
    torch.set_num_threads(4)
    with closing(connect()) as con:
        validate(con)
        rows, candidates = read_split("train", con), read_candidates()
        if args.smoke:
            rows, candidates = rows[:8], candidates[:8]
        else:
            build_index(False)
        torch.manual_seed(42)
        fit_encoder(con, rows, candidates, output=out, ordered=True, on_demand=args.smoke)


if __name__ == "__main__":
    main()
