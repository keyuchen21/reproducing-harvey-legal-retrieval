"""Reproduce a supervised in-benchmark MiniLM experiment on 12 MLEB tasks.

'python mleb/run.py split' regenerates the full grouped split without fitting.
'smoke', 'smoke12' and 'run' each train from the same base model. All modes
require a prior explicit download using sources.py. Training runs offline.
"""
import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from statistics import mean

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from sentence_transformers import SentenceTransformer
from torch import nn
from transformers import AutoTokenizer

if __package__:
    from .sources import (BASE, LOCAL, MANIFEST, MODEL, REV, SMOKE_TASKS,
                          check_sources, read_rows, tasks_for)
else:
    from sources import (BASE, LOCAL, MANIFEST, MODEL, REV, SMOKE_TASKS,
                         check_sources, read_rows, tasks_for)

SEED = 42
LENGTH = 192  # Match the prior local MiniLM evaluation.
# Roughly half of each task, rounded to a feasible grouped split.
# Consumer contracts has only groups of 2 and 4, hence 98, not 99.
QUOTA = {
    "legal-rag-bench": 50,
    "bar-exam-qa": 59,
    "scalr": 60,
    "echr-retrieval": 100,
    "singaporean-judicial-keywords": 251,
    "gdpr-holdings-retrieval": 251,
    "uk-legislative-long-titles": 39,
    "australian-tax-guidance-retrieval": 56,
    "irish-legislative-summaries": 251,
    "contractual-clause-retrieval": 23,
    "license-tldr-retrieval": 33,
    "consumer-contracts-qa": 98,
}


def inputs(tokenizer, rows):
    """Group examples by what MiniLM actually sees, including truncation."""
    keys = list(rows)
    encoded = tokenizer([rows[k].strip() for k in keys], max_length=LENGTH, truncation=True)
    return dict(zip(keys, map(tuple, encoded["input_ids"]), strict=True))


def grouped_holdout(query_keys, doc_keys, gold, quota, rng):
    # Connect queries sharing either an encoded question or a positive document.
    by_input = defaultdict(set)
    for qid, positives in gold.items():
        by_input[query_keys[qid]].add(qid)
        for doc in positives:
            by_input[doc_keys[doc]].add(qid)
    groups = []
    seen = set()
    for qid in sorted(gold):
        if qid in seen:
            continue
        group, todo = set(), {qid}
        while todo:
            q = todo.pop()
            group.add(q)
            for key in [query_keys[q], *(doc_keys[d] for d in gold[q])]:
                todo.update(by_input[key] - group)
        seen.update(group)
        groups.append(group)
    rng.shuffle(groups)
    # Select whole components. Preserve the exact quota without splitting pairs.
    choices = {0: set()}
    for group in groups:
        for size in sorted(choices, reverse=True):
            n = size + len(group)
            if n <= quota and n not in choices:
                choices[n] = choices[size] | group
        if quota in choices:
            return choices[quota]
    raise ValueError(f"No feasible grouped holdout of size {quota}")


def split(tasks, smoke=False):
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    training, examples, holdout, counts = [], [], {}, {}
    train_keys, test_keys = set(), set()
    for task in tasks:
        name = task["name"]
        rng = random.Random(f"{SEED}-{name}")
        digests = task["sha256"]
        questions = {str(r["_id"]): r["text"] for r in read_rows(task, "queries")}
        docs = {str(r["_id"]): ((r.get("title") or "") + " " + r["text"]).strip()
                for r in read_rows(task, "corpus")}
        gold = defaultdict(set)
        for row in read_rows(task, "default"):
            if float(row["score"]) != 1:
                raise ValueError("This proxy expects the pinned binary positive qrels")
            gold[str(row["query-id"])].add(str(row["corpus-id"]))
        if questions.keys() != gold.keys():
            raise ValueError(f"{name}: missing query labels")
        qkeys, dkeys = inputs(tokenizer, questions), inputs(tokenizer, docs)
        test = grouped_holdout(qkeys, dkeys, gold, QUOTA[name], rng)
        train = sorted(gold.keys() - test)
        reserved = {qkeys[q] for q in test} | {dkeys[d] for q in test for d in gold[q]}
        test_keys.update(reserved)
        pool = {k: d for d, k in dkeys.items() if k not in reserved}
        # Draw exactly the same candidates in both modes, saving only a subset
        # for the smoke check. Never move any held-out item into training.
        selected = set(random.Random(SEED).sample(train, 8)) if smoke else set(train)
        for q in train:
            positives = {dkeys[d] for d in gold[q]}
            # One positive per query. No other relevant doc can be its negative.
            pos = rng.choice(sorted(gold[q]))
            negative_pool = [d for k, d in pool.items() if k not in positives and k != qkeys[q]]
            negative = rng.sample(negative_pool, 8)
            if q not in selected:
                continue
            train_keys.add(qkeys[q])
            train_keys.update(positives)
            train_keys.update(dkeys[d] for d in negative)
            training.append(dict(task=name, query_id=q, positive=pos, negatives=negative))
            examples.append((questions[q], [docs[d] for d in [pos, *negative]]))
        if smoke:
            test = random.Random(SEED).sample(sorted(test), 4)
        holdout[name] = dict(revision=task["revision"], query_ids=sorted(test))
        counts[name] = dict(train=len(selected), test=len(test), docs=len(docs), sha256=digests)
    if not train_keys.isdisjoint(test_keys):
        raise ValueError("Held-out query or positive overlaps a training input")
    if smoke:
        names = SMOKE_TASKS if len(tasks) == len(SMOKE_TASKS) else set(QUOTA)
        ntrain, ntest = 8 * len(names), 4 * len(names)
    else:
        names, ntrain, ntest = set(QUOTA), 1264, 1271
    if set(holdout) != names or len(training) != ntrain or sum(c["test"] for c in counts.values()) != ntest:
        raise ValueError("Unexpected MLEB version or split size")
    metadata = dict(protocol="local-grouped-mleb-proxy-v1", base=BASE, revision=REV, seed=SEED,
                    max_length=LENGTH, train=ntrain, test=ntest, overlap_input_ids=0,
                    smoke=smoke, tasks=counts)
    return examples, {"train.json": training, "holdout.json": holdout, "split.json": metadata}


def freeze(out, files, label):
    """Check the original split fingerprints, then persist IDs without raw text."""
    expected = MANIFEST["split_sha256"][label]
    output = {}
    for name, data in files.items():
        encoded = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != expected[name]:
            raise ValueError(f"Regenerated {label}/{name} differs from the reference split")
        path = out / name
        if path.exists() and path.read_bytes() != encoded:
            raise ValueError(f"Conflicting prior split at {path}. Move the old output first.")
        output[path] = encoded
    out.mkdir(exist_ok=True, parents=True)
    for path, data in output.items():
        path.write_bytes(data)


class LowRank(nn.Module):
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


def train(model, examples, out):
    # Start at the pinned MiniLM checkpoint without any Delaware fine-tuning.
    docs = list(dict.fromkeys(d for _, candidates in examples for d in candidates))
    index = {d: i for i, d in enumerate(docs)}
    refs = model.encode(docs, batch_size=48, normalize_embeddings=True,
                        convert_to_tensor=True).detach().float().clone()
    model.requires_grad_(False)
    projections = []
    for block in model[0].auto_model.encoder.layer:
        attn = block.attention
        for parent, attr in [(attn.self, "query"), (attn.self, "key"), (attn.self, "value"),
                             (attn.output, "dense"), (block.intermediate, "dense"), (block.output, "dense")]:
            setattr(parent, attr, LowRank(getattr(parent, attr)))
            projections.append((parent, attr))
    assert len(projections) == 36
    model.eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    history = []
    order = random.Random(SEED).sample(examples, len(examples))
    for step in range(0, len(order), 8):
        batch = order[step:step+8]
        documents = [d for _, candidates in batch for d in candidates]
        x = model.tokenize([q for q, _ in batch] + documents)
        optimizer.zero_grad()
        z = model({k: v.to(model.device) for k, v in x.items()})["sentence_embedding"]
        q = z[:len(batch)].unsqueeze(1)
        d = z[len(batch):].reshape(len(batch), 9, -1)
        anchors = refs[[index[doc] for doc in documents]].reshape_as(d)
        logits = (q @ d.transpose(1, 2)) / 0.05
        ce = -logits.log_softmax(-1)[:, 0, 0].mean()
        # Same local document-anchor KL convention as the Delaware run.
        teacher = (anchors @ anchors.transpose(1, 2) / 0.2).softmax(-1)
        student = (d @ anchors.transpose(1, 2) / 0.2).log_softmax(-1)
        kl = torch.nn.functional.kl_div(student, teacher, reduction="none").sum(-1).mean()
        (ce + kl).backward()
        optimizer.step()
        history.append(dict(step=len(history)+1, ce=ce.item(), kl=kl.item()))
        if len(history) % 20 == 0:
            print(history[-1], flush=True)
    assert len(history) == math.ceil(len(examples)/8) and all(math.isfinite(h["ce"] + h["kl"]) for h in history)
    for parent, attr in projections:
        setattr(parent, attr, getattr(parent, attr).merge())
    model.save_pretrained(str(out / "embedder"))
    (out / "history.json").write_text(json.dumps(history, indent=2))


def evaluate(task, model, query_ids):
    """Rank the full task corpus. Ties follow the pinned source file order."""
    corpus = read_rows(task, "corpus")
    ids = [str(r["_id"]) for r in corpus]
    texts = [((r.get("title") or "") + " " + r["text"]).strip() for r in corpus]
    selected = set(query_ids)
    rows = [r for r in read_rows(task, "queries") if str(r["_id"]) in selected]
    labels = defaultdict(dict)
    for row in read_rows(task, "default"):
        labels[str(row["query-id"])][str(row["corpus-id"])] = float(row["score"])
    if len(rows) != len(query_ids) or not selected <= labels.keys():
        raise ValueError(f"Missing or duplicate queries in {task['name']}")

    def encode(items):
        return model.encode(items, batch_size=48, normalize_embeddings=True,
                            convert_to_tensor=True).detach().float().cpu()

    def dcg(values):
        return sum(gain / math.log2(i + 2) for i, gain in enumerate(values))

    documents = encode(texts)
    queries = encode([r["text"] for r in rows])
    scores = []
    for start in range(0, len(rows), 64):
        similarities = queries[start:start+64] @ documents.T
        ranking = similarities.argsort(dim=1, descending=True, stable=True)[:, :10]
        for row, top in zip(rows[start:start+64], ranking.tolist(), strict=True):
            gold = labels[str(row["_id"])]
            ideal = dcg(sorted(gold.values(), reverse=True)[:10])
            scores.append(dcg([gold.get(ids[i], 0) for i in top]) / ideal)
    return dict(task=task["name"], revision=task["revision"], queries=len(rows),
                documents=len(ids), ndcg10=sum(scores) / len(scores))


def run(tasks, examples, holdout, out):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    def load(path):
        model = SentenceTransformer(str(path), device=device, local_files_only=True)
        model.max_seq_length = LENGTH
        return model

    train(load(MODEL), examples, out)
    ntest = sum(len(t["query_ids"]) for t in holdout.values())
    results = dict(smoke=ntest == 4 * len(tasks), query_count=ntest, device=device)
    for label, path in [("base", MODEL), ("tuned", out / "embedder")]:
        model = load(path)
        scores = []
        for task in tasks:
            row = evaluate(task, model, holdout[task["name"]]["query_ids"])
            print(label, row["task"], row["ndcg10"], flush=True)
            scores.append(row)
        if sum(r["queries"] for r in scores) != ntest:
            raise ValueError("Incomplete evaluation")
        results[label] = dict(tasks=scores, macro_ndcg10=mean(r["ndcg10"] for r in scores),
                              micro_ndcg10=sum(r["ndcg10"] * r["queries"] for r in scores) / ntest)
    for key in ("macro_ndcg10", "micro_ndcg10"):
        print(key, results["base"][key], results["tuned"][key])
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "smoke12", "split", "run"))
    parser.add_argument("--split-only", action="store_true",
                        help="Verify a smoke or full split without training")
    args = parser.parse_args()
    smoke = args.stage in ("smoke", "smoke12")
    label = args.stage if smoke else "full"
    tasks = tasks_for(label)
    check_sources(tasks)
    out = LOCAL / "runs" / label
    examples, files = split(tasks, smoke=smoke)
    freeze(out, files, label)
    print(len(tasks), "tasks,", len(examples), "train,", files["split.json"]["test"],
          "held out, reference hashes match", flush=True)
    if args.stage != "split" and not args.split_only:
        run(tasks, examples, files["holdout.json"], out)


if __name__ == "__main__":
    main()
