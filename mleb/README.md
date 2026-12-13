# Fine-tuning one embedder across 12 legal retrieval tasks

Can a single embedding model improve across several legal collections? We started from the public [MiniLM-L6-v2 checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), mixed 1,264 training queries from 12 tasks and trained one adapter. We then evaluated each of the 1,271 held-out queries against the full document collection for its own task. This experiment runs independently of Delaware training and uses the embedder alone.

**No DeepSeek API key is required.** The questions and relevance labels come from the public Massive Legal Embedding Benchmark (MLEB). The download command fetches data and model files from Hugging Face. Training and scoring run locally. There is no question generator or fallback language model in this experiment.

## Results

In the [reference run](reference.json), NDCG@10 increased on 11 of the 12 tasks. NDCG@10 gives more credit to relevant documents near the top of the first ten results. Higher scores are better.

| How we average NDCG@10 | Base | Fine-tuned | Change |
|---|---:|---:|---:|
| Equal weight per task (macro) | 0.5323 | 0.5621 | +0.0298 |
| Equal weight per query (micro) | 0.5446 | 0.5903 | +0.0457 |

| Task | Held-out queries | Documents | Base | Fine-tuned | Change |
|---|---:|---:|---:|---:|---:|
| legal-rag-bench | 50 | 4,876 | 0.2461 | 0.2559 | +0.0098 |
| bar-exam-qa | 59 | 116 | 0.3199 | 0.3532 | +0.0333 |
| scalr | 60 | 523 | 0.5896 | 0.6292 | +0.0396 |
| echr-retrieval | 100 | 200 | 0.0676 | 0.0990 | +0.0313 |
| singaporean-judicial-keywords | 251 | 500 | 0.3868 | 0.5016 | +0.1148 |
| gdpr-holdings-retrieval | 251 | 500 | 0.7265 | 0.7619 | +0.0354 |
| uk-legislative-long-titles | 39 | 78 | 0.8079 | 0.8388 | +0.0309 |
| australian-tax-guidance-retrieval | 56 | 105 | 0.6721 | 0.6750 | +0.0029 |
| irish-legislative-summaries | 251 | 500 | 0.6916 | 0.7355 | +0.0439 |
| contractual-clause-retrieval | 23 | 90 | 0.7149 | 0.7277 | +0.0128 |
| license-tldr-retrieval | 33 | 65 | 0.5215 | 0.5296 | +0.0080 |
| consumer-contracts-qa | 98 | 82 | 0.6430 | 0.6373 | -0.0057 |

Changes use unrounded scores. The largest gain came on Singaporean judicial keywords. Its 251 questions account for roughly one fifth of the query average, but only one twelfth of the task average. That difference in weighting helps explain why the two averages moved by different amounts.

### How this compares with Harvey

[Harvey's study](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) reported a rise from 0.826 to 0.865 across 12 tasks and 1,271 held-out queries. We matched those counts using the tasks in [MLEB v3](https://github.com/isaacus-dev/mleb/tree/v3.0.0) except LEXam. We chose our own query IDs and report both averages because we could not verify the authors' exact split or weighting.

We trained on a portion of the public benchmark. Compare the base and tuned models **within this split**. These scores do not establish leaderboard performance or transfer to unseen jurisdictions. One training run also leaves uncertainty about the effect of changing seeds.

## Reproduce the experiment

Run the commands from the repository root.

### Check the saved numbers offline

Python 3.12 and its standard library are sufficient for this check. The tests verify task revisions, counts and both averages from the saved per-task scores. They do not run inference.

```sh
python3 -B -m unittest discover -s mleb
```

### Try two training steps

Use a Python 3.12 virtual environment and make sure `curl` is available. Dependency installation and the first download need network access. The two-task download uses about 95 MB, including the model.

```sh
python -m pip install -r requirements.txt
python mleb/sources.py download --smoke
python mleb/run.py smoke
```

This small run uses UK legislative long titles and contractual clause retrieval. Each contributes eight training questions and four held-out questions. It checks that data loading, splitting, optimization and evaluation work together. With just eight test queries, an unchanged score is entirely possible.

### Train on all 12 tasks

The complete inputs occupy about 151 MB. The downloader reuses files whose SHA-256 hashes already match. The optional `verify` step checks 36 data files and 10 model files without network access.

```sh
python mleb/sources.py download
python mleb/sources.py verify
python mleb/run.py run
```

Choose a mode according to how much of the experiment you want to run. Each mode works independently after you download the required files.

| Mode after `python mleb/run.py` | Training queries | Held-out queries | Updates | Output directory |
|---|---:|---:|---:|---|
| `smoke` | 16 | 8 | 2 | `mleb/.local/runs/smoke/` |
| `smoke12` | 96 | 48 | 12 | `mleb/.local/runs/smoke12/` |
| `split` | 1,264 | 1,271 | 0 | `mleb/.local/runs/full/` |
| `run` | 1,264 | 1,271 | 158 | `mleb/.local/runs/full/` |

Append `--split-only` to either smoke command to verify its split without training. Each training run starts from the base model and writes `embedder/`, `history.json` and `results.json`. Move an earlier output directory aside before rerunning if you want to retain it. The script uses Apple MPS when available and otherwise uses CPU. Floating-point differences can swap nearly tied candidates.

## Follow one query through the code

1. **Verify the sources.** [sources.json](sources.json) pins the model, task repositories, file hashes and reference digests for each split. [sources.py](sources.py) keeps downloads under `mleb/.local/`. See the listed upstream repositories for data sources and terms.
2. **Keep shared examples together.** In [run.py](run.py), `inputs` tokenizes questions and documents with a 192-token limit. Even different strings can produce the same truncated input. Within each task, `grouped_holdout` connects queries that share a tokenized question or labeled document. A shuffle seeded by the task name and 42 selects entire groups for the holdout. A final cross-task check rejects any identical training input that appears as a held-out question or positive document. This check can still miss paraphrases and related material.
3. **Build the nine candidates.** For each training query, `split` chooses one labeled positive and eight random negatives with distinct tokenized inputs. It excludes all labeled positives for that query and reserved holdout inputs. Some unlabeled documents may still be relevant. The script saves candidate IDs in `train.json`, held-out IDs in `holdout.json` and provenance in `split.json`. It checks all three hashes before training.
4. **Learn a ranking.** In `train`, rank-16 LoRA adapters update 36 projections across six MiniLM layers. One epoch at eight queries per batch and a learning rate of 5e-5 gives 158 updates. Cross-entropy rewards scoring the positive above the other eight candidates, with temperature 0.05. A second term penalizes changes in how each document scores against the nine frozen base vectors. This local KL approximation uses temperature 0.2 and weight 1.
5. **Search the full collection.** In `evaluate`, each document is its title followed by its body, truncated to 192 tokens. Both models search the same 7,635 documents across 12 separate collections. The code sorts by cosine similarity, resolves exact ties in source-file order and scores the top ten with binary relevance labels. The two averages above summarize the same query scores.
