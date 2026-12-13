# Fine-tuning a retriever and reranker on Delaware opinions

MiniLM searches 136,800 chunks of court opinions and returns 100 candidates per question. TinyBERT reads each candidate alongside the question and reorders those same 100 chunks. If MiniLM misses every chunk of a case, TinyBERT cannot recover it.

**You do not need a DeepSeek key.** We used DeepSeek Flash to generate and check the training questions before releasing this project. We saved the accepted questions, the locations of the supporting passages and the candidate IDs. Training reads those records and runs locally. None of these commands reads `DEEPSEEK_API_KEY`, calls a generation service or switches to another language model when a key is missing.

## Choose a starting point

Run all commands from the repository root. Use Python 3.12 for the examples.

| Goal | What runs | What you need |
|---|---|---|
| Recompute the reported scores | Python scores the saved rankings | Standard library only |
| Inspect one training update | MiniLM trains on eight questions | Public corpus, tokenizer, model and Python dependencies |
| Train and evaluate all five configurations | MiniLM and TinyBERT train locally, then score 99 questions | Same inputs plus TinyBERT, two full document indexes and time for training |
| Review candidate cases | A script reconstructs the text for human review | Prepared corpus and bundled case IDs |

### Recompute the scores offline

```sh
python3 replay.py
python3 replay.py --graded
python3 replay.py --budget 8000
```

The first command reads [the reference rankings](../results/delaware.jsonl) and scores 99 questions, each with one known source case. The second uses 19 positive question–case labels across four questions from a machine-grading pilot. The third cuts the reading budget to 8,000 tokens. Only recall changes with this budget. All three commands leave the ranking order intact.

### Prepare the corpus and try one update

The following commands use a virtual environment on macOS or Linux. The first run needs network access and `curl` for the public downloads. Training uses Apple MPS when available and otherwise runs on the CPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python delaware/prepare.py --download
python delaware/train.py embed --smoke
```

The smoke run takes the first eight questions, computes the original MiniLM embeddings for their 72 candidate slots on demand and makes one optimizer update. It skips building a full document index. Open `delaware/work/smoke/embedding-history.json` to inspect the loss before that update. The cross-entropy term `ce` measures how well the model picks the source chunk. The document penalty `kl` starts near zero because the LoRA adapter initially adds zero to the base weights.

### Run the full experiment

After preparing the corpus, you may skip the smoke run. The full experiment starts from the original MiniLM weights either way. Keep the virtual environment active.

```sh
python delaware/train.py embed
python delaware/embedding.py --tuned
python delaware/rerank.py
python delaware/evaluate.py
python replay.py --trace delaware/work/local.jsonl
```

| Step | What to look for under `delaware/work/` |
|---|---|
| Train MiniLM | `index-base.npy` holds the base document vectors. `embedder/` holds the merged model. `embedding-history.json` has 125 updates. |
| Rebuild the index | `index-tuned.npy` contains the same 136,800 chunks encoded by the tuned model. Queries and documents now use matching weights. |
| Train TinyBERT | `rerank-candidates.json` records the training groups. Check `rerank-history.json` for 1,750 updates and `rerank-manifest.json` for file hashes. |
| Evaluate | [evaluate.py](evaluate.py) creates `local.jsonl` with all five rankings for each question. Pass this path to [replay.py](../replay.py) to score your own run. |

**To hold the training negatives fixed**, replace the third command with `python delaware/rerank.py --frozen`. This uses the [reference candidate IDs](inputs/rerank-candidates.json) and still trains all TinyBERT parameters. Choose one mode per run.

Index creation can resume from a saved checkpoint. Training stops if it finds an existing model or training history at the destination. To preserve a completed experiment before starting another, move its outputs to a separate location. Most of the work comes from encoding the full collection twice and training the reranker.

## How the corpus is reconstructed

[prepare.py](prepare.py) downloads missing source files only with `--download`. For a local build, put the following two files in `delaware/work/` and run `python delaware/prepare.py`. If a database exists, the script checks its contents and training inputs. Use `--rebuild` to recreate the database from the source archive.

| Local file | Pinned source | SHA-256 |
|---|---|---|
| `opinions-2026-06-30.jsonl.gz` | [DocketX CourtListener Delaware snapshot](https://huggingface.co/datasets/docketx/us-caselaw-de/tree/580d64358204360c7e8b2ff5a190188183e66179/data) | `abd46655c931f5902f036756497b8213357c782ae395da8e1ea5034ed1f3d9cf` |
| `tokenizer.json` | [NVIDIA Nemotron 3 Embed 8B tokenizer](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/tree/70cddd3786bb2d033367b1d67646ea9fdc2aa5b9) | `797410dfb649a5b9ba92bc4fef7dbf4022d00e73de6867c4ac199a8846439421` |

We keep dated opinions with a case ID and nonempty text filed before March 1, 2024. The resulting 21,681 opinions belong to 21,145 distinct case IDs. The NVIDIA tokenizer splits each body into chunks of up to 1,000 tokens with 250 tokens of overlap. Each chunk then gets a prefix containing the title, court and date. This tokenizer also measures the reading budget, including prefixes. The retrieval models use their own tokenizers to encode text.

The database assigns zero-based chunk IDs in source order. [corpus.py](corpus.py) checks a SHA-256 digest over the ordered logical rows, restores the training and test examples, and checks the source and negative IDs. The repository stores public case identifiers and text locations. Anyone with the source corpus can trace them back to the opinions.

Training can download public model weights on first use. The default online cache is `delaware/work/hf/` unless you set `HF_HOME`. For offline model loading, point `HF_HOME` at a populated cache and set `HF_HUB_OFFLINE=1`. Corpus downloads and model loading are separate steps.

## How DeepSeek produced the training questions

[The saved prompts](prompts.json) record each step, including ten Qwen-generated questions that showed the desired writing style. We disabled DeepSeek's thinking mode throughout.

| Step | Temperature | What happened |
|---|---:|---|
| Select | 0 | The program prioritized chunks with corporate-law terms and language describing legal rules. DeepSeek chose a page from up to four previews within one opinion. |
| Write | 0.7 | DeepSeek read numbered sentences, proposed a standalone research question and selected a supporting sentence number. It could also skip the page. The program copied that sentence from the opinion. |
| Check | 0 | A separate request supplied the question, sentence and page. DeepSeek checked whether the court's reasoning supported the question, including qualifications. The program discarded rejected and duplicate questions. |

The same model wrote and checked each question, so both requests could share a misreading. We tried cross-case exploration separately. The 1,000 training examples here use the single-case procedure. We retained 984 after tightening the exclusions and generated 16 replacements. The [99 test questions](inputs/test.jsonl) came from an earlier Qwen run. These fixed test questions serve a different purpose from the ten style examples.

The repository includes the prompts and accepted inputs. It does not include a live generation client. Regenerating the dataset separately would require a generator and could produce different questions.

## Follow one training example

The first [training row](inputs/train.jsonl) asks the following question.

> When is a stockholder excused from making a pre-suit demand on the corporate board in a derivative action under Chancery Court Rule 23.1?

After preparing the corpus, inspect the restored example without loading either neural network.

```sh
python - <<'PY'
from delaware.corpus import read_split, read_candidates

row = read_split("train")[0]
print(row["question"])
print(row["evidence"])
print(read_candidates()[0])
PY
```

The pair `opinion=1464451` and `start_token=3000` locates chunk **116922**. It is the first entry in both candidate groups.

| Task | Positive chunk | High-scoring negatives | Random negatives |
|---|---:|---|---|
| [MiniLM](inputs/candidates.json) | 116922 | None | 57409, 104270, 128926, 85133, 10560, 133573, 131369, 30288 |
| [TinyBERT reference run](inputs/rerank-candidates.json) | 116922 | 3380, 38622 | 57409, 104270, 128926, 85133, 10560, 133573 |

The models see the question and candidate chunks. The evidence sentence helps us check the example. It is never passed as a separate answer.

**Why do some questions contain `{}`?** In 68 training questions and nine test questions, we replaced names of precedents or organizations with placeholders. Those 77 questions contain 86 spans. `read_split` fills each placeholder from the raw chunk using `question_spans`. The `evidence_span` offsets refer to a copy of the chunk with whitespace collapsed to single spaces. Both use Python character positions, including the start and excluding the end. The loader checks hashes of the restored question, document and evidence. Use this loader before passing any questions to a model.

The [151 excluded case IDs](inputs/blocked.json) include test sources, style examples, prior review candidates and detected near-duplicates. They stay in the retrieval corpus but cannot supply training positives or negatives.

## What the models learn

### MiniLM learns to select one source from nine candidates

[MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) encodes the question and chunks separately. [embedding.py](embedding.py) splits long inputs into windows of at most 512 model tokens, weights each window vector by its non-special token count, then normalizes the sum to a unit vector with 384 dimensions.

[train.py](train.py) freezes the base model and adds rank-16 LoRA updates to 36 linear projections across six layers. AdamW uses a learning rate of `5e-5`. With batches of eight, one pass through 1,000 questions gives 125 updates.

- Cross-entropy rewards putting the source chunk ahead of the eight random negatives for that question. The temperature is 0.05.
- A KL penalty discourages large changes to document embeddings. For each candidate, the code compares the old and new similarity distributions over nine frozen document vectors. The temperature is 0.2 and the penalty weight is 1. This is our approximation of the document constraint in the [Harvey study](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research).

### TinyBERT learns to order difficult pairs

By default, [rerank.py](rerank.py) searches the tuned index for the top **300** chunks per training question. It keeps six random negatives and picks two high-scoring chunks from other cases. It skips excluded cases, repeated cases, short or placeholder bodies and obvious duplicates. The 2,000 mined negatives are weak labels. A different case can still support the question, and we did not check every pair for legal relevance.

[TinyBERT-L2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2/tree/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc) jointly reads the question and each candidate. Long passages use overlapping windows of up to 512 tokens including the question. Consecutive passage windows overlap by 64 tokens. The highest window score becomes the chunk score. Pairwise logistic loss penalizes a negative that scores near or above the positive. All parameters update for seven epochs using batches of four and a learning rate of `2e-6`.

### How the rankings are scored

Evaluation retrieves the top **100** chunks per question from the full corpus. Each reranker only reorders its embedder's candidate set.

- **Recall@32K tokens** measures the fraction of labeled cases visible in the first 32,000 tokens. Each chunk consumes tokens, including repeated chunks from the same case. Our convention counts the last case if any prefix of its chunk fits.
- **NDCG@10** uses the first ten distinct cases in rank order. Only the first occurrence counts. The graded pilot uses gains of 2 and 1. Both metrics average over questions.

The main test set identifies only the case that supplied each question. Other useful cases can go uncredited. Retrieval scores alone cannot establish whether an answer is legally correct.

**Why might my scores differ?** The archived retrieval run used MLX half-precision encoding with single-precision aggregation. The portable training path uses PyTorch and stores half-precision document vectors. Small numerical differences can swap close candidates, change the mined negatives and affect subsequent training. Use `--frozen` to control the negative selection or `python replay.py` to recompute the exact archived table.

## Review multiple cases per question

The [review pool](inputs/review_pool.json) contains **2,136 candidate question–case pairs** awaiting review. For each question, we combined the first ten distinct cases from each of five rankings with the source case, removed duplicates and shuffled the order. A useful case can still be absent if all systems missed it.

After preparing the database, run the following commands to preview two questions, build the full review packet and check the reference training overlap.

```sh
python delaware/review.py packet --limit 2
python delaware/review.py packet
python delaware/audit.py
```

The two packets go to `delaware/work/review-2/` and `delaware/work/review-99/`. The script stops if the destination already exists. Give reviewers only the generated packet, which hides system names, ranks and source flags. Keep the files local because they contain text from the opinions.

1. Have two reviewers independently enter a `grade` and `reason` in copies of `labels.csv`. Use 0 for irrelevant, 1 for helpful and 2 for essential to the answer. Record a reason for every positive grade.
2. If the excerpts are insufficient, consult the complete opinion. Leave unresolved items blank until review. Ask a third reviewer to adjudicate disagreements, preserve both originals and keep these judgments separate from the four machine-graded examples.
3. Save the final adjudicated labels for the full pool and score them against the archived rankings.

```sh
python delaware/review.py score delaware/work/review-99/labels.csv
```

The scorer rejects unknown IDs, blank grades, repeated or missing pairs, positive grades without reasons and questions with no relevant case. If no case qualifies, revisit the question or expand the candidate pool before scoring. Never invent a positive label just to pass validation.

### Check overlap before interpreting new labels

[audit.py](audit.py) checks the fixed reference training groups. None of the 99 source cases or the four-question pilot's positive cases appeared in them. The broader review pool covers 1,296 distinct cases. Of its 2,136 pairs, 988 involve a training positive and 1,433 involve a case seen anywhere in training, including negatives. The 988 are part of the 1,433. These counts measure candidate overlap. The number of newly confirmed relevant cases remains unknown.

If reviewers identify new relevant cases seen during training, treat rescoring the current weights as exploratory. For an independent comparison, freeze the questions and grades, exclude the new relevant cases and their near-duplicates from training, rebuild the candidate groups and retrain. Leave those cases searchable at test time. A separate set of previously unseen questions written by lawyers would address a further limitation of this synthetic test set.
