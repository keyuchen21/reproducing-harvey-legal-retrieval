# Reproducing Harvey’s Legal Retrieval Study

[![Offline metrics](https://github.com/keyuchen21/reproducing-harvey-legal-retrieval/actions/workflows/replay.yml/badge.svg)](https://github.com/keyuchen21/reproducing-harvey-legal-retrieval/actions/workflows/replay.yml)

**Can a small retriever find more useful cases, and can a reranker put them closer to the top?** This independent reproduction of [Harvey’s legal retrieval study](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) lets you investigate both questions on a laptop. We trained MiniLM and TinyBERT, saved the rankings and included the code to score them.

On 99 synthetic questions, tuning the embedder brought **five more source cases** into the reading window with the same reranker. Tuning the reranker then raised **NDCG@10 from 0.525 to 0.555** while the hit count stayed at 76. We also trained a separate model on 12 legal datasets. Our two-question agent pilot is too small to establish whether better retrieval leads to better citations.

**No DeepSeek API key is needed.** DeepSeek Flash wrote and checked the Delaware training questions before release. You can score the saved rankings with plain Python or train the retrieval models locally from those questions.

[Quick start](#quick-start) · [DeepSeek and Qwen](#where-deepseek-and-qwen-fit) · [Results](#delaware-results) · [Training](#how-the-models-learn) · [Scoring](#how-to-read-the-scores) · [Data size](#how-much-training-data-helped) · [MLEB](#training-on-12-legal-datasets) · [Agent](#does-better-retrieval-improve-citations) · [Reproduction guide](#run-the-training-yourself) · [Remaining work](#what-remains-open)

## Quick start

Use Python 3.12. Clone the repository or open the extracted ZIP and run the commands from its root.

```sh
git clone https://github.com/keyuchen21/reproducing-harvey-legal-retrieval.git
cd reproducing-harvey-legal-retrieval
python3 replay.py
```

This prints the five-row Delaware table below. After cloning, all of these commands work **offline with the Python standard library**.

| Try it | What you learn |
|---|---|
| `python3 replay.py` | Compute recall and ranking quality from 99 sets of saved results. |
| `python3 replay.py --budget 8000` | Give the reader a smaller context window and see which cases fall out. |
| `python3 replay.py --graded` | Score four questions with multiple relevance grades. |
| `python3 agent/score.py` | Recompute citation recall and token use from saved matches. |
| `python3 -m unittest discover -v` | Check scoring rules, candidate sets, data splits and the published tables. |

[Replay](replay.py) reads [ranked chunk IDs and token counts](results/delaware.jsonl). It runs no neural network. To see gradients change a model, start with the [two-step training exercise](#run-the-training-yourself).

## Where DeepSeek and Qwen fit

**What runs if I leave `DEEPSEEK_API_KEY` unset?** Exactly the same code as when you set it. The published scripts never read that variable. They load saved inputs, so there is no fallback generator, background API request or generation bill. The first training run needs internet access for public data and model downloads unless you have already prepared them.

| Stage | What produced the reference data | What happens on your machine |
|---|---|---|
| Question style | An earlier Qwen run supplied 10 example questions from a separate training pool. | The examples are visible in the [prompt templates](delaware/prompts.json). |
| Delaware training | DeepSeek Flash selected passages, wrote questions and checked support. | Load [1,000 frozen questions](delaware/inputs/train.jsonl) and recover the corresponding passages from the public corpus. |
| Delaware evaluation | Qwen generated [99 separate questions](delaware/inputs/test.jsonl). We recorded the source case for each. | Score saved rankings or retrieve from your own local index. |
| Four-question grading pilot | DeepSeek Flash graded candidate excerpts. | Load [19 positive question–case labels](delaware/inputs/graded.json). |
| Negative filtering pilot | DeepSeek Flash screened 30 candidate negatives for eight training questions and kept 16. | The full run uses two mined negatives per question without a model review. |
| Retrieval models | MiniLM encoded questions and chunks. TinyBERT scored each question–chunk pair. | Train and run those two models locally with PyTorch. |
| MLEB | Public datasets supplied the questions, documents and relevance judgments. | Download pinned inputs and train a fresh MiniLM adapter. |
| Citation pilot | DeepSeek Flash answered questions using a case search tool. | [Score saved matches](agent/runs.csv) without generating answers or matching raw text again. |

The repository includes the generation prompts and accepted examples. **Fresh question generation and live agent calls are outside the released commands.** To author a different dataset, you would need to supply your own generation client, collect and validate new examples, and rebuild the split. Adding a key alone changes nothing.

## Delaware results

All five local configurations use the same 99 questions and 136,800 chunks. Each question has one known source case. In this table Recall@32K is therefore the fraction of questions whose source case appears in the first 32,000 tokens. Higher is better for both metrics.

| Embedder | Reranker | Recall@32K tokens | NDCG@10 |
|---|---|---:|---:|
| MiniLM-L6-v2, base | None | 59.6% | 0.381 |
| MiniLM-L6-v2, fine-tuned | None | 67.7% | 0.453 |
| MiniLM-L6-v2, base | TinyBERT-L2, base | 71.7% | 0.499 |
| MiniLM-L6-v2, fine-tuned | TinyBERT-L2, base | **76.8%** | 0.525 |
| MiniLM-L6-v2, fine-tuned | TinyBERT-L2, fine-tuned | **76.8%** | **0.555** |

Read two rows at a time.

- **Rows 1 → 2.** With no reranker, tuning MiniLM moved the source into the reading window on 11 questions and out on three. The net gain was eight, from 59 to 67.
- **Rows 3 → 4.** Holding the original TinyBERT fixed, the better candidate pool brought the count from 71 to 76.
- **Rows 4 → 5.** Tuning TinyBERT moved one source in and another out. The total stayed at 76. Ranking quality improved on 16 questions and declined on 10.

### What Harvey measured

[Harvey’s published retrieval table](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) used different models, a different collection and **581 judgments across 99 lawyer-written questions**. Each mandatory case (82 pairs) earned a gain of 2 for NDCG. Each relevant case (499 pairs) earned 1. The table below shows the authors’ results. We did not run the OpenAI or Nemotron systems in our Delaware comparison.

| Embedder | Reranker | Recall@32K tokens | NDCG@10 |
|---|---|---:|---:|
| OpenAI text-embedding-3-large | None | 36.3% | 0.242 |
| Nemotron 3.5 Embed 8B, base | Nemotron 3.5 Rerank 8B, base | 48.0% | 0.317 |
| Nemotron 3.5 Embed 8B, fine-tuned | Nemotron 3.5 Rerank 8B, base | 51.7% | 0.326 |
| Nemotron 3.5 Embed 8B, fine-tuned | Nemotron 3.5 Rerank 8B, fine-tuned | 54.1% | 0.360 |

The useful comparison is **how scores change within each table**. With both models tuned, Harvey gained 6.1 percentage points of recall and 0.043 NDCG. We gained 5.1 points and 0.056. Both runs show the value of improving the candidate set and then reordering it. The absolute scores cannot establish whether MiniLM outperforms Nemotron. Finding one known source and covering several independently judged cases are different tasks.

### Follow a question through both stages

[Question 67](delaware/inputs/test.jsonl#L67) asks the following question.

> What is the basis for a fiduciary relationship between promoters and a corporation they are forming?

The base embedder missed the source in its first 100 chunks. The tuned embedder placed it sixth among distinct cases. Either reranker then moved it to second. A reranker can only reorder the candidates it receives.

| Question | Base embedder alone | Tuned embedder alone | Tuned embedder + base reranker | Both tuned |
|---|---:|---:|---:|---:|
| [q067](results/delaware.jsonl#L67) · Company promoters | Absent | 6 | 2 | 2 |
| [q076](results/delaware.jsonl#L76) · Inspecting board materials | Absent | 23 | 7 | 1 |
| [q044](results/delaware.jsonl#L44) · Setting aside a transaction | 26 | 43 | 7 | 12 |

On q076 the source moved from seventh to first. On q044 it fell from seventh to twelfth and lost all NDCG@10 credit. Both sources still fit into the 32K window in the last two columns.

<details>
<summary>Inspect any question and its ranks in plain Python</summary>

Change `q067` to `q044`, `q076` or any ID from `q001` through `q099`. Each chunk stores a question-local case code and its token count. The order arrays contain zero-based chunk indices.

```sh
python3 - <<'PY'
from replay import read_trace, score

row = next(r for r in read_trace() if r["id"] == "q067")
source, = row["gold"]
for name, order in row["orders"].items():
    chunks = [row["chunks"][i] for i in order]
    cases = list(dict.fromkeys(case for case, tokens in chunks))
    rank = cases.index(source) + 1 if source in cases else "absent"
    recall, ndcg = score(row["gold"], chunks)
    print(name, rank, round(recall, 3), round(ndcg, 3))
PY
```

</details>

## How the models learn

Think of one **query** as a research question. A **chunk** is a passage from an opinion. A **case** may appear in many chunks. The training examples identify a supporting chunk, while the main evaluation gives credit for finding any chunk of the source case.

```text
Question → MiniLM compares it with 136,800 stored vectors → top 100 chunks
         → TinyBERT reads each of the 100 pairs          → reordered chunks
         → count cases within 32,000 tokens              → Recall@32K
         → score the first 10 distinct cases             → NDCG@10
```

MiniLM can encode every passage once and reuse those vectors for many questions. TinyBERT lets the tokens of a particular question and passage interact, so its work has to be repeated for each new question. That is why we only run it on the shortlist.

### 1. Build the collection

We took the [DocketX mirror of CourtListener](https://huggingface.co/datasets/docketx/us-caselaw-de/tree/580d64358204360c7e8b2ff5a190188183e66179) and kept opinions filed before March 1, 2024. The cutoff matches Harvey’s evaluation period. Each opinion can produce several chunks, and several opinions can belong to the same case.

| Collection | Opinions | Distinct case IDs | Chunks |
|---|---:|---:|---:|
| Harvey reference | 32,468 | Not reported | 166,537 |
| Our scored collection | 21,681 | 21,145 | 136,800 |

[Corpus preparation](delaware/prepare.py) cuts the body into windows of up to 1,000 tokens with 250 tokens of overlap. The first three start at 0, 750 and 1,500. We add the title, court and date to each chunk. The NVIDIA tokenizer measures the reading budget including these prefixes. MiniLM and TinyBERT use their own tokenizers internally.

### 2. Turn an opinion into a training pair

[Harvey used Nemotron 3 Ultra](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) to explore case files interactively, generate 1,000 questions and check their support. The authors showed it ten example questions and excluded those from evaluation. They also tried a much larger generation run without those examples.

We kept the ten-example design and limited each draft to one opinion. From an earlier Qwen run, we took ten examples from 461 accepted training drafts and reserved all 99 test questions for evaluation. We gave `deepseek-flash` the ten examples without labels and disabled thinking in all three stages.

| Stage | Temperature | What the model saw and returned |
|---|---:|---|
| Select | 0 | Choose a promising page from up to four previews of one opinion. |
| Write | 0.7 | Read numbered sentences, propose a standalone research question and identify one supporting sentence, or skip the page. |
| Check | 0 | In a new request, check the question against the selected sentence and full page. Reject unsupported or duplicate drafts. |

The program recovered the sentence from the opinion by index. This prevents transcription errors but the model can still pick a weak sentence. The same model wrote and checked each draft. A separate call does not give us an independent human judgment.

The first pass accepted 1,000 of 1,067 candidates. After tightening the exclusion rules, we retained 984 training questions and generated 16 replacements. The final set has **1,000 distinct source cases**. The [151-case exclusion list](delaware/inputs/blocked.json) covers test sources, style examples, pilot candidates and known near duplicates. Excluded cases remain searchable. The training code skips them for both positive and negative examples.

The [input files](delaware/inputs/) contain questions, public identifiers, text offsets and hashes. In 68 training questions and nine test questions, names are represented by placeholders. [The loader](delaware/corpus.py) restores those terms and the evidence from the downloaded corpus and checks their hashes. Feed models the restored text.

### 3. Train MiniLM to choose the right chunk

The [first training question](delaware/inputs/train.jsonl#L1) asks the following question.

> When is a stockholder excused from making a pre-suit demand on the corporate board in a derivative action under Chancery Court Rule 23.1?

The source chunk has ID `116922`. The two training objectives use it differently.

| Model | Positive chunk | Two mined negatives | Random negatives |
|---|---:|---|---|
| [MiniLM](delaware/inputs/candidates.json) | 116922 | None | 57409, 104270, 128926, 85133, 10560, 133573, 131369, 30288 |
| [TinyBERT](delaware/inputs/rerank-candidates.json) | 116922 | 3380, 38622 | 57409, 104270, 128926, 85133, 10560, 133573 |

MiniLM embeds the question and each candidate separately as a 384-dimensional vector. For long chunks, it encodes windows of at most 512 tokens, weights them by content length and normalizes the combined vector. It scores each candidate by cosine similarity.

**What actually changes during fine-tuning?** We freeze the original MiniLM weights. In each selected linear layer, [low-rank adaptation (LoRA)](delaware/train.py) adds a trainable path through 16 dimensions. For a 384 × 384 projection, the two new matrices have 384 × 16 + 16 × 384 = 12,288 weights. The original 147,456 weights stay fixed. The new path starts with zero output. After training, we add the learned matrix product to the original projection and save the merged model.

**The contrastive objective** turns the nine scores into a probability distribution with softmax at temperature 0.05. Training minimizes the negative log probability of the positive chunk. If all nine scores are equal, the positive gets probability 1/9 and the loss is about 2.20. As the positive pulls ahead, the loss falls.

**The document penalty** discourages large changes to how documents relate to one another. We compare each updated document’s similarities to nine frozen base vectors against the base model’s own distribution. We use KL divergence at temperature 0.2 with weight 1. Harvey describes the purpose of the penalty. These specific anchors and parameters are our implementation choices.

### 4. Rebuild the index and train TinyBERT

The tuned embedder changes the vector space. Encode all 136,800 chunks again with the tuned weights before retrieving candidates. At training time, [the miner](delaware/rerank.py) examines the top 300 chunks for each question and selects two high-scoring chunks from distinct eligible cases. It keeps six of the original random negatives. A highly ranked different case can also support the question, so these 2,000 mined negatives are weak labels.

TinyBERT reads a question and a chunk together. It splits long inputs into 512-token windows with 64 tokens of overlap and keeps the highest score. For each positive–negative pair the loss is `softplus(negative_score - positive_score)`. If the positive scores 3 and the negative scores 1, the loss is about 0.13. Swap the scores and the loss rises to 2.13. The [training loop](delaware/train.py) averages this loss over eight pairs per question.

| Training choice | Embedder | Reranker |
|---|---|---|
| Base model | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | [ms-marco-TinyBERT-L2-v2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2) |
| Updated weights | Rank-16 LoRA on 36 linear projections | All parameters |
| Optimizer and learning rate | AdamW, 5e-5 | AdamW, 2e-6 |
| Batch size | 8 questions | 4 questions |
| Training schedule | 1 pass × 125 batches | 7 passes × 250 batches |
| Parameter updates | **125** | **1,750** |

We kept the batch sizes, learning rates, update counts and negative mix from the [Harvey appendix](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research). At **test time** the embedder retrieves exactly 100 chunks from the full collection. All rerankers that share an embedder receive the same candidates.

## How to read the scores

### Recall@32K vs. NDCG@10

**Recall@32K** answers “Did the reader get the case?” Take the ordered chunks until the 32,000-token budget runs out. Count the fraction of known relevant cases that appeared and average over questions. Repeated chunks from the same case still use tokens. A partially visible last chunk counts toward case recall in our implementation.

**NDCG@10** answers “How soon did the reader encounter the important cases?” Keep the first occurrence of each case. For the first ten distinct cases, divide each relevance grade by `log₂(rank + 1)` and add the results. Divide by the best possible sum for the same labels. The 32K cutoff applies only to recall.

Suppose a question needs case A (grade 2) and benefits from case B (grade 1). The search engine returns chunks from B, B, A. If only the first two chunks fit, recall is 1/2. The distinct case order is B, A, so the score is

```text
DCG    = 1 + 2 / log₂(3) = 2.262
Ideal  = 2 + 1 / log₂(3) = 2.631
NDCG   = 2.262 / 2.631   ≈ 0.860
```

With only one known source, that source at rank 1 earns 1, rank 2 earns 0.631 and rank 11 earns zero. A useful unmarked case also earns zero. This is why collecting better labels matters.

### Where did the other cases go?

The five systems tell us how much each stage can recover. All counts below are out of 99. A quote hit requires a single visible chunk of the source case to contain the complete saved excerpt after whitespace normalization. A case can appear without the sentence that motivated the question.

| Embedder / reranker | Source in top 100 chunks | Source in 8K | Source in 32K | Complete quote in 32K |
|---|---:|---:|---:|---:|
| Base / none | 72 | 48 | 59 | 48 |
| Tuned / none | 81 | 56 | 67 | 57 |
| Base / base | 72 | 62 | 71 | 63 |
| Tuned / base | 81 | 65 | 76 | 70 |
| Tuned / tuned | 81 | 65 | 76 | 71 |

Of the 28 questions missing the quote after both models were tuned, 18 lacked the source case anywhere in the 100 candidates. Another eight had a chunk from the right case but no chunk with the complete quote. Only two had a complete quote available that the ordering left outside the reading window. **Reordering this fixed pool could recover at most two more quotes.** A better ranking could still improve NDCG on many more questions.

[The trace](results/delaware.jsonl) supports the case counts. Quote counts are [saved measurements](results/diagnostics.json) from the source text and offsets, including [the final run](results/summary.json). The text-free trace alone cannot verify them. A quote can be incomplete legal support even when it matches exactly.

### How certain are the changes?

For each question, subtract its score under the first configuration from its score under the second. Resample the 99 paired differences with replacement 20,000 times using seed 42. The intervals below use the 2.5th and 97.5th percentiles of the resampled means. Recall changes are in percentage points.

| Change | Δ Recall@32K [95% interval] | Δ NDCG@10 [95% interval] |
|---|---:|---:|
| Tune MiniLM, no reranker | +8.1 [+1.0, +15.2] | +0.0722 [+0.0241, +0.1223] |
| Tune MiniLM, keep base TinyBERT | +5.1 [0.0, +10.1] | +0.0259 [−0.0021, +0.0563] |
| Tune TinyBERT, keep tuned MiniLM | 0.0 [−3.0, +3.0] | +0.0301 [+0.0007, +0.0627] |
| Base pair → tuned pair | +5.1 [0.0, +10.1] | +0.0559 [+0.0177, +0.0983] |

The paired ranking gain for the final system has a positive interval. The recall interval reaches zero. These intervals reflect sampling questions from one test set with fixed weights. We used one training seed, reused these questions during development and made several comparisons without a multiplicity correction. After installing NumPy, run `python results/intervals.py` to check the [saved statistics](results/summary.json).

### What changes with more than one label?

Run `python3 replay.py --graded`. We pooled candidates from earlier rankings and had DeepSeek Flash grade excerpts for four of the 99 questions. We retained 19 positive pairs, nine graded 2 for direct support and ten graded 1 for partial support. These machine judgments approximate the distinction between levels of relevance. Harvey’s reviewers assessed whether a case was mandatory or relevant.

| Embedder | Reranker | Recall@32K tokens | NDCG@10 |
|---|---|---:|---:|
| MiniLM-L6-v2, base | None | 91.7% | 0.712 |
| MiniLM-L6-v2, fine-tuned | None | 91.7% | 0.791 |
| MiniLM-L6-v2, base | TinyBERT-L2, base | 91.7% | 0.750 |
| MiniLM-L6-v2, fine-tuned | TinyBERT-L2, base | 87.5% | 0.748 |
| MiniLM-L6-v2, fine-tuned | TinyBERT-L2, fine-tuned | 87.5% | 0.745 |

Hold the four questions **and** the tuned pair’s rankings fixed. Scoring just their source cases gives 75.0% recall and 0.608 NDCG. Applying the [additional labels](delaware/inputs/graded.json) gives 87.5% and 0.745. The models did not change. The labels changed what counted as a good result. Four questions are far too few to select a model.

## How much training data helped?

We shuffled the 1,000 examples once with seed 42 and saved six checkpoints along one training run. Each checkpoint encoded the same questions and the entire corpus. The TinyBERT weights in this table stay at their **original** values to isolate the embedder’s contribution.

| Questions seen | Updates | Sources in top 100 | MiniLM Recall@32K | MiniLM NDCG@10 | With base TinyBERT Recall@32K | With base TinyBERT NDCG@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 72/99 | 59.6% | 0.381 | 71.7% | 0.499 |
| 8 | 1 | 73/99 | 59.6% | 0.381 | 72.7% | 0.502 |
| 32 | 4 | 73/99 | 59.6% | 0.382 | 72.7% | 0.504 |
| 128 | 16 | 75/99 | 58.6% | 0.395 | 74.7% | 0.521 |
| 512 | 64 | 78/99 | 64.6% | 0.423 | 77.8% | 0.519 |
| 1,000 | 125 | 81/99 | 67.7% | 0.453 | 76.8% | 0.525 |

The tuned embedder recovered all 72 sources originally in the candidate pool plus nine more. The largest gains came late in this run. Training volume and optimizer steps grew together, so this experiment cannot establish a universal minimum number of examples. The [checkpoint summary](results/diagnostics.json) preserves measurements for intermediate sizes. The repository ships rankings for the endpoints only.

<details>
<summary>Earlier experiments on DeepSeek settings, negative sampling and duplicate cases</summary>

#### Why we used temperature 0.7

We compared four DeepSeek Flash configurations on the same ten source pages. Overlap is the mean fraction of each question’s four-word sequences found in its source. Maximum similarity is the largest cosine similarity between any two generated questions under base MiniLM.

| Arm | Question writing | Checking | Accepted | Source overlap | Max similarity | Output tokens |
|---|---|---|---:|---:|---:|---:|
| A | Temperature 0 | Temperature 0 | 10/10 | 26.9% | 0.940 | 775 |
| B | Temperature 0.7 | Temperature 0 | 9/10 | 27.1% | 0.657 | 841 |
| C | Reuse B drafts | Thinking on | 9/10 | 27.1% | 0.657 | 3,104 |
| D | Thinking on | Thinking on | 10/10 | 24.2% | 0.889 | 8,132 |

We selected B as a low-cost way to obtain more varied questions. A accepted every draft with the fewest output tokens. B and C shared drafts. The token totals describe each arm’s write and check stages and should not be summed as independent API use. Neither diversity nor low copying proves legal accuracy. Only B was used for the full training run.

#### What small controls told us

- **Reranker negatives.** On a four-question pilot, eight training examples gave NDCG@10 of 0.8449 with random negatives, 0.8449 with mined negatives and 0.8389 with model-filtered negatives. The sample cannot settle which works best. The full run used unjudged cross-case negatives.
- **Document KL.** After four passes over the same eight training questions, weights 0 and 1 both scored 0.8686 on a four-question Delaware test and 0.5327 on a 48-question MLEB transfer check. This short experiment cannot establish that KL prevents forgetting.

#### What happens when the collection gets bigger?

In a separate pilot, we gave DeepSeek Flash two pools of four cases. It inspected pages from three cases in each pool and chose one source per question. These two new questions replaced two weak examples in a training set of eight. This was our small test of cross-case exploration.

The pilot index held 514 chunks, including candidates already selected for grading. We added its 142 unique chunks to the 136,800-chunk collection to keep the small index entirely inside the larger one. On the same four graded questions, the base model pair went from 100% recall and 0.8449 NDCG to 91.7% and 0.7504. The larger collection introduced competition for the same 32K budget. We did not judge every newly retrieved case.

We also tested **24 other synthetic questions** on these 136,942 chunks. We kept MiniLM fixed at its original weights. Only 19 source cases made it into the top 100.

| TinyBERT setting | Source in 32K | Quote in 32K | NDCG@10 |
|---|---:|---:|---:|
| No reranking | 17/24 | 13/24 | 0.4798 |
| Base | 18/24 | 16/24 | 0.5585 |
| Eight examples, random negatives | 18/24 | 16/24 | 0.5668 |
| Eight examples, mined negatives | 18/24 | 16/24 | 0.5668 |
| Eight examples, filtered negatives | 18/24 | 16/24 | 0.5668 |
| Two replacement questions, filtered negatives | 18/24 | 16/24 | 0.5613 |

The [pilot results](results/diagnostics.json) show how a small, curated index can make recall look deceptively high. The 24 questions came from the same 99-question pool and provide no independent test of the final system.

#### Why the older Delaware numbers differ

In an earlier run, separate case IDs hid likely copies of nine test sources among training candidates. We rescored the same weights on the other 90 questions. The earlier reranker also truncated long inputs. The current run excludes known duplicate families before training and uses overlapping reranker windows.

| Earlier configuration | Recall@32K, 99 | NDCG@10, 99 | Recall@32K, screened 90 | NDCG@10, screened 90 |
|---|---:|---:|---:|---:|
| Base / none | 59.6% | 0.381 | 55.6% | 0.360 |
| Tuned / none | 66.7% | 0.456 | 63.3% | 0.427 |
| Base / base | 68.7% | 0.499 | 65.6% | 0.491 |
| Tuned / base | 72.7% | 0.528 | 70.0% | 0.523 |
| Tuned / tuned | 73.7% | 0.529 | 71.1% | 0.522 |

These are [archived diagnostics](results/diagnostics.json). The input changes prevent attributing the difference between runs to any one change. The offline scorer uses the current rankings.

</details>

## Training on 12 legal datasets

**Can the same recipe help on other legal collections?** We trained a separate embedder starting from the original MiniLM weights. This experiment mixed training queries from 12 tasks in the [Massive Legal Embedding Benchmark](https://github.com/isaacus-dev/mleb/tree/v3.0.0) (MLEB). Delaware weights, TinyBERT and generated questions play no role here.

We grouped queries sharing the same tokenized question or positive document before splitting. At a 192-token input limit, even documents with different endings can appear identical to the model. We excluded matching held-out inputs from training, including negatives. This checks exact token sequences and can still miss paraphrases.

- **Train** one rank-16 adapter on 1,264 queries, eight examples per batch, for 158 updates.
- **Evaluate** 1,271 held-out queries. Each searches its own task’s full collection. The 12 collections contain 7,635 documents in total.
- **Compare** base and tuned NDCG@10 on the same local split. Eleven tasks improved and one declined.

| Average NDCG@10 | Base | Fine-tuned | Change |
|---|---:|---:|---:|
| Local, equal weight per task | 0.5323 | 0.5621 | +0.0298 |
| Local, equal weight per query | 0.5446 | 0.5903 | +0.0457 |
| [Harvey’s reported MLEB result](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) | 0.826 | 0.865 | +0.039 |

We used the [pinned v3 tasks](mleb/sources.json) excluding LEXam. We matched the reported number of tasks and held-out queries. We could not verify Harvey’s exact query IDs or aggregation method. These are supervised experiments on a public benchmark split. They do not establish performance on entirely unseen tasks.

<details>
<summary>All 12 task results and the difference between joint training and transfer</summary>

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

Changes use unrounded [reference scores](mleb/reference.json). The largest improvement came from Singaporean judicial keywords. Its 251 questions carry about one fifth of the weight in the query average and one twelfth in the task average.

Two other experiments answered different questions.

- **Smaller joint run.** Mixing 96 MLEB training queries and evaluating 48 held-out queries moved the task average from 0.5308 to 0.5372. The same weights scored 0.5313 against a base of 0.5268 on a separate 144-query follow-up.
- **Transfer from Delaware.** On those 144 queries, the Delaware model trained on 512 examples scored 0.5383. The 1,000-example Delaware model scored 0.5199 against a base of 0.5268. The small drop by itself does not establish forgetting.

[Earlier aggregate measurements](results/diagnostics.json) · [Full MLEB training code](mleb/run.py)

</details>

## Does better retrieval improve citations?

**The pilot cannot answer that yet.** Harvey measured whether an agent cited more of the labeled cases at comparable token budgets. Our [citation pilot](agent/README.md) tried all six search settings on two synthetic questions using an earlier eight-example model and a small collection of 514 chunks. The agent results do not evaluate the full Delaware models above.

DeepSeek Flash answered the questions. We matched exact case names in each answer and counted distinct labeled cases cited, divided by the number of labeled cases. Q1 and Q2 each had six labels. With one search returning three cases, the agent cited two labeled cases for each question, giving (2/6 + 2/6) / 2 = 33.3%. Repeating a case earns no extra credit. Unlabeled citations carry no penalty. This metric does not assess the legal quality of the answer.

All three retrieval systems had identical citation recall in each setting. Token columns show mean input plus output tokens per question. The first part of each system name refers to MiniLM and the second to TinyBERT.

| Search cap | Top k | Citation recall | Tokens, base_base | Tokens, tuned_base | Tokens, tuned_tuned |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 33.3% | 2,848 | 2,848 | 2,848 |
| 1 | 6 | 50.0% | 5,401.5 | 5,401.5 | 5,401.5 |
| 1 | 10 | 58.3% | 9,008 | 9,008 | 9,003 |
| 4 | 3 | 33.3% | 2,908 | 2,908 | 2,908 |
| 4 | 6 | 50.0% | 5,456.5 | 5,456.5 | 5,456.5 |
| 4 | 10 | 58.3% | 8,907.5 | 8,907.5 | 8,967.5 |

Each run stopped after one search, even with a cap of four. The 36 records represent two questions × three systems × six settings × one attempt. Caching identical inputs left 14 distinct answer requests. Our [CSV](agent/runs.csv) allows anyone to verify the arithmetic after case-name matching. It cannot reproduce live searches, regenerate answers or independently check the raw citations.

In [Harvey’s agent evaluation](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research), Nemotron Super had one search tool and a limit of 250 words per answer. Each retriever was tested on 99 questions × six settings × three attempts, or **1,782 answers per retriever**. The authors reported a relative increase of over 30% in labeled cases cited at each tested token budget. Our pilot reproduced the scoring procedure but showed no difference between the three systems.

## Run the training yourself

The offline replay takes no model downloads. The commands below train real models. Use Python 3.12 and `curl` on macOS or Linux. These examples use a POSIX shell. Training selects Apple MPS when available and otherwise uses CPU. The workflow has no paid generation calls. Local compute, network and disk usage depend on your machine.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python results/intervals.py
```

### Start with two optimizer steps

```sh
python mleb/sources.py download --smoke
python mleb/run.py smoke
```

This downloads about 95 MB including MiniLM. Two tasks supply 16 training and eight test questions. Inspect `mleb/.local/runs/smoke/history.json` for the losses. The small run checks that all steps work. It may leave NDCG unchanged.

### Reproduce the full MLEB split and train

```sh
python mleb/sources.py download
python mleb/sources.py verify
python mleb/run.py split
python mleb/run.py run
```

Inputs occupy about 151 MB. The [download helper](mleb/sources.py) checks pinned file hashes. The split command verifies question IDs and candidate assignments without training. Compare `mleb/.local/runs/full/results.json` with [the reference run](mleb/reference.json). See the [MLEB guide](mleb/README.md) for the 12-task smoke test and split details.

### Train and evaluate the Delaware pair

```sh
python delaware/prepare.py --download
python delaware/train.py embed --smoke
python delaware/train.py embed
python delaware/embedding.py --tuned
python delaware/rerank.py --frozen
python delaware/evaluate.py
python replay.py --trace delaware/work/local.jsonl
```

1. Preparation downloads the public opinions and tokenizer, reconstructs 136,800 chunks, and checks the stored question, document and evidence hashes.
2. The optional smoke run uses eight questions for one update. Full training starts again from base MiniLM and builds the original index. The next command builds the tuned index.
3. `--frozen` fixes the **candidate IDs** while TinyBERT still learns all its weights. To mine fresh negatives from your own tuned index instead, run `python delaware/rerank.py` in place of that command.
4. Evaluation creates five rankings per question. Point `replay.py` at your new file to score them. Without `--trace` you always see the archived reference results.

The archived Delaware indexes used MLX half-precision encoding with single-precision aggregation. The portable path uses PyTorch and saves half-precision document vectors. Very similar candidates can exchange positions. [The Delaware walkthrough](delaware/README.md) explains the files, tokenization, checkpoint reuse and hands-on examples.

## What remains open

| Research question | What we reproduced | What would close the gap |
|---|---|---|
| Do tuned retrievers find and rank more relevant cases? | Both training schedules, five local combinations, the top-100 cutoff and both metrics. | The same corpus snapshot, 99 expert questions and 581 judgments, the original Nemotron checkpoints and an OpenAI baseline. |
| How should legal training questions be generated? | Ten style examples, 1,000 checked DeepSeek questions and frozen training inputs. | Reproduce the cross-case exploration at scale, compare seeded and unseeded drafts, then independently review evidence and difficult negatives. |
| Do citations improve at a fixed cost? | Six settings and exact-name citation arithmetic on a two-question pilot. | Run repeated agent trials on independently judged questions, log actual searches and tokens, and compare at matched budgets. |
| Does the training method generalize? | A separate 12-task supervised MLEB run and a smaller transfer check. | Verify the authors’ split and weighting, repeat with more training seeds and evaluate on untouched tasks. |

### The next useful contribution

**Review what counts as relevant.** We combined the first ten distinct cases from each of the five local rankings with the known source, removed duplicates and shuffled the candidates within each question. This produced [2,136 candidate pairs](delaware/inputs/review_pool.json) across 1,296 cases. They still need judgments.

After preparing the Delaware corpus, try a two-question review packet and inspect the training overlap.

```sh
python delaware/review.py packet --limit 2
python delaware/audit.py
```

Reviewers receive the question and excerpts with the system names, original ranks and source flags hidden. None of the 99 known sources or 19 graded positives appeared among the training candidates. In the larger pool, **1,433 pairs involve a case previously seen in training**, including negatives. They are candidates of unknown relevance. If new positives overlap training, freeze the new judgments, rebuild the exclusions and retrain before claiming an independent test. A separate set of new lawyer-written questions would help address repeated use of the existing 99.

[Review protocol](delaware/README.md#review-multiple-cases-per-question) · [Study design and evidence map](STUDY.md) · [How to contribute](CONTRIBUTING.md)

## Sources

The research design comes from [Harvey’s study and appendix](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) and [NVIDIA’s embedding recipe](https://github.com/NVIDIA-NeMo/Nemotron/tree/7d366d8be421f07cf68046e2c17364d9b2a82af6/src/nemotron/recipes/embed). Model and data revisions are listed in the [Delaware guide](delaware/README.md) and [MLEB manifest](mleb/sources.json). The repository contains public case identifiers and offsets that can be traced back to opinions. It excludes downloaded judgments, model weights, API credentials and raw generation logs.

This is an independent educational project with no affiliation to Harvey, NVIDIA or Trajectory.
