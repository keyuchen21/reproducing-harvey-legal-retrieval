# Study design and evidence map

Use the [main tutorial](README.md) to learn the method. This page is for checking what each result actually measures, how it was produced, and which inputs would be needed to repeat the original study.

## Three questions, three experiments

[Harvey’s study and appendix](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) connect retrieval, agent responses and training across legal collections. We used smaller models and local data to test each part separately.

| Question | Reference design | Our evidence | Scope of the conclusion |
|---|---|---|---|
| Does tuning improve case retrieval? | 99 lawyer-written questions, 581 graded pairs, four systems | [Five small-model runs](results/delaware.jsonl) over 136,800 chunks with 99 known source cases | We observed more source hits and better early ranks. The absolute scores do not measure the same label coverage as Harvey’s. |
| Does better retrieval improve citations per token? | Same agent across systems, six search settings, three repetitions per question and setting | [36 scored records](agent/runs.csv) from two questions with one observation per combination | All systems tied on citation recall. The pilot cannot establish a token-efficiency gain. |
| Does the recipe work on other legal corpora? | Separately trained embedder, 12 MLEB tasks, 1,271 held-out queries | [Task-level results](mleb/reference.json) for a fresh MiniLM adapter trained on 1,264 queries | Task-average NDCG@10 improved on a locally grouped split. The original query IDs and weighting are unknown to us. |

## What you can reproduce

| Evidence level | Inputs | What you can check |
|---|---|---|
| Offline scoring | [Delaware rankings](results/delaware.jsonl), [agent matches](agent/runs.csv), [MLEB reference](mleb/reference.json) | Recompute retrieval and citation metrics. Check the MLEB averages from per-task scores. No model inference is involved. |
| Local training | [Delaware source locators](delaware/inputs/), [prompt record](delaware/prompts.json), [pinned MLEB sources](mleb/sources.json) | Restore accepted questions, rebuild the corpus, fine-tune small models, retrieve and score a new run. Public data and model downloads are required for a fresh installation. |
| Earlier diagnostics | [Summary measurements](results/diagnostics.json) | Compare the effect of training volume, generation settings, duplicate filtering and pilot controls. Raw API logs, all intermediate weights and intermediate rankings are outside this release. |
| Original research | [Published results](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) | Compare protocols and the direction of changes. We lack the exact research artifacts required to recover the authors’ numbers. |

## Data lineage

### Delaware

We filtered [a public CourtListener mirror](https://huggingface.co/datasets/docketx/us-caselaw-de/tree/580d64358204360c7e8b2ff5a190188183e66179) to opinions filed before March 2024. The scored collection contains 21,681 opinions, 21,145 case clusters and 136,800 chunks. The source archive, tokenizer and database rows have independent checksums. See the [data preparation guide](delaware/README.md#how-the-corpus-is-reconstructed).

An earlier Qwen experiment yielded 461 accepted training drafts and 99 test questions. Ten questions from the training pool served as style examples. We kept the test questions fixed. DeepSeek Flash generated the actual 1,000 training examples. It selected a page, drafted a question with a numbered evidence sentence, and checked support in a separate request. The initial batch accepted 1,000 of 1,067 reviewed candidates. We later replaced 16 examples after tightening the training exclusions. The first batch’s acceptance rate and the final composition answer different questions.

The [templates](delaware/prompts.json) record prompt content and temperatures. The historical client formatted the page choice as a JSON object before extracting its number. The file does not encode every request parameter or store responses. The repository has no live generator and never consumes a DeepSeek key. Qwen supplied historical questions. Running this project requires no Qwen installation.

There are three kinds of evaluation labels.

- **Source case.** Each question points to the case that supplied it. This gives a positive even if other cases may also answer the question. We assign the single source a gain of 2. With only one label the gain cancels in normalized DCG.
- **Machine grades.** For four questions, a small pool of candidate excerpts received grades 0, 1 or 2. The [released labels](delaware/inputs/graded.json) contain only positive pairs. A 2 denotes direct support under the excerpt rubric. A 1 denotes useful partial support. Neither has been independently adjudicated as an expert label.
- **Review candidates.** [The pooled locators](delaware/inputs/review_pool.json) identify 2,136 pairs to review. They carry no new judgments. The [review procedure](delaware/README.md#review-multiple-cases-per-question) explains how to keep newly judged cases out of a future training set.

### Training isolation

The fixed training exclusions cover 151 case IDs, including known test sources, examples, pilot candidates and identified near duplicates. The training questions and source IDs are distinct. Some different case IDs can refer to very similar opinions. Screening reduces this risk but cannot rule out every related decision or paraphrase. The complete test corpus remains searchable.

The embedding training groups use 8,000 random negative slots. The same chunk may appear for different questions. Within a group, each candidate belongs to a different case. In the final reranker training groups, six negatives come from the random group and two come from the tuned retriever. Those two are high-scoring cross-case candidates. Treating them as negatives can introduce label error. A limited model-filtering pilot did not adjudicate the full run.

The [overlap audit](delaware/audit.py) finds no training case among the existing source labels or graded positives. Among the proposed review pairs, 988 include a training positive and 1,433 include a case seen in any training role. The first group is part of the second. A future positive may expose overlap that the existing labels could not detect.

### MLEB

The [split builder](mleb/run.py) groups queries linked by identical tokenized questions or positive documents within a task. It selects entire groups to meet a local per-task quota. Negative candidates exclude reserved inputs and all labeled positives for the current query. A final check compares training inputs and held-out questions and positives across tasks. Input identity uses a 192-token cutoff and cannot detect all semantic duplication.

The released task revisions are those of [MLEB v3](https://github.com/isaacus-dev/mleb/tree/v3.0.0) excluding LEXam. Each query searches the full document set of its own task. Mean NDCG across tasks gives a small dataset the same weight as a large one. The query average weights a task by its held-out size. The release reports both.

## Verify the numbers

In [the retrieval trace](results/delaware.jsonl), each row has an ID such as `q067`. A chunk is represented by its case code and its token count. Each of the five `orders` arrays contains 100 distinct zero-based indices into that row’s chunk list. Case codes only have meaning within their question. The scorer checks that reranking does not change the candidate set.

[The scorer](replay.py) consumes all chunk lengths for recall, including repeated cases. A visible prefix of the last chunk counts toward case recall. NDCG uses the first ten distinct cases, with linear gains divided by `log₂(rank + 1)` and normalized by the ideal ranking of all positive labels. The two metrics are computed independently.

The [paired intervals](results/intervals.py) use the same question indices across configurations for each of 20,000 bootstrap draws. The [summary](results/summary.json) stores two columns, recall and NDCG. In each contrast, `ci95` gives the lower bounds followed by the upper bounds. Wins and losses count positive and negative per-question differences. There is no correction for multiple comparisons or variation across training seeds.

The stored quote counts use source text. An entire whitespace-normalized evidence excerpt must occur inside one visible source chunk, including the budget-limited prefix for a partially visible final chunk. A quote can be a short citation or an incomplete statement. A different passage may answer the question just as well. The offline trace cannot recover this metric because it omits the text.

The [agent scorer](agent/score.py) counts already matched labeled cases. It cannot inspect whether an exact title match was justified in context. Identical requests reused cached responses. There were 14 distinct answer requests across 36 pilot observations.

## Limits of comparison

The original study used larger NVIDIA models, a different snapshot, expert labels and an external OpenAI baseline. Our KL objective and our short-context window aggregation are implementation choices. Archived Delaware inference used MLX half precision with single-precision aggregation. The portable implementation uses PyTorch and stores half-precision index vectors. Near ties can change when rebuilding an index or mining negatives.

The repository contains synthetic questions, traceable public identifiers and selected measurements. It omits opinion bodies, model weights, API credentials and raw service logs. Consult the upstream data and model sources for their terms. For planned extensions, see [Contributing](CONTRIBUTING.md).
