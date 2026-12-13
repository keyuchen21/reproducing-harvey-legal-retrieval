# Replaying a two-question citation pilot

If a search tool returns more cases, does the answer cite more of the cases we expected? In this pilot, increasing the number of cases returned from three to ten raised average citation recall from **33.3% to 58.3%**. All three retrieval systems scored the same at each setting. The pilot is useful for learning how to measure citations and token usage, but two questions cannot establish whether fine-tuning improves answers.

## Run the scorer offline

Run these commands from the repository root using Python 3.12. They use only the standard library.

```sh
python3 -B agent/score.py
python3 -B -m unittest discover -s agent
```

**What happens without a DeepSeek key?** [score.py](score.py) reads [runs.csv](runs.csv) and computes averages. It makes no API calls, downloads no models and uses no fallback model. Setting a key does not change this behavior.

During the original pilot, DeepSeek Flash assigned relevance grades and generated the answers. We matched exact case titles in those answers, then replaced titles with consistent IDs for this export. The CSV keeps the labeled IDs, matched IDs, token counts and search counts. It supports replaying the arithmetic. The raw answers, case excerpts and live agent are absent, so the scorer cannot repeat the searches, regenerate the answers or check the original title matching.

## Score the first two rows by hand

The first two rows correspond to the base MiniLM embedder and base TinyBERT reranker. The agent could search once and receive three cases.

| Question | Labeled cases | Matched IDs | Citation recall | Input + output tokens |
|---|---:|---|---:|---:|
| Q1 | 6 | C01, C03 | 2/6 | 2,832 |
| Q2 | 6 | C10, C11 | 2/6 | 2,864 |

The scorer divides the number of distinct labeled cases named in each answer by the number labeled for that question. It then averages across questions. Here the mean is **(2/6 + 2/6) ÷ 2 = 33.3%**, with **(2,832 + 2,864) ÷ 2 = 2,848 tokens** per question.

Each labeled case counts once, even if the answer repeats it. Unlabeled citations incur no penalty. A title match alone cannot show whether an answer correctly interprets a decision or whether an extra citation is valid.

## Six search settings

The pilot used a separate collection of **514 chunks** and models fine-tuned on **eight training questions**. The [main Delaware experiment](../delaware/README.md) used a much larger collection and 1,000 training questions. In the CSV, each system name lists the embedder first and the reranker second. For example, `tuned_base` pairs fine-tuned MiniLM with the original TinyBERT.

Each row below summarizes two questions. The search cap is the maximum number of searches allowed. Top k is the number of distinct cases returned per search. Citation recall was identical across systems, so the table shows it once alongside the mean input and output token totals for each system.

| Search cap | Top k | Citation recall | Tokens, base_base | Tokens, tuned_base | Tokens, tuned_tuned |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 33.3% | 2,848 | 2,848 | 2,848 |
| 1 | 6 | 50.0% | 5,401.5 | 5,401.5 | 5,401.5 |
| 1 | 10 | 58.3% | 9,008 | 9,008 | 9,003 |
| 4 | 3 | 33.3% | 2,908 | 2,908 | 2,908 |
| 4 | 6 | 50.0% | 5,456.5 | 5,456.5 | 5,456.5 |
| 4 | 10 | 58.3% | 8,907.5 | 8,907.5 | 8,967.5 |

For the base pair with one search, moving from six to ten cases cost another 3,606.5 tokens per question on average. It brought in **one additional labeled citation across the two answers**. This illustrates why citation recall and token use belong together.

## What remains untested

- The agent stopped after **one search in every run**, even when four were allowed. These results cannot measure the value of follow-up searches.
- The 36 rows come from two synthetic questions, three systems and six settings, with one observation per combination. Identical inputs reused cached answers, leaving only 14 distinct answer requests. Treating all 36 rows as independent trials would overstate the evidence.
- [Harvey's study](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research) used 99 lawyer-written questions, Nemotron Super and three repetitions per question and setting. We reproduced the six settings and the citation metric on this small pilot. A test of Harvey's citation-efficiency finding still needs independently judged cases, more questions, repeated runs and comparable token budgets.
