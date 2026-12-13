# Contributing to the reproduction

The highest-value contribution is independent judgment about which cases answer a legal research question. The existing source labels tell us whether the retrieval system recovered the case used to write the question. A researcher may need several other cases as well.

## Choose a contribution

1. **Review two questions.** Follow the [Delaware review protocol](delaware/README.md#review-multiple-cases-per-question) to build a local packet. Check whether the excerpt reflects the court’s reasoning, an allegation or a party’s argument. Flag missing context, truncated evidence and alternative copies of the same opinion.
2. **Build a fresh test set.** Fix the questions, mandatory cases, relevant cases and adjudication rationales before training. Exclude these cases and near duplicates when choosing positive and negative training examples. Keep them searchable during evaluation. Our current 99 questions have been examined repeatedly during development.
3. **Expand the citation pilot.** Start with the [two-question example](agent/README.md). Add independently judged questions, repeated attempts and matched token budgets. Report actual searches, distinct model requests and cache reuse separately.
4. **Investigate robustness.** Repeat the study with new training seeds or hold the number of optimizer updates constant while varying data volume. Keep the top-100 comparison as a reference. Report larger pools, hybrid retrieval and alternative negative mixtures as separate experiments.

## Report an experiment

State the question and what you changed. Include model and data revisions, split construction, exclusions, training examples, optimizer updates, tokenizer, candidate count, reading budget, random seeds, hardware and any paid usage.

Use the same four columns for a retrieval comparison.

| Embedder | Reranker | Recall@32K tokens | NDCG@10 |
|---|---|---:|---:|
| Base model | None | — | — |
| Base model | Base model | — | — |
| Fine-tuned model | Base model | — | — |
| Fine-tuned model | Fine-tuned model | — | — |

Use identical test questions and labels within a table. Report paired differences where possible. Say who or what assigned the labels and how disagreements were handled. Keep experiment outputs separate so the original reference results remain available.

## Check your changes

Run these commands from the repository root with Python 3.12. They need no API key, downloaded dataset or model weights.

```sh
python3 -B -m unittest discover -v
python3 -B replay.py
python3 -B replay.py --graded
python3 -B agent/score.py
```

Add a small hand-calculable test when changing a scoring rule. If you change the experiment inputs, update the data manifest, explain why they changed and document the resulting differences in the [study notes](STUDY.md).

## Keep the repository shareable

Share only the material needed to check a result. Public court identifiers can be traced back to the underlying opinions. Keep review packets, downloaded opinions, personal contact details, model checkpoints, service credentials, raw requests and generation logs out of commits. Review the staged diff before submitting a pull request.
