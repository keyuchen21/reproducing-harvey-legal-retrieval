# Reproducing Harvey’s Legal Retrieval Study

[![Offline metrics](https://github.com/keyuchen21/reproducing-harvey-legal-retrieval/actions/workflows/replay.yml/badge.svg)](https://github.com/keyuchen21/reproducing-harvey-legal-retrieval/actions/workflows/replay.yml)

一个独立的小模型复现实验，参考 Harvey 的 [Fine-Tuning Retrieval Models for Legal Research](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research)。我们想研究两个问题。微调能让更多相关判例进入阅读窗口吗？在已经找到的判例中，精排器能否把更重要的排在前面？

**先看结论。** 在 99 道合成问题上，固定原版精排器，只微调 MiniLM，32K 窗口内命中来源案的题数从 71 增至 76。继续微调 TinyBERT，净命中数不变，前十名的排序得分从 0.525 提高到 0.555。每题只知道一个来源案，不能把这些分数与 Harvey 的律师多案标注分数直接比较。

## 30 秒复算

先下载仓库。已下载 ZIP 的读者可以直接进入解压后的项目目录。

```sh
git clone https://github.com/keyuchen21/reproducing-harvey-legal-retrieval.git
cd reproducing-harvey-legal-retrieval
```

使用 Python 3.12，在仓库根目录执行。以下步骤只读本地记录，无需安装第三方包、下载模型或提供密钥。

```sh
python3 replay.py
python3 replay.py --graded
python3 replay.py --budget 8000
python3 agent/score.py
python3 -m unittest discover -v
```

第一条命令重算下表。第二条只看 4 道有机器分级的题。第三条可以观察把阅读预算缩小到 8,000 token 后哪些配置会丢案。NDCG@10 独立按前十个不同案件计算，不受这次预算变化影响。

## Delaware · 99 道合成题

| Embedder | Reranker | Recall@32K tokens | NDCG@10 |
|---|---|---:|---:|
| MiniLM-L6-v2, base | None | 59.6% | 0.381 |
| MiniLM-L6-v2, fine-tuned | None | 67.7% | 0.453 |
| MiniLM-L6-v2, base | TinyBERT-L2, base | 71.7% | 0.499 |
| MiniLM-L6-v2, fine-tuned | TinyBERT-L2, base | **76.8%** | 0.525 |
| MiniLM-L6-v2, fine-tuned | TinyBERT-L2, fine-tuned | **76.8%** | **0.555** |

**跟踪第 67 题。** 这道题询问公司发起人与筹建中公司之间的信义关系。在 [排名记录](results/delaware.jsonl) 找到 q067。原版 MiniLM 的前 100 块没有来源案。微调后该案按首次出现位置排第 6，经原版或微调版 TinyBERT 都排第 2。这个例子里，微调召回器给精排器创造了机会。

全表使用同一批 136,800 个片段，取余弦相似度前 100 块。精排只重排这批候选。最后两行在 32K 内各命中 76 题，具体有一题新增、一题丢失。NDCG@10 有 16 题升高，10 题降低。双微调相对双原版的分差为 +0.0559，按题配对重采样的 95% 区间为 [+0.0177, +0.0983]。一次训练、一个随机种子，区间仅反映测试题抽样的不确定性。[分数及配对结果](results/summary.json) · [计分方法与逐项差距](STUDY.md)

## 选择一条学习路线

| 想做什么 | 从这里开始 | 可以检查什么 |
|---|---|---|
| 手算一个检索指标 | [replay.py](replay.py) | 同案多块如何消耗 token、多个相关案如何分级 |
| 亲手训练一次 | [MLEB 小实验](mleb/README.md) | 两个任务、16 题、两步 LoRA 更新 |
| 完整微调检索模型 | [Delaware 教程](delaware/README.md) | 准备语料、还原样本、训练、重建索引、挖负例、精排 |
| 研究跨任务训练 | [MLEB 联合微调](mleb/README.md) | 12 个任务混训，1,271 道本地留出题，任务平均 NDCG@10 从 0.5323 到 0.5621 |
| 看检索如何影响引用 | [Agent 两题示例](agent/README.md) | 六种搜索设置、引用召回率与 token 用量，样本不足以比较模型优劣 |
| 帮助改进评测 | [盲审流程](delaware/README.md#从一个来源案扩展到多个相关案) | 合并五个系统候选、分级相关性、裁决和重新评分 |

### 第一次训练

在 Python 3.12 虚拟环境安装依赖，需要 curl 和网络下载公开模型及任务文件。训练优先使用 Apple MPS，也可用 CPU。以下命令不会调用生成式模型 API。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python mleb/sources.py download --smoke
python mleb/run.py smoke
```

仓库内保存的是定位信息、合成问题及评分所需的排名。判决正文和模型权重从上游取得。完整重训可能因硬件和计算精度产生细微排名变化。请参阅 [数据来源和复现边界](STUDY.md) 与 [贡献指南](CONTRIBUTING.md)。本项目与 Harvey、NVIDIA、Trajectory 均无隶属关系。
