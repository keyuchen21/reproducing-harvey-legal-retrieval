# 12 项法律检索任务的联合微调

这组实验从原版 [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) 开始。将 12 个公开任务的 1,264 道训练题混在一起训练一次，再分别到各任务完整文档库检索 1,271 道留出题。这个模型没有用过 Delaware 权重，也没有精排器。

[参考结果](reference.json) 显示 12 项中 11 项提高，1 项下降。任务等权和问题等权的变化不同，因为各任务题量从 23 到 251 不等。

| NDCG@10 | 原版 | 微调后 | 变化 |
|---|---:|---:|---:|
| 先算每项均值，再对 12 项平均 | 0.5323 | 0.5621 | +0.0298 |
| 对 1,271 道题直接平均 | 0.5446 | 0.5903 | +0.0457 |

[Harvey 研究](https://www.harvey.ai/blog/fine-tuning-retrieval-models-for-legal-research)披露了留出总数。这里采用自行划分的题号，沿用 [MLEB v3](https://github.com/isaacus-dev/mleb/tree/v3.0.0) 中除 LEXam 外的 12 个任务。本实验用部分公开基准题做了监督训练，分数只用于同一划分下的前后对比。按模型输入去重无法排除语义近似或同源材料。

## 怎么跑

以下命令在仓库根目录执行。先运行这一条，只需 Python 标准库，即可核对参考文件的任务、样本量和两个平均分。这一步不重跑模型。

```sh
python -B -m unittest discover -s mleb
```

训练使用 Python 3.12 和根目录 requirements.txt 中的依赖。只有显式执行 download 才用 curl 从 Hugging Face 拉取公开文件，无需提供 DeepSeek 密钥。两项小实验约下载 95 MB，包括模型。每项训练 8 题、测试 4 题，合计 2 步更新，仅用于检查流程。

```sh
python mleb/sources.py download --smoke
python mleb/run.py smoke
```

完整输入合计约 151 MB。下载会复用哈希相同的文件。运行前可用 verify 单独检查 36 份数据文件和 10 份模型文件。随后可以只生成划分、小样本跑 12 个任务，或直接启动完整训练。

```sh
python mleb/sources.py download
python mleb/sources.py verify
python mleb/run.py split
python mleb/run.py smoke12
python mleb/run.py run
```

| 命令 | 训练题 | 留出题 | 参数更新 | 本地结果目录 |
|---|---:|---:|---:|---|
| smoke | 16 | 8 | 2 | mleb/.local/runs/smoke/ |
| smoke12 | 96 | 48 | 12 | mleb/.local/runs/smoke12/ |
| split | 1,264 | 1,271 | 0 | mleb/.local/runs/full/ |
| run | 1,264 | 1,271 | 158 | mleb/.local/runs/full/ |

小样本命令可附加 `--split-only` 只检查划分。每次实际训练都从原版模型开始，写入相应目录的 embedder/、history.json 和 results.json。若需保留以前的模型和分数，先移动该目录。脚本优先使用 Apple MPS，否则使用 CPU。浮点计算可能导致相近候选交换名次。

## 复核步骤

1. [sources.json](sources.json) 记录模型和任务仓库的固定修订、下载文件的 SHA-256、三种划分的参考摘要。[sources.py](sources.py) 先核对文件内容，数据和权重只保存在本地的 mleb/.local/。各任务的来源与使用条件见清单中对应的上游仓库。
2. 读 [run.py](run.py) 的 grouped_holdout。先按 MiniLM 实际输入截断至 192 token，再把具有相同输入问题或相关文档的样本分到同一个连通组。按任务名和种子 42 分组抽样，整组选入留出集，训练负例排除留出输入。最后跨任务检查训练输入与留出问题及正例的交集。
3. 每个训练问题随机取 1 个标注正例和 8 个不同输入的随机负例。负例避开该问题的所有标注正例，仍可能包含未标注的相关文档。脚本把正负例 ID 存入 train.json，留出题号存入 holdout.json，版本与数量存入 split.json，训练前校验三份文件的摘要。
4. 读 train。六层共 36 个投影加入 rank 16 的 LoRA。每批 8 题，学习率 5e-5，训练一轮。交叉熵温度 0.05。额外的 KL 项比较当前文档和原始文档分别对冻结候选向量的相似度分布，温度 0.2、权重 1。这是本项目对文档约束的实现选择。
5. 读 evaluate。每题检索所属任务的完整文档库。12 个库共 7,635 份文档，标题和正文拼接后截断至 192 token。按余弦相似度排序，相同分数按文档文件中的顺序处理。用二元相关性标注计算 NDCG@10，再分别汇总任务平均和逐题平均。
