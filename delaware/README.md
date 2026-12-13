# 从 Delaware 判例训练小型召回器与精排器

先用问题和判例片段训练 MiniLM，得到一个能从全库挑选候选片段的模型。再固定召回结果，交给 TinyBERT 对问题和片段逐对打分。它只能重新排序，无法补回没进入候选集的案子。

## 三种运行方式

在仓库根目录执行。**只想看分数**可以直接运行下列命令，使用仓库内的排名记录，不下载模型或判例。

```sh
python replay.py
```

**只想学习一次训练更新**可以用以下命令。首次准备需要安装根目录依赖，使用 Python 3.11 或 3.12，并确保可用 curl。模型训练用 Apple MPS 或 CPU。这里会下载公开语料、分词器及 MiniLM，不调用付费 API。

```sh
python -m pip install -r requirements.txt
python delaware/prepare.py --download
python delaware/train.py embed --smoke
```

这一步取前 8 道训练题，只算一次优化器更新。它按需计算 72 个训练片段的原版向量，跳过整库建索引。结果在 `delaware/work/smoke/`。打开 `embedding-history.json`，观察正确片段的分类损失 `ce` 和文档向量约束 `kl`。首步 LoRA 增量为零，因此此时 KL 通常极小。

**完整训练和评估**接着执行下列命令。只要已准备语料，就可以跳过上面的八题训练。每个阶段都使用 `delaware/work/` 下的本地结果。精排阶段还会下载 TinyBERT。

```sh
python delaware/train.py embed
python delaware/embedding.py --tuned
python delaware/rerank.py
python delaware/evaluate.py
python replay.py --trace delaware/work/local.jsonl
```

第一步自动建立原版索引，第二步用微调权重重新编码同一批 136,800 个片段。两个索引都支持按批次断点续建。已有完整模型时训练命令会停止，想重新训练可先将对应输出移出工作目录。完整运行的计算量主要来自整库编码和 1,750 次精排器参数更新。

## 语料怎样还原

[prepare.py](prepare.py) 只在显式指定 `--download` 时下载缺少的语料及分词器。也可以事先将下表的两个文件放到 `delaware/work/`，执行 `python delaware/prepare.py`。已建库时该命令会重新核对数据库与输入，`--rebuild` 可从源文件重建。模型缓存默认位于 `delaware/work/hf/`，可用 `HF_HOME` 自定义。已离线缓存模型时指定对应的 `HF_HOME` 并设置 `HF_HUB_OFFLINE=1`。

| 本地文件 | 上游固定版本 | SHA-256 |
|---|---|---|
| opinions-2026-06-30.jsonl.gz | [DocketX 的 CourtListener Delaware 快照](https://huggingface.co/datasets/docketx/us-caselaw-de/tree/580d64358204360c7e8b2ff5a190188183e66179/data) | `abd46655c931f5902f036756497b8213357c782ae395da8e1ea5034ed1f3d9cf` |
| tokenizer.json | [NVIDIA Nemotron 3 Embed 8B 分词器](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/tree/70cddd3786bb2d033367b1d67646ea9fdc2aa5b9) | `797410dfb649a5b9ba92bc4fef7dbf4022d00e73de6867c4ac199a8846439421` |

只保留 2024 年 3 月 1 日前具备日期、案件 ID 和正文的意见，共 21,681 份，覆盖 21,145 个案件 ID。按 NVIDIA 分词器将正文切成最长 1,000 token 的片段，相邻片段重叠 250 token，再加上标题、法院与日期。每个片段的零基 ID 由固定的遍历顺序决定。[corpus.py](corpus.py) 会核验数据库全部逻辑记录的 SHA-256，再检查题目、引文及负例与所指片段是否一致。

## 怎样读一条训练样本

1. [训练题](inputs/train.jsonl) 每行代表一个问题。先用 `opinion` 和 `start_token` 定位片段，再核对案件 `case` 和正文哈希。1,000 题来自 DeepSeek Flash 的选页、出题和独立请求复核。三个阶段的温度依次为 0、0.7、0，均关闭 thinking。训练顺序已经固定。[测试题](inputs/test.jsonl) 是单独保留的 99 道 Qwen 合成题。
2. 68 道训练题和 9 道测试题以 `{}` 代替题干中的先例或机构名称。`read_split` 按 `question_spans` 从本地原片段补全这些词，再校验题干哈希。`evidence_span` 指向用单个空格归一化空白后的片段。这两类偏移都是 Python 字符位置，左闭右开。不要把未经还原的模板直接输入模型。
3. [候选片段](inputs/candidates.json) 的第 i 行数组对应第 i 道训练题。数组首项指向正例，其后是来自八个其他案件的随机负例。[排除清单](inputs/blocked.json) 中的 151 个案件 ID 不参与正负例训练，但仍在检索库内。清单涵盖测试来源、风格示例、先前标注候选和已识别的近重复。随机负例仍可能回答问题。
4. 召回器的输入是整段判例和问题。引文只用于定位和复核。它未作为单独的答案传给模型。

以下命令只展示第一题和对应的片段编号，不需要加载神经网络。

```sh
cd delaware
python -c 'from corpus import read_split, read_candidates; print(read_split("train")[0]["question"]); print(read_candidates()[0])'
cd ..
```

## 训练目标和比较边界

- [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) 将长片段拆成最长 512 token 的窗口。先按有效长度加权，再归一化为 384 维向量。基础权重冻结，在六层的 36 个线性投影上加 rank 16 的 LoRA。每批 8 题，AdamW 学习率 5e-5，一轮共 125 步。
- [train.py](train.py) 中的交叉熵让正确片段得分高于八个负例，温度为 0.05。KL 项约束文档相对于九个冻结文档向量的相似度分布，温度 0.2、权重 1。该公式是本实验对文档正则化的近似实现。
- [TinyBERT-L2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2/tree/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc) 从微调后 MiniLM 的高分结果中挑两个跨案难负例，再配六个随机负例。每批 4 题，使用成对 logistic 损失和 2e-6 学习率，训练七轮。长片段分窗时相邻窗口重叠 64 token，取最高分。
- 测试时每题先召回 100 个片段，再按配置精排。Recall@32K 计算阅读 32,000 token 时能看到多少已标注案件，最后一块只露出前缀也算。NDCG@10 使用每个案件首次出现的顺序。单来源标注可能漏掉同样有用的其他案件，不能据此推断法律回答正确率。
- 这套教学代码使用 PyTorch 编码和半精度向量文件。历史实验也使用过 MLX 编码和单精度聚合。近似并列的候选可能换位，硬负例和后续模型训练也可能随之改变。需要逐分重现存档分数时请使用 `replay.py`。

## 生成问题的过程

[提示词](prompts.json) 记录这次出题的三步系统指令及 10 个用于展示问法的种子。可以先挑一份公开判决，自己试一次。

1. 选页时，把同一份意见中至多四段候选内容的页号和预览交给模型。候选优先取同时含公司法主题词和裁判规则用语的段落。只要求返回页号。
2. 对选中的一页分句、编号，让模型提出一个问题并挑一个支持该问题的句子编号。允许跳过。用编号回取判决原句，防止模型生成引文时改写原话。
3. 另开请求给模型看问题、证据和原始页面，要求核查法院实际采纳的理由和限定条件。核验不通过或题干重复时丢弃。训练与核查都是同一模型，可能共同误读文本。

这是单案选页版。在独立试验里我们也试过让模型跨案搜索，但没有用它重做全部 1,000 题。[冻结的训练输入](inputs/train.jsonl) 覆盖本轮替换后的完整题集。项目只使用这些输入，不会启动付费生成。模板和自行重新出题得到的文本不保证逐字相同。

## 固定负例对照

用 `python delaware/rerank.py --frozen` 替换普通精排训练命令，可以直接使用[当次训练的片段编号](inputs/rerank-candidates.json)。两种模式只选其一。默认从微调模型的前 300 个片段里挖训练负例，测试检索仍然只取前 100 个片段。每组第一列是正例，接着两列是高分跨案片段，最后六列沿用召回训练的随机负例。程序排除留出案和明显重复的正文，但没有为这 2,000 个高分负例逐一做语义判定。这里的“负例”有误标风险。

## 从一个来源案扩展到多个相关案

在准备好语料后运行 `python delaware/review.py packet --limit 2` 生成两题试阅材料。去掉 `--limit 2` 生成全部 99 题。文件留在本机的 `delaware/work/review-99/`，同名目录存在时程序停止，防止覆盖人工工作。

- [候选池](inputs/review_pool.json) 合并每个系统前十个不同案件以及合成问题的来源案，同一题内去重并打乱顺序。共 2,136 个题案配对，尚未完成标注。评审材料隐藏了系统名称、排名和来源标签，评审人只读生成的材料。不同系统共同漏掉的案件仍可能缺失。
- 建议两名评审人独立在 labels.csv 里填写 grade 和 reason。0 表示不相关，1 表示有帮助，2 表示回答该问题必须考虑。给正分时标明依据。证据不足时先查完整判决，允许暂时留空等待复核。两人分歧交给第三人裁决，保留各版记录。不要把正式标注与四道机器评分混在一起。
- 对全部题案完成裁决后运行 `python delaware/review.py score delaware/work/review-99/labels.csv`。有空白、重复、缺失、未知编号、正分缺理由或某题没有正例时程序拒绝评分。不要为了通过检查强行赋予正分。没有正例的题需要复查题意或扩大候选池。
- 这批评审会改善现有合成题的标注。按律师真实工作需求独立出题、冻结未见测试集，仍然是另一项工作。

### 新增标注的重合风险

准备语料后运行 `python delaware/audit.py`。在固定参考训练记录中，99 个来源案和现有分级正例都没出现在训练候选里。新的 2,136 个待审题案配对涉及 1,296 个不同案件，其中 988 个配对的案子做过训练正例，合计 1,433 个配对的案子在训练正例或负例中出现过。这里统计的是配对数量，不能据此认定有 1,433 个相关案泄漏。候选可能完全不相关。

如果补标把以前见过的案件判为相关，当前权重上的重评分只能作为探索。严谨的对照需要先冻结题目与分级标签，把新相关案及近重复加入排除清单，重建训练组，然后再训练。不要为了让测试更容易而从检索库删除这些案件。
