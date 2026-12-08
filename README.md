# enterprise-doc-qa
本项目依据实际项目的的RAG流程完整构建，做了整体流程的基础改造：配置化、模块化、持久化、CLI/API、在线大模型可选调用（腾讯混元 / 通义千问）、离线降级。


## 1. 项目定位与能力

### 1.1 定位

一个可运行的企业内部制度文档问答系统：用户用自然语言提问，系统从企业制度库中检索相关片段，结合大语言模型（或离线抽取式生成）输出带引用来源的答案。

### 1.2 核心能力

| 能力 | 说明 |
| --- | --- |
| 多源数据接入 | 支持 API 抓取、本地 JSON、内置示例数据三种来源 |
| 数据清洗 | 统一字段为 `id/title/abstract/keywords`，去空白、补 ID、去重 |
| 文本向量化 | Transformers `[CLS]` 池化；模型不可用时自动降级为哈希向量 |
| 向量索引 | FAISS 支持 `IndexFlatL2` / `IndexIVFFlat` / `IndexIVFPQ` 三种结构 |
| 检索优化 | 动态 `nprobe` / `top_k`，余弦相似度重排序 |
| 答案生成 | 混元 `hy4`、千问 `qwen-max`、GPT-2、抽取式生成四选一 |
| 双模型融合 | 统一 LLM 门面，配置或单次调用选择 `hunyuan` / `qwen` |
| LLM-as-Judge | 任选模型作为裁判，严格 JSON 输出相关度/忠实度/引用质量 |
| 知识更新 | 增量写入向量库 + 后台定时更新线程 |
| 服务形态 | Python API、CLI、FastAPI HTTP 服务、简易 Web 页面 |

### 1.3 与 chapter11.py 的对应关系

| 源码步骤 | 项目实现 |
| --- | --- |
| `fetch_medical_data` / `clean_data` | `data_source.fetch_enterprise_data` / `clean_data` |
| `AutoTokenizer` + `AutoModel` + `[CLS]` 嵌入 | `embedding.TransformerEmbedder` |
| `IndexFlatL2` | `indexing.FaissIndex(index_type="flat")` |
| `IndexIVFFlat` + `nprobe` | `indexing.FaissIndex(index_type="ivf")` |
| `IndexIVFPQ` + `m` / `n_bits` | `indexing.FaissIndex(index_type="ivfpq")` |
| `search_*_documents` / `dynamic_search_*` | `retrieval.Retriever` 的四个检索方法 |
| `rerank_results`（余弦相似度） | `retrieval.Retriever.rerank_results` |
| `GPT2LMHeadModel` + Prompt 调优 | `generation.TransformerGenerator`（`generation.backend="gpt2"`） |
| 混元 / 千问 + 评测裁判 | `llm.llm_invoke` / `llm.llm_judge`、`generation.APILLMGenerator` |
| `update_knowledge_base` | `system.EnterpriseRAGSystem.refresh` / `start_update_scheduler` |
| `test_medical_rag_system.py` | `tests/test_smoke.py` + `scripts/demo.py` |

---

## 2. 架构与数据流

```text
                         ┌──────────────────────┐
                         │  数据源 API / 本地 JSON │
                         └──────────┬───────────┘
                                    │ fetch / load
                                    ▼
                         ┌──────────────────────┐
                         │ data_source.clean_data│  清洗、补 ID、去重
                         └──────────┬───────────┘
                                    │ DataFrame(id,title,abstract,keywords)
                                    ▼
              ┌─────────────────────────────────────────┐
              │ embedding.TransformerEmbedder / HashEmbedder │
              │  title + abstract → 向量（float32）        │
              └──────────┬──────────────────────────────┘
                         ▼
        ┌────────────────────────────────────────┐
        │ indexing.FaissIndex (flat / ivf / ivfpq) │  索引 + ID 映射
        └──────────┬─────────────────────────────┘
                   ▼
       ┌────────────────────────────────────┐
       │ retrieval.Retriever                 │  检索 → SearchResult
       │ dynamic nprobe + cosine rerank      │
       └──────────┬─────────────────────────┘
                  ▼
   ┌──────────────────────────────────────────────┐
   │ generation.APILLMGenerator / TransformerGenerator / Extractive │
   │  上下文拼装 → Prompt → 混元 / 千问 / GPT-2 / 抽取式 │
   └──────────┬───────────────────────────────────┘
              ▼
   ┌──────────────────────────────────────────────┐
   │ system.EnterpriseRAGSystem.answer()           │
   │  返回 answer + sources + trace                │
   └──────────┬───────────────────────────────────┘
              ├──▶ CLI (edoc_rag.cli)
              ├──▶ FastAPI (edoc_rag.api) + web/index.html
              └──▶ LLM-as-Judge (llm.llm_judge)
```

离线链路（索引构建）与在线链路（问答）共享同一份 `docstore` 与 FAISS 索引；知识库更新通过 `refresh()` 增量写入，并可后台定时执行。

---

## 3. 目录结构

```text
enterprise-doc-qa/
├── config/
│   └── config.json                      全局配置
├── data/
│   └── samples/
│       └── enterprise_documents.json    16 篇示例企业制度文档
├── edoc_rag/
│   ├── __init__.py                      包入口，导出 EnterpriseRAGSystem
│   ├── config.py                        配置加载与路径解析
│   ├── data_source.py                   Step 1-2：抓取 / 加载 / 清洗
│   ├── embedding.py                     Step 3：向量化 + 离线降级
│   ├── indexing.py                      Step 4：FAISS 索引与持久化
│   ├── retrieval.py                     Step 4-5：检索、动态参数、重排序
│   ├── generation.py                    Step 6-7：答案生成与后端工厂
│   ├── llm_hunyuan.py                   腾讯混元 TokenHub 接入
│   ├── llm_qwen.py                      阿里云百炼 DashScope 接入
│   ├── llm.py                           统一 LLM 门面 / provider 路由 / 裁判
│   ├── system.py                        全流程装配、问答、知识更新
│   ├── cli.py                           命令行入口
│   └── api.py                           FastAPI 服务
├── scripts/
│   └── demo.py                          端到端演示
├── tests/
│   └── test_smoke.py                    冒烟测试
├── web/
│   └── index.html                       简易问答页面
├── .env.example                         密钥模板
├── .gitignore                           忽略 .env、var/ 等
├── README.md                            快速说明
├── requirements.txt                     依赖清单
└── var/                                 运行时产物（自动生成，已忽略）
    ├── faiss.index
    ├── faiss.json
    └── docstore.json
```

---

## 4. 快速开始

```powershell
cd C:\Users\du\Desktop\enterprise-doc-qa
pip install -r requirements.txt

# 复制密钥模板并按需填写 TENCENT_API_KEY / DASHSCOPE_API_KEY
Copy-Item .env.example .env

# 连通性测试
python -m edoc_rag.cli ping
python -m edoc_rag.cli ping --provider qwen

# 构建索引
python -m edoc_rag.cli build

# 问答（带引用）
python -m edoc_rag.cli ask "差旅住宿费标准是多少？"
python -m edoc_rag.cli ask "合同用印需要哪些审批？" --provider qwen

# 阈值过滤（绝对 0.6 + 相对最高分 0.85，取较大值）
python -m edoc_rag.cli ask "合同用印需要哪些审批？" --threshold 0.6 --relative-threshold 0.85

# 仅检索并过滤低分文档
python -m edoc_rag.cli search "合同审批流程" --threshold 0.6

# LLM-as-Judge
python -m edoc_rag.cli judge "合同用印需要哪些审批？" --expected "会签、100 万阈值"

# 端到端演示
python scripts\demo.py

# 测试
python -m unittest discover -s tests

# HTTP 服务
python -m edoc_rag.cli serve
# 浏览器打开 http://127.0.0.1:8000/
```

---

## 5. 配置说明（`config/config.json`）

| 配置段 | 关键字段 | 说明 |
| --- | --- | --- |
| `data` | `source` | `sample` / `local` / `api`；API 失败自动回退本地示例 |
| `data` | `api_url` / `sample_file` / `request_timeout` | 数据源地址与超时 |
| `embedding` | `model_candidates` | 依次尝试的本地/在线嵌入模型；全部失败用哈希向量 |
| `embedding` | `max_length` / `pooling` / `batch_size` / `device` | 嵌入推理参数；`pooling=cls` 对应源码 |
| `embedding` | `hash_dim` | 离线降级向量维度 |
| `index` | `type` | `flat` / `ivf` / `ivfpq` |
| `index` | `nlist` / `m` / `n_bits` / `nprobe` | FAISS IVF/IVFPQ 参数；小语料自动缩小 `nlist`、降低 `n_bits` |
| `index` | `top_k` | 默认召回条数 |
| `retrieval` | `use_rerank` | 是否按余弦相似度重排序 |
| `retrieval` | `score_threshold` | 余弦相似度绝对阈值，默认 `0.6` |
| `retrieval` | `relative_threshold` | 相对最高分的比例阈值，默认 `0.85`；与绝对阈值取较大值作为最终 cutoff |
| `llm` | `provider` | `auto`（混元优先、其次千问）/ `hunyuan` / `qwen` |
| `llm` | `base_url` / `model_name` / `api_key_env` | 混元 TokenHub 参数，默认模型 `hy4` |
| `llm` | `temperature` / `timeout` / `system_prompt` | 温度、超时、裁判系统提示词 |
| `llm.qwen` | `model_name` / `api_key_env` / `result_format` | 千问参数，默认 `qwen-max` |
| `generation` | `backend` | `auto` / `hunyuan` / `qwen` / `gpt2` / `extractive` |
| `generation` | `hunyuan_prompt` / `hunyuan_optimized_prompt` / `hunyuan_system_prompt` | 在线模型共用的 Prompt 模板，支持 `{query}` / `{context}` |
| `generation` | `prompt` / `max_new_tokens` / `num_beams` 等 | GPT-2 后端参数 |
| `update` | `interval` | 后台知识库更新间隔（秒），默认一天 |
| `storage` | `dir` / `index_file` / `docstore_file` | 持久化路径 |

密钥只从环境变量或 `.env` 读取，不写入源码；`.env` 已在 `.gitignore` 中。

---

## 6. 模块详解

### 6.1 `edoc_rag/config.py`

**作用**：集中配置加载。定义项目根目录 `PROJECT_ROOT`，`load_config()` 读取 `config/config.json`，`resolve_path()` 把配置中的相对路径解析为项目根目录下的绝对路径。

**关键点**：所有其他模块都通过它获取参数，避免魔法值散落；测试可传入临时配置路径。

### 6.2 `edoc_rag/data_source.py`

**作用**：对应源码 Step 1-2。

- `fetch_enterprise_data()`：`requests.get` 抓取企业文档 API，兼容返回数组或 `{data:[...]}` / `{documents:[...]}`。
- `load_local_documents()`：加载本地 JSON 数组。
- `clean_text()`：换行/多空格归一。
- `clean_data()`：构建标准 DataFrame，字段为 `id/title/abstract/keywords`；`content` 会自动映射为 `abstract`；过滤空标题或空正文；缺失 ID 自动补 `DOC-xxxx`；按 ID 去重。
- `preprocess_documents()`：对原始字典原地清洗（保留源码函数名）。
- `load_documents()`：按 `data.source` 三选一加载，失败回退示例文档。

### 6.3 `edoc_rag/embedding.py`

**作用**：对应源码 Step 3，把文本变成向量。

- `TransformerEmbedder`：用 `AutoTokenizer` / `AutoModel` 加载模型，取 `[CLS]` 隐藏状态（`pooling=cls`）或 mask mean pooling；先尝试本地缓存 `local_files_only=True`，失败再联网；输出 `float32` 矩阵。
- `HashEmbedder`：离线降级方案，字符 uni/bi-gram 经 blake2b 哈希投影到固定维度并 L2 归一化；确定性、零依赖，保证无网络/无模型时仍可运行。
- `create_embedder()`：按 `model_candidates` 依次尝试，全失败降级哈希向量。

### 6.4 `edoc_rag/indexing.py`

**作用**：对应源码 Step 4，封装 FAISS 三种索引。

- `FaissIndex.build()`：
  - `flat`：`IndexFlatL2`，精确检索
  - `ivf`：`IndexIVFFlat`，训练后再写入，`nprobe` 控制检索聚类数
  - `ivfpq`：`IndexIVFPQ`，乘积量化；自动修正 `m` 使其整除维度，并自动降低 `n_bits` 以满足小语料训练样本要求
- `search()`：动态覆盖 `nprobe`，返回 `(distances, indices)`。
- `add()`：增量写入并维护 `id_to_index` 映射（对应源码的 `id_to_index`）。
- `save()` / `load()`：`faiss.write_index` + JSON 元数据，持久化索引类型、维度、ID 映射。

### 6.5 `edoc_rag/retrieval.py`

**作用**：对应源码 Step 4-5。

- `SearchResult`：检索结果数据类，含 `id/title/abstract/distance/keywords/embedding/similarity_score`，`to_dict()` 用于 API 输出。
- `Retriever._to_results()`：把 FAISS 返回的 `(dist, idx)` 映射回文档库记录，跳过 `-1` 无效索引。
- `search_similar_documents()` / `search_documents()` / `search_optimized_documents()`：对应源码三个查询函数，统一走当前索引。
- `dynamic_search_documents()`：支持动态 `top_k` / `nprobe`。
- `rerank_results()`：用 `sklearn.metrics.pairwise.cosine_similarity` 对候选打分；`sort=True` 时降序排列，`sort=False` 时只补分数不打乱顺序（供阈值过滤使用）。

### 6.6 `edoc_rag/generation.py`

**作用**：对应源码 Step 6-7，把检索结果变成自然语言答案。

- `build_context()`：把文档拼成带 `[ID]` 的上下文。
- `ExtractiveGenerator`：默认离线生成器，输出带引用 ID 的摘要式答案；所有模型失败时兜底，保证系统可用。
- `TransformerGenerator`：源码的 GPT-2 方案；支持 `max_new_tokens`、`num_beams`、`no_repeat_ngram_size` 等参数。
- `APILLMGenerator`：通过统一门面调用混元或千问；单次调用可用 `provider` 覆盖；调用失败自动回退抽取式生成。
- `HunyuanGenerator = APILLMGenerator`：兼容旧名称。
- `create_generator()`：按 `generation.backend` 选择后端；`auto` 时从 `llm.provider` 推导，无在线密钥则抽取式。

### 6.7 `edoc_rag/llm_hunyuan.py`

**作用**：腾讯混元 TokenHub 接入。

- `load_env()`：优先用 `python-dotenv` 加载 `.env`，否则用轻量解析器（无额外依赖）。
- `llm_config()`：默认配置与 `config.json` 合并。
- `get_api_key()` / `masked_api_key()` / `is_available()`：密钥读取、掩码展示、可用性判断。
- `create_client()`：`OpenAI(api_key=..., base_url=..., timeout=...)`，完全对标你提供的接入代码。
- `llm_invoke()`：`chat.completions.create(model="hy4", messages=[system,user], temperature=...)`；异常统一包装为 `LLMError`。
- `llm_judge()`：单模型版评测裁判，严格 JSON 输出。
- `_parse_judge_output()`：兼容纯 JSON、```json 代码块、带前后缀文本三种输出；导出别名 `parse_judge_output` 供统一门面复用。

### 6.8 `edoc_rag/llm_qwen.py`

**作用**：阿里云百炼 DashScope / Qwen 接入。

- `qwen_config()`：默认 `model_name=qwen-max`、`result_format=message`、`api_key_env=DASHSCOPE_API_KEY`。
- `llm_invoke()`：按你提供的示例调用 `dashscope.Generation.call(model=..., messages=..., result_format="message")`，检查 `status_code` 并解析 `output.choices[0].message.content`。
- 依赖 `dashscope` 延迟导入，未安装时给出明确提示；异常统一包装为 `QwenError`。

### 6.9 `edoc_rag/llm.py`

**作用**：统一 LLM 门面，实现“两者融合可选调用”。

- `PROVIDERS = ("hunyuan", "qwen")`。
- `resolve_provider(config, provider)`：`auto` 时优先混元、其次千问；显式指定则校验后返回。
- `is_available()` / `any_available()` / `model_name()`：可用性查询。
- `llm_invoke()`：按 provider 分发，并把两家异常统一为 `LLMError`。
- `build_judge_prompt()` / `llm_judge()`：与具体模型无关的 LLM-as-Judge 实现，任选裁判。
- `describe()`：给 `/api/meta` 用，输出当前 provider、模型名、两家密钥掩码与配置状态。

### 6.10 `edoc_rag/system.py`

**作用**：全流程装配与业务入口，核心类 `EnterpriseRAGSystem`。

- 构造：加载配置，注入/创建 embedder 与 generator；支持测试时直接注入离线实现。
- `bootstrap()`：清洗文档 → 生成向量 → 构建 FAISS 索引 → 装配 Retriever。
- `save()` / `load()` / `ensure_ready()`：索引与文档库持久化；问答前自动加载或构建。
- `_search_internal()`：动态检索 + cosine 打分 + 绝对阈值/相对阈值过滤，并返回 `best_score`、`effective_threshold`、过滤前后数量等 trace 信息。
- `search()`：动态检索 + 阈值过滤，可覆盖 `top_k` / `nprobe` / 两个阈值。
- `format_threshold_summary()`：把阈值过程转成可读文本，说明原始召回数、各候选分数、最终 cutoff、拦截数与保留数。
- `answer()`：组装 `answer / sources / retrieval_summary / trace`；`provider` 和阈值参数可临时覆盖配置。哈希降级嵌入未显式指定阈值时自动跳过过滤。
- `answer_document_query()` / `answer_query_with_optimization()`：对应源码两个问答函数。
- `ping_llm()` / `judge()`：连通性测试与 LLM-as-Judge，失败返回结构化错误。
- `refresh()`：按 ID 去重后增量写入向量库与文档库并保存。
- `update_knowledge_base()` / `start_update_scheduler()` / `stop_update_scheduler()`：源码定时更新逻辑的线程化实现。
- `status()`：输出模型、索引、文档、更新线程等状态，含两家模型密钥掩码。

### 6.11 `edoc_rag/cli.py`

**作用**：命令行入口。

子命令：`build`、`ask`、`search`、`refresh`、`status`、`demo`、`ping`、`judge`、`serve`。

`ask` / `ping` / `judge` 支持 `--provider auto|hunyuan|qwen`，实现单次调用切换模型。

### 6.12 `edoc_rag/api.py`

**作用**：FastAPI HTTP 服务，同时托管 `web/index.html`。

主要端点：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 简易问答页面 |
| GET | `/api/meta` | 系统状态与模型掩码 |
| POST | `/api/model/ping?provider=...` | 模型连通性测试 |
| POST | `/api/ask` | 问答，返回 `answer` / `sources` / `retrieval_summary` / `trace`；支持 `provider` / `threshold` / `relative_threshold` 字段 |
| POST | `/api/eval/judge` | LLM-as-Judge，支持 `provider` 字段 |
| POST | `/api/search` | 仅检索，同样支持两个阈值参数 |
| POST | `/api/rebuild` | 重建索引 |
| POST | `/api/refresh` | 增量更新 |
| POST | `/api/updater/start` / `/stop` | 启停后台更新 |

### 6.13 `scripts/demo.py`

**作用**：端到端演示：构建索引 → 4 个典型问题问答 → 增量加一篇文档 → 保存并打印状态。

### 6.14 `tests/test_smoke.py`

**作用**：离线冒烟测试。用 `HashEmbedder(64)` + `ExtractiveGenerator` 注入，避免下载模型或联网；覆盖：

1. 索引构建与检索
2. `flat` / `ivf` / `ivfpq` 三种索引
3. 问答包含引用来源
4. 增量更新与持久化重载

### 6.15 `web/index.html`

**作用**：FastAPI 托管的轻量前端：输入问题 → POST `/api/ask` → 展示答案与引用来源；顶部展示索引与模型状态。

---

## 7. 服务与调用示例

### 7.1 Python API

```python
from edoc_rag.system import EnterpriseRAGSystem

system = EnterpriseRAGSystem()
system.bootstrap()
result = system.answer("合同用印需要哪些审批？")
print(result["answer"])
print(result["sources"][0]["title"])

system.answer("合同用印需要哪些审批？", provider="qwen")   # 临时切千问
system.answer_query_with_optimization("员工入职需要提交什么材料？")
system.judge("合同用印需要哪些审批？", result, provider="hunyuan")
system.ping_llm("qwen")
system.save()
```

### 7.2 HTTP API

```powershell
curl -X POST http://127.0.0.1:8000/api/ask -H "Content-Type: application/json" -d "{\"query\":\"差旅住宿费标准是多少？\",\"provider\":\"qwen\"}"
curl -X POST "http://127.0.0.1:8000/api/model/ping?provider=hunyuan"
curl -X POST http://127.0.0.1:8000/api/eval/judge -H "Content-Type: application/json" -d "{\"query\":\"问题\",\"answer\":\"答案\",\"provider\":\"qwen\"}"
```

---

## 8. 设计取舍与降级策略

| 场景 | 处理 |
| --- | --- |
| 无 Transformers 模型 / 无网络 | `HashEmbedder` 离线哈希向量，系统仍可建索引与问答 |
| Embedding 维度与 IVFPQ 的 `m` 不整除 | 自动选不超过 `m` 的最大可整除值 |
| IVFPQ 训练样本不足 `2^n_bits` | 自动降低 `n_bits` |
| IVF 小语料不足以训练 `nlist=100` | 自动缩小 `nlist` 为 `max(1, n//4)` |
| 混元 / 千问未配置密钥 | 对应 provider 不可用；`backend=auto` 回退抽取式生成 |
| 在线模型调用失败（如混元 402 额度耗尽） | 问答自动回退抽取式；`ping` / `judge` 返回结构化错误 |
| API 数据源不可用 | 回退内置示例文档 |
| 索引文件已存在 | `ensure_ready()` 自动加载，跳过重复嵌入 |

---

## 9. 验证与已知限制

- 在接入 Qwen 之前，4 项冒烟测试曾全部通过；CLI 问答、FastAPI `/api/meta`、`/api/ask` 也曾验证可用。
- 加入相似度阈值过滤后，`python -m unittest discover -s tests` 4 项测试全部通过；默认阈值下“合同用印需要哪些审批？”只召回 1 篇高相关文档，低分但正确的文档（如“机密数据可以发到个人邮箱吗？”得分 0.604）仍会保留。
- 混元密钥可通过鉴权，但账户免费额度已耗尽（HTTP 402）；开通后付费后无需改代码即可恢复混元生成。
- 千问需要用户自行在 `.env` 填写 `DASHSCOPE_API_KEY`；未填写时 `provider=qwen` 会返回明确错误并回退。
- 当前文档库与索引持久化在 `var/`；大规模生产应替换为 Milvus / pgvector，并在召回前增加密级与权限过滤。

---

## 10. 完整源码

### 10.1 `requirements.txt`

````text
# 与 chapter11.py 对应的依赖
requests>=2.31
pandas>=2.0
numpy>=1.24
faiss-cpu>=1.7.4
transformers>=4.35
torch>=2.0
scikit-learn>=1.3

# HTTP 服务（可选，python -m edoc_rag.cli serve）
fastapi>=0.110
uvicorn[standard]>=0.27
python-multipart>=0.0.9

# 腾讯混元 TokenHub（OpenAI 兼容）
openai>=1.30,<3
python-dotenv>=1.0

# 阿里云百炼通义千问（DashScope）
dashscope>=1.14
````

### 10.2 `.env.example`

````text
# 腾讯混元 TokenHub API Key（已加入 .gitignore）
TENCENT_API_KEY=sk-your-hunyuan-key-here

# 阿里云百炼 DashScope API Key（通义千问 qwen-max）
DASHSCOPE_API_KEY=sk-your-dashscope-key-here
````

### 10.3 `.gitignore`

````text
__pycache__/
*.pyc
.env
var/
*.egg-info/
.pytest_cache/
````

### 10.4 `config/config.json`

````json
{
  "data": {
    "source": "sample",
    "api_url": "https://example.com/enterprise-docs-api",
    "sample_file": "data/samples/enterprise_documents.json",
    "request_timeout": 15
  },
  "embedding": {
    "model_candidates": [
      "BAAI/bge-small-zh-v1.5",
      "distilbert-base-uncased"
    ],
    "max_length": 512,
    "pooling": "cls",
    "batch_size": 16,
    "device": "cpu",
    "hash_dim": 256
  },
  "index": {
    "type": "flat",
    "nlist": 100,
    "m": 8,
    "n_bits": 8,
    "nprobe": 10,
    "top_k": 5
  },
  "retrieval": {
    "use_rerank": true,
    "metric": "cosine",
    "score_threshold": 0.6,
    "relative_threshold": 0.85
  },
  "llm": {
    "provider": "auto",
    "base_url": "https://tokenhub.tencentmaas.com/v1",
    "model_name": "hy4",
    "api_key_env": "TENCENT_API_KEY",
    "temperature": 0.1,
    "timeout": 30,
    "system_prompt": "你是一个专业的AI Agent评测裁判。请严格按照评测规则输出JSON格式结果，不要输出任何多余内容。",
    "qwen": {
      "model_name": "qwen-max",
      "api_key_env": "DASHSCOPE_API_KEY",
      "result_format": "message",
      "temperature": 0.1
    }
  },
  "generation": {
    "backend": "auto",
    "enabled": false,
    "model_name": "gpt2",
    "max_length": 200,
    "max_new_tokens": 200,
    "num_beams": 5,
    "temperature": 0.7,
    "top_p": 0.9,
    "no_repeat_ngram_size": 2,
    "prompt": "Question: {query}\nContext: Below are relevant enterprise documents:\n{context}\nProvide an accurate, concise and professional answer based on the provided information.",
    "hunyuan_system_prompt": "你是企业知识库问答助手。只能依据给定文档回答，答案简洁准确，并在句末用 [文档ID] 标注引用；文档不足时说明不确定，不要编造。",
    "hunyuan_prompt": "请回答下面的问题。\n\n问题：{query}\n\n企业文档：\n{context}\n\n回答要求：先给出结论，再补充必要的制度依据，并使用 [文档ID] 标注来源。",
    "hunyuan_optimized_prompt": "请作为企业制度专家回答下面的问题。\n\n问题：{query}\n\n企业文档：\n{context}\n\n回答要求：分点说明结论、适用条件和审批/办理流程，逐条使用 [文档ID] 标注来源；信息不足时明确指出缺失内容。"
  },
  "update": {
    "enabled": false,
    "interval": 86400
  },
  "storage": {
    "dir": "var",
    "index_file": "faiss.index",
    "docstore_file": "docstore.json"
  }
}
````

### 10.5 `data/samples/enterprise_documents.json`

````json
[
  {
    "id": "FIN-001",
    "title": "员工费用报销管理办法",
    "abstract": "员工因公发生的费用应在事项完成后30日内提交报销申请。报销单据需附发票、审批单及费用明细，单笔金额超过5000元须部门负责人和财务负责人双重审批。财务部门在收到合规单据后5个工作日内完成审核与付款。",
    "keywords": ["报销", "发票", "审批", "财务"]
  },
  {
    "id": "FIN-002",
    "title": "差旅费与出差标准规定",
    "abstract": "出差申请须提前在OA系统提交并说明事由、行程和预算。一线城市住宿费上限为每晚600元，其他城市为每晚400元；市内交通费每人每天不超过80元。超标费用需书面说明并经分管副总审批后方可报销。",
    "keywords": ["差旅", "住宿", "交通", "预算"]
  },
  {
    "id": "HR-001",
    "title": "考勤与休假管理制度",
    "abstract": "公司实行弹性工作制，核心工作时间为10:00至16:00。员工请假须提前在人事系统申请，年假需提前3个工作日申请，病假需提供二级及以上医院证明。未经批准缺勤超过3天视为旷工，连续旷工15天可解除劳动合同。",
    "keywords": ["考勤", "年假", "病假", "旷工"]
  },
  {
    "id": "HR-002",
    "title": "薪酬发放与个税申报流程",
    "abstract": "工资按月于次月15日发放，遇节假日提前至最近工作日。薪酬构成包括基本工资、绩效工资和补贴，绩效工资依据季度考核结果核算。人力资源部于每月10日前完成个税专项附加扣除核对，并通过薪酬系统发放工资条。",
    "keywords": ["薪酬", "工资", "个税", "绩效"]
  },
  {
    "id": "HR-003",
    "title": "新员工入职与试用期规范",
    "abstract": "新员工入职当天须提交身份证明、学历证明和离职证明，并完成劳动合同签署与账号开通。试用期为3个月，试用期内由直属主管进行月度评估。转正需提交转正申请并通过部门负责人审批，未通过者依法解除劳动合同。",
    "keywords": ["入职", "试用期", "转正", "劳动合同"]
  },
  {
    "id": "HR-004",
    "title": "绩效考核与评级办法",
    "abstract": "绩效考核每季度进行一次，采用目标达成度、协作表现和能力成长三个维度，权重分别为60%、20%和20%。考核结果分为S、A、B、C、D五档，C及以下员工须制定为期一个月的绩效改进计划。考核结果作为晋升与奖金分配依据。",
    "keywords": ["绩效", "考核", "评级", "改进计划"]
  },
  {
    "id": "HR-005",
    "title": "员工培训与外部学习支持政策",
    "abstract": "员工每年可申请不少于40学时的内部培训，外部课程需经部门负责人批准并签订服务期协议。取得与岗位相关的职业资格证书可申请报销考试费用，报销上限为3000元。培训结束后需在部门内进行一次知识分享。",
    "keywords": ["培训", "学习", "证书", "报销"]
  },
  {
    "id": "IT-001",
    "title": "信息安全管理与数据分类分级规范",
    "abstract": "公司数据分为公开、内部、机密和绝密四级。机密及以上数据传输必须加密，禁止通过个人邮箱或即时通讯工具外发。员工账号实行最小权限原则，离职当日须完成账号回收与权限审计。发生数据泄露须在1小时内上报安全部门。",
    "keywords": ["信息安全", "数据分级", "加密", "权限"]
  },
  {
    "id": "IT-002",
    "title": "信息系统账号与权限申请流程",
    "abstract": "业务系统账号须通过IT服务台提交申请，说明岗位、访问范围和所需权限。审批链条为直属主管、系统负责人和信息安全部门三级。临时权限有效期最长30天，到期自动回收。每季度进行一次权限复核并形成审计记录。",
    "keywords": ["账号", "权限", "审批", "审计"]
  },
  {
    "id": "IT-003",
    "title": "生产环境变更管理规范",
    "abstract": "生产环境变更须提交变更单，包含变更内容、回滚方案和风险评估。常规变更安排在每周二凌晨的维护窗口执行，紧急变更可走绿色通道但需在24小时内补交材料。变更失败须立即回滚并在两个工作日内提交复盘报告。",
    "keywords": ["变更", "生产环境", "回滚", "维护窗口"]
  },
  {
    "id": "IT-004",
    "title": "办公设备与固定资产管理制度",
    "abstract": "电脑、显示器等固定资产实行一物一码管理，由行政部登记台账。员工离职时须归还全部资产，如有损坏按折旧后价值赔偿。资产报废须由使用部门提出申请，经行政部与财务部联合验收后销毁并记录。",
    "keywords": ["固定资产", "设备", "台账", "报废"]
  },
  {
    "id": "LEG-001",
    "title": "合同审批与用印管理办法",
    "abstract": "业务合同须经业务部门、法务部和财务部会签，合同金额超过100万元须总经理审批。用印申请须附最终版合同文本和审批记录，印章由行政部专人保管并逐次登记。未经审批擅自用印属于严重违纪行为。",
    "keywords": ["合同", "审批", "用印", "法务"]
  },
  {
    "id": "LEG-002",
    "title": "采购申请与供应商准入流程",
    "abstract": "采购需求须在采购系统提交预算与需求说明，单笔金额20万元以上须三家比价。新供应商须提供营业执照、资质证明和开户信息，经采购部与法务部审核后进入合格供应商名录。验收合格后按合同约定账期付款。",
    "keywords": ["采购", "供应商", "比价", "验收"]
  },
  {
    "id": "OPS-001",
    "title": "客户服务响应与升级机制",
    "abstract": "客服工单按紧急程度分为四级，一级故障须15分钟内响应并通知值班经理，普通咨询在4小时内响应。超过承诺时限未解决的工单自动升级至部门主管。每月汇总客户满意度与工单解决率并纳入部门考核。",
    "keywords": ["客服", "工单", "升级", "满意度"]
  },
  {
    "id": "OPS-002",
    "title": "会议管理与纪要归档要求",
    "abstract": "公司级会议须提前一个工作日发出议程，会议纪要应在会后24小时内发布。纪要需包含决议事项、责任人和完成时间，待办事项录入任务系统跟踪。会议材料按密级归档至知识库，机密会议材料仅限参会人员查阅。",
    "keywords": ["会议", "纪要", "归档", "任务跟踪"]
  },
  {
    "id": "SEC-001",
    "title": "办公场所安全与访客管理规定",
    "abstract": "员工进入办公区须佩戴工牌，访客须在前台登记并领取临时访客证，由接待人全程陪同。严禁携带危险品进入办公场所，楼层消防通道须保持畅通。节假日离开办公区前须关闭电脑电源并锁好门窗。",
    "keywords": ["访客", "办公安全", "消防", "工牌"]
  }
]
````

### 10.6 `edoc_rag/__init__.py`

````python
"""企业文档问答系统（按 chapter11.py 的 RAG 流程完整实现）。"""

from .system import EnterpriseRAGSystem

__all__ = ["EnterpriseRAGSystem"]
__version__ = "1.0.0"
````

### 10.7 `edoc_rag/config.py`

````python
"""配置加载：所有参数与 chapter11.py 中的魔法值集中到 config/config.json。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_path(path: str | Path) -> Path:
    """将配置中的相对路径解析为项目根目录下的绝对路径。"""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
````

### 10.8 `edoc_rag/data_source.py`

````python
"""Step 1-2：数据源抓取、清洗与标准化。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import resolve_path


def fetch_enterprise_data(api_url: str, timeout: int = 15) -> list[dict[str, Any]] | None:
    """从企业文档 API 抓取原始数据（对应 chapter11.py 的 fetch_medical_data）。"""
    try:
        response = requests.get(api_url, timeout=timeout)
    except requests.RequestException as exc:
        print(f"抓取数据失败: {exc}")
        return None

    if response.status_code != 200:
        print(f"抓取数据失败，HTTP 状态码: {response.status_code}")
        return None

    payload = response.json()
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("documents", []))
    return payload if isinstance(payload, list) else None


def load_local_documents(path: str | Path) -> list[dict[str, Any]]:
    """加载本地 JSON 文档，便于无 API 环境构建知识库。"""
    file_path = resolve_path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        documents = json.load(fh)
    if not isinstance(documents, list):
        raise ValueError(f"文档文件必须是 JSON 数组: {file_path}")
    return documents


def clean_text(text: Any) -> str:
    """去除首尾空白并把换行/多空格归一（中文场景保留大小写）。"""
    if text is None:
        return ""
    return " ".join(str(text).replace("\n", " ").split())


def clean_data(raw_data: list[dict[str, Any]] | None) -> pd.DataFrame:
    """清洗并标准化文档，返回包含 id/title/abstract/keywords 的 DataFrame。"""
    cleaned: list[dict[str, Any]] = []
    for item in raw_data or []:
        if not isinstance(item, dict):
            continue
        entry = {
            "id": str(item.get("id", "") or ""),
            "title": clean_text(item.get("title", "")),
            "abstract": clean_text(item.get("abstract", item.get("content", ""))),
            "keywords": item.get("keywords", []) or [],
        }
        if entry["title"] and entry["abstract"]:
            cleaned.append(entry)

    frame = pd.DataFrame(cleaned, columns=["id", "title", "abstract", "keywords"])
    if not frame.empty:
        missing_id = frame["id"].eq("")
        frame.loc[missing_id, "id"] = [f"DOC-{i:04d}" for i in range(missing_id.sum())]
        frame.drop_duplicates(subset=["id"], inplace=True)
        frame.reset_index(drop=True, inplace=True)
    return frame


def preprocess_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对原始文档字典做原地清洗（对应 chapter11.py 的 preprocess_documents）。"""
    for doc in documents:
        doc["title"] = clean_text(doc.get("title", ""))
        doc["abstract"] = clean_text(doc.get("abstract", doc.get("content", "")))
    return documents


def load_documents(config: dict[str, Any]) -> pd.DataFrame:
    """按照配置从 sample/local/api 三选一加载文档，失败时回退示例文档。"""
    data_cfg = config["data"]
    source = data_cfg.get("source", "sample")

    if source == "api":
        raw = fetch_enterprise_data(data_cfg["api_url"], data_cfg.get("request_timeout", 15))
        if raw:
            return clean_data(raw)
        print("API 无数据，回退到本地文档。")

    path = data_cfg.get("sample_file", "data/samples/enterprise_documents.json")
    if source == "local" and data_cfg.get("local_file"):
        path = data_cfg["local_file"]
    return clean_data(load_local_documents(path))
````

### 10.9 `edoc_rag/embedding.py`

````python
"""Step 3：文本向量化。

默认使用 Transformers 的 [CLS] 隐藏状态（与 chapter11.py 一致）；
模型不可用时自动降级为确定性哈希向量，保证项目离线可运行。
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np


class TransformerEmbedder:
    """使用 AutoTokenizer/AutoModel 生成句向量（CLS / mean pooling）。"""

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        pooling: str = "cls",
        batch_size: int = 16,
        device: str = "cpu",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        def load(local_only: bool):
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
            model = AutoModel.from_pretrained(model_name, local_files_only=local_only)
            return tokenizer, model

        try:
            self.tokenizer, self.model = load(True)
        except Exception:
            self.tokenizer, self.model = load(False)

        self.model.to(device)
        self.model.eval()
        self.torch = torch
        self.max_length = max_length
        self.pooling = pooling
        self.batch_size = batch_size
        self.device = device
        self.model_name = model_name
        with torch.no_grad():
            probe = self.tokenizer("向量维度探测", return_tensors="pt", truncation=True,
                                   max_length=max_length).to(device)
            self.dim = int(self.model(**probe).last_hidden_state.shape[-1])

    def generate_embedding(self, text: str) -> np.ndarray:
        """单条文本 -> 一维向量，对应 chapter11.py 的 generate_embedding。"""
        return self.generate_embeddings([text])[0]

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        """批量生成向量，返回 float32 矩阵 (n, dim)。"""
        vectors: list[np.ndarray] = []
        with self.torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                if self.pooling == "mean":
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                else:
                    pooled = hidden[:, 0, :]
                vectors.append(pooled.cpu().numpy().astype("float32"))
        return np.vstack(vectors) if vectors else np.zeros((0, self.dim), dtype="float32")


class HashEmbedder:
    """离线降级方案：字符 uni/bi-gram 哈希投影，确定性且无需下载模型。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model_name = "hash-fallback"

    def generate_embedding(self, text: str) -> np.ndarray:
        return self._embed(text)

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.vstack([self._embed(text) for text in texts])

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype="float32")
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", str(text).lower())
        grams = tokens + [f"{a}{b}" for a, b in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            vector[value % self.dim] += 1.0 if value & 1 else -1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


def create_embedder(config: dict[str, Any]) -> TransformerEmbedder | HashEmbedder:
    """优先加载配置中的模型列表，全部失败时使用哈希嵌入。"""
    embedding_cfg = config.get("embedding", {})
    candidates = embedding_cfg.get("model_candidates") or [embedding_cfg.get("model_name")]
    kwargs = {
        "max_length": embedding_cfg.get("max_length", 512),
        "pooling": embedding_cfg.get("pooling", "cls"),
        "batch_size": embedding_cfg.get("batch_size", 16),
        "device": embedding_cfg.get("device", "cpu"),
    }

    for model_name in candidates:
        if not model_name:
            continue
        try:
            embedder = TransformerEmbedder(model_name, **kwargs)
            print(f"Embedding 模型加载成功: {model_name} (dim={embedder.dim})")
            return embedder
        except Exception as exc:
            print(f"Embedding 模型 {model_name} 不可用: {type(exc).__name__}: {exc}")

    print("所有 Embedding 模型不可用，使用离线哈希向量。")
    return HashEmbedder(embedding_cfg.get("hash_dim", 256))
````

### 10.10 `edoc_rag/indexing.py`

````python
"""Step 4：FAISS 索引构建（Flat / IVF / IVFPQ）、增量更新与持久化。"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class FaissIndex:
    """封装 chapter11.py 中的三种索引结构，并补充保存/加载与增量写入。"""

    def __init__(self, dim: int, config: dict | None = None) -> None:
        config = config or {}
        self.dim = dim
        self.index_type = config.get("type", "flat")
        self.nlist = int(config.get("nlist", 100))
        self.m = int(config.get("m", 8))
        self.n_bits = int(config.get("n_bits", 8))
        self.nprobe = int(config.get("nprobe", 10))
        self.index: faiss.Index | None = None
        self.id_to_index: dict[int, str] = {}

    def build(self, embeddings: np.ndarray, doc_ids: list[str] | None = None) -> "FaissIndex":
        vectors = np.ascontiguousarray(embeddings, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"向量维度应为 (n, {self.dim})，实际为 {vectors.shape}")

        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(self.dim)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatL2(self.dim)
            nlist = min(self.nlist, max(1, len(vectors) // 4))
            self.index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_L2)
            self.index.train(vectors)
            self.index.nprobe = self.nprobe
        elif self.index_type == "ivfpq":
            quantizer = faiss.IndexFlatL2(self.dim)
            nlist = min(self.nlist, max(1, len(vectors) // 4))
            m = self._valid_m(self.m)
            # PQ 每个子量化器需要至少 2^n_bits 条训练样本；小语料自动降低位数。
            n_bits = min(self.n_bits, max(1, int(np.log2(max(2, len(vectors))))))
            self.index = faiss.IndexIVFPQ(quantizer, self.dim, nlist, m, n_bits)
            self.index.train(vectors)
            self.index.nprobe = self.nprobe
        else:
            raise ValueError(f"未知索引类型: {self.index_type}")

        self.index.add(vectors)
        self._sync_id_map(doc_ids)
        return self

    def _valid_m(self, requested: int) -> int:
        """PQ 子向量数必须能整除向量维度。"""
        for candidate in range(min(requested, self.dim), 0, -1):
            if self.dim % candidate == 0:
                return candidate
        return 1

    def _sync_id_map(self, doc_ids: list[str] | None) -> None:
        if doc_ids is not None:
            self.id_to_index = dict(zip(range(len(doc_ids)), doc_ids))
        elif not self.id_to_index:
            self.id_to_index = {i: str(i) for i in range(self.ntotal)}

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def search(self, query_embedding: np.ndarray, top_k: int = 5, nprobe: int | None = None):
        """返回 (distances, indices)，indices 中 -1 表示结果不足。"""
        if self.index is None:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        if nprobe is not None and hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe
        query = np.ascontiguousarray(query_embedding, dtype="float32")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        k = min(top_k, self.ntotal)
        if k == 0:
            return np.empty((1, 0)), np.empty((1, 0), dtype="int64")
        return self.index.search(query, k)

    def add(self, embeddings: np.ndarray, doc_ids: list[str] | None = None) -> None:
        """增量写入向量（对应 update_knowledge_base），并更新 ID 映射。"""
        if self.index is None:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        vectors = np.ascontiguousarray(embeddings, dtype="float32")
        start = self.ntotal
        self.index.add(vectors)
        if doc_ids:
            for offset, doc_id in enumerate(doc_ids):
                self.id_to_index[start + offset] = doc_id

    def save(self, index_path: str | Path, metadata_path: str | Path | None = None) -> None:
        if self.index is None:
            raise RuntimeError("索引尚未构建，无法保存")
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        meta_path = metadata_path or index_path.with_suffix(".json")
        with Path(meta_path).open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "dim": self.dim,
                    "index_type": self.index_type,
                    "nlist": self.nlist,
                    "m": self.m,
                    "n_bits": self.n_bits,
                    "nprobe": self.nprobe,
                    "id_to_index": {str(k): v for k, v in self.id_to_index.items()},
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, index_path: str | Path, metadata_path: str | Path | None = None) -> "FaissIndex":
        index_path = Path(index_path)
        meta_path = metadata_path or index_path.with_suffix(".json")
        with Path(meta_path).open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        instance = cls(meta["dim"], meta)
        instance.index = faiss.read_index(str(index_path))
        instance.id_to_index = {int(k): v for k, v in meta.get("id_to_index", {}).items()}
        return instance
````

### 10.11 `edoc_rag/retrieval.py`

````python
"""Step 4-5：向量检索、IVF/IVFPQ 检索、余弦重排序与动态参数查询。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .embedding import HashEmbedder, TransformerEmbedder
from .indexing import FaissIndex


@dataclass
class SearchResult:
    id: str
    title: str
    abstract: str
    distance: float
    keywords: list[str] = field(default_factory=list)
    embedding: np.ndarray | None = None
    similarity_score: float | None = None

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        data = {
            "id": self.id,
            "title": self.title,
            "abstract": self.abstract,
            "distance": float(self.distance),
            "keywords": self.keywords,
        }
        if self.similarity_score is not None:
            data["similarity_score"] = float(self.similarity_score)
        if include_embedding and self.embedding is not None:
            data["embedding"] = self.embedding.tolist()
        return data


class Retriever:
    """持有索引与文档库，提供 chapter11.py 中的各类检索函数。"""

    def __init__(
        self,
        index: FaissIndex,
        docstore: pd.DataFrame,
        embedder: TransformerEmbedder | HashEmbedder,
    ) -> None:
        self.index = index
        self.docstore = docstore
        self.embedder = embedder

    def _to_results(self, distances: np.ndarray, indices: np.ndarray) -> list[SearchResult]:
        results: list[SearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.docstore):
                continue
            row = self.docstore.iloc[int(idx)]
            embedding = row.get("embedding")
            results.append(
                SearchResult(
                    id=str(row["id"]),
                    title=str(row["title"]),
                    abstract=str(row["abstract"]),
                    distance=float(dist),
                    keywords=list(row.get("keywords", []) or []),
                    embedding=np.asarray(embedding) if embedding is not None else None,
                )
            )
        return results

    def search_similar_documents(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """平面索引检索（chapter11.py: search_similar_documents）。"""
        query_embedding = self.embedder.generate_embedding(query)
        distances, indices = self.index.search(query_embedding, top_k)
        return self._to_results(distances, indices)

    def search_documents(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """倒排索引检索（chapter11.py: search_medical_documents）。"""
        return self.search_similar_documents(query, top_k)

    def search_optimized_documents(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """IVFPQ 优化检索（chapter11.py: search_optimized_medical_documents）。"""
        return self.search_similar_documents(query, top_k)

    def dynamic_search_documents(
        self, query: str, top_k: int = 5, nprobe: int = 10
    ) -> list[SearchResult]:
        """动态调节 nprobe / top_k（chapter11.py: dynamic_search_medical_documents）。"""
        query_embedding = self.embedder.generate_embedding(query)
        distances, indices = self.index.search(query_embedding, top_k, nprobe=nprobe)
        return self._to_results(distances, indices)

    def rerank_results(
        self,
        query_embedding: np.ndarray,
        initial_results: list[SearchResult],
        sort: bool = True,
    ) -> list[SearchResult]:
        """按余弦相似度打分；sort=True 时重排序（chapter11.py: rerank_results）。"""
        query_vector = np.asarray(query_embedding, dtype="float64").reshape(1, -1)
        reranked: list[SearchResult] = []
        for result in initial_results:
            if result.embedding is None:
                result.similarity_score = -float(result.distance)
                reranked.append(result)
                continue
            doc_vector = np.asarray(result.embedding, dtype="float64").reshape(1, -1)
            result.similarity_score = float(cosine_similarity(query_vector, doc_vector)[0][0])
            reranked.append(result)
        if sort:
            reranked.sort(key=lambda item: item.similarity_score or 0.0, reverse=True)
        return reranked
````

### 10.12 `edoc_rag/generation.py`

````python
"""Step 6-7：答案生成。默认抽取式离线生成，可切换为 GPT-2 等生成模型。"""

from __future__ import annotations

from typing import Any

from . import llm
from .retrieval import SearchResult


def build_context(retrieved_docs: list[SearchResult]) -> str:
    """把检索到的文档拼接为上下文（对应 chapter11.py 的 context 构造）。"""
    return "\n".join(
        f"[{doc.id}] Title: {doc.title}. Abstract: {doc.abstract}" for doc in retrieved_docs
    )


class ExtractiveGenerator:
    """无需外部模型的抽取式生成器，保证开箱即用。"""

    def generate_response(self, query: str, retrieved_docs: list[SearchResult],
                          **kwargs: Any) -> str:
        if not retrieved_docs:
            return "未在知识库中找到与问题相关的内容，请补充资料或转人工处理。"

        lines = [f"根据知识库检索到 {len(retrieved_docs)} 份相关文档，回答如下："]
        for doc in retrieved_docs[:3]:
            summary = doc.abstract
            if len(summary) > 180:
                summary = summary[:180].rstrip("，。；、 ") + "……"
            lines.append(f"- 《{doc.title}》（{doc.id}）：{summary}")
        lines.append("如需执行具体操作，请以制度原文和主管部门意见为准。")
        return "\n".join(lines)

    def optimized_generate_response(self, query: str, retrieved_docs: list[SearchResult],
                                    **kwargs: Any) -> str:
        return self.generate_response(query, retrieved_docs, **kwargs)

    def generate_professional_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_response(query, retrieved_docs)


class TransformerGenerator:
    """GPT-2 / 兼容因果语言模型生成（chapter11.py 的 GPT2LMHeadModel 方案）。"""

    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = config.get("model_name", "gpt2")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)

        self.torch = torch
        self.device = config.get("device", "cpu")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.to(self.device)
        self.model.eval()
        self.config = config
        self.model_name = model_name

    def _build_prompt(self, query: str, retrieved_docs: list[SearchResult]) -> str:
        template = self.config.get(
            "prompt",
            "Question: {query}\nContext: {context}\nAnswer:",
        )
        return template.format(query=query, context=build_context(retrieved_docs))

    def _generate(self, prompt: str, **overrides: Any) -> str:
        params = {
            "max_new_tokens": self.config.get("max_new_tokens", 200),
            "num_beams": self.config.get("num_beams", 5),
            "no_repeat_ngram_size": self.config.get("no_repeat_ngram_size", 2),
            "early_stopping": True,
        }
        params.update(overrides)
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024,
                                truncation=True).to(self.device)
        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **params)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def generate_response(self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any) -> str:
        return self._generate(self._build_prompt(query, retrieved_docs), **kwargs)

    def optimized_generate_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_response(query, retrieved_docs, **kwargs)

    def generate_professional_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_response(query, retrieved_docs, **kwargs)


class APILLMGenerator:
    """通过统一 LLM 门面调用混元或千问生成答案；单次调用可覆盖 provider。"""

    def __init__(self, config: dict[str, Any], provider: str | None = None) -> None:
        self.config = config
        self.provider = provider or llm.resolve_provider(config)
        self.model_name = llm.model_name(config, self.provider)

    def _build_prompt(self, query: str, retrieved_docs: list[SearchResult], optimized: bool) -> str:
        key = "hunyuan_optimized_prompt" if optimized else "hunyuan_prompt"
        default = "问题：{query}\n企业文档：\n{context}\n请依据文档回答并标注来源。"
        template = self.config.get("generation", {}).get(key, default)
        return template.format(query=query, context=build_context(retrieved_docs))

    def _invoke(self, prompt: str, query: str, retrieved_docs: list[SearchResult],
                provider: str | None = None, **kwargs: Any) -> str:
        selected = provider or self.provider
        try:
            return llm.llm_invoke(
                prompt,
                config=self.config,
                provider=selected,
                system=self.config.get("generation", {}).get("hunyuan_system_prompt"),
                temperature=kwargs.get("temperature", 0.1),
            )
        except llm.LLMError as exc:
            print(f"{selected} 生成失败，回退抽取式生成: {exc}")
            return ExtractiveGenerator().generate_response(query, retrieved_docs)

    def generate_response(self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any) -> str:
        prompt = self._build_prompt(query, retrieved_docs, optimized=False)
        return self._invoke(prompt, query, retrieved_docs, **kwargs)

    def optimized_generate_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        return self.generate_professional_response(query, retrieved_docs, **kwargs)

    def generate_professional_response(
        self, query: str, retrieved_docs: list[SearchResult], **kwargs: Any
    ) -> str:
        prompt = self._build_prompt(query, retrieved_docs, optimized=True)
        return self._invoke(prompt, query, retrieved_docs, **kwargs)


HunyuanGenerator = APILLMGenerator

Generator = ExtractiveGenerator | TransformerGenerator | APILLMGenerator


def create_generator(config: dict[str, Any]) -> Generator:
    """backend: auto / hunyuan / qwen / gpt2 / extractive。

    auto：按 llm.provider 选择在线模型（混元优先，其次千问），均未配置则抽取式；
    未显式设置 backend 时保留旧配置语义（enabled=true 使用 GPT-2）。
    """
    gen_cfg = config.get("generation", {})
    backend = gen_cfg.get("backend")
    if backend is None:
        backend = "gpt2" if gen_cfg.get("enabled", False) else "extractive"
    if backend == "auto":
        backend = llm.resolve_provider(config) if llm.any_available(config) else "extractive"

    if backend == "extractive":
        return ExtractiveGenerator()
    if backend in ("hunyuan", "qwen"):
        if not llm.is_available(config, backend):
            print(f"{backend} 未配置密钥，使用抽取式生成。")
            return ExtractiveGenerator()
        try:
            generator = APILLMGenerator(config, provider=backend)
            print(f"在线生成模型就绪: {backend}/{generator.model_name}")
            return generator
        except Exception as exc:
            print(f"{backend} 初始化失败，使用抽取式生成: {type(exc).__name__}: {exc}")
            return ExtractiveGenerator()
    if backend == "gpt2":
        try:
            generator = TransformerGenerator(gen_cfg)
            print(f"生成模型加载成功: {generator.model_name}")
            return generator
        except Exception as exc:
            print(f"生成模型不可用，使用抽取式生成: {type(exc).__name__}: {exc}")
            return ExtractiveGenerator()
    raise ValueError(f"未知的生成后端: {backend}")
````

### 10.13 `edoc_rag/llm_hunyuan.py`

````python
"""腾讯混元（TokenHub）LLM 接入：OpenAI 兼容客户端封装与 LLM-as-Judge。"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .config import PROJECT_ROOT

class LLMError(RuntimeError):
    """混元服务不可用（鉴权、额度、网络等）。"""


DEFAULT_LLM_CONFIG: dict[str, Any] = {
    "base_url": "https://tokenhub.tencentmaas.com/v1",
    "model_name": "hy4",
    "api_key_env": "TENCENT_API_KEY",
    "temperature": 0.1,
    "timeout": 30,
    "system_prompt": (
        "你是一个专业的AI Agent评测裁判。请严格按照评测规则输出JSON格式结果，"
        "不要输出任何多余内容。"
    ),
}


def load_env() -> None:
    """加载项目根目录的 .env；未安装 python-dotenv 时使用轻量解析器。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def llm_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_LLM_CONFIG)
    merged.update((config or {}).get("llm", {}))
    return merged


def get_api_key(config: dict[str, Any] | None = None) -> str | None:
    load_env()
    cfg = llm_config(config)
    value = os.environ.get(cfg["api_key_env"], "").strip()
    return value or None


def masked_api_key(config: dict[str, Any] | None = None) -> str | None:
    key = get_api_key(config)
    if not key:
        return None
    return f"{key[:6]}***{key[-4:]}" if len(key) > 10 else "***"


def is_available(config: dict[str, Any] | None = None) -> bool:
    return get_api_key(config) is not None


def create_client(config: dict[str, Any] | None = None):
    """创建 OpenAI 兼容客户端，密钥只从环境变量或 .env 读取。"""
    key = get_api_key(config)
    if not key:
        raise RuntimeError(
            f"未配置混元 API Key，请设置环境变量 {llm_config(config)['api_key_env']} "
            "或在项目根目录 .env 中写入。"
        )
    from openai import OpenAI

    cfg = llm_config(config)
    return OpenAI(api_key=key, base_url=cfg["base_url"], timeout=cfg.get("timeout", 30))


def llm_invoke(
    prompt: str,
    config: dict[str, Any] | None = None,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """调用腾讯混元大模型，返回首条回复文本。"""
    cfg = llm_config(config)
    client = create_client(config)
    try:
        response = client.chat.completions.create(
            model=cfg["model_name"],
            messages=[
                {
                    "role": "system",
                    "content": system or "你是一个专业的企业知识库问答助手，回答须简洁准确。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=cfg.get("temperature", 0.1) if temperature is None else temperature,
        )
    except Exception as exc:
        raise LLMError(f"混元调用失败: {type(exc).__name__}: {exc}") from exc
    return response.choices[0].message.content or ""


def llm_judge(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    expected: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """LLM-as-Judge：按相关度、忠实度、引用质量输出严格 JSON 评测结果。"""
    cfg = llm_config(config)
    context = "\n".join(
        f"[{source.get('id', '?')}] {source.get('title', '')}: {source.get('abstract', '')}"
        for source in sources
    ) or "（无检索文档）"
    criteria = (
        "请从 relevance（答案与问题的相关度）、faithfulness（答案是否忠于给定文档）、"
        "citation（引用是否合理）三个维度各打 0-10 分，并给出 passed（是否通过）和 reason。"
    )
    if expected:
        criteria += f"\n参考答案要点：{expected}。请对照要点判断是否覆盖。"
    prompt = (
        f"{criteria}\n\n问题：{query}\n\n检索文档：\n{context}\n\n"
        f"待评测答案：\n{answer}\n\n"
        '只输出 JSON，格式：{"relevance": 0, "faithfulness": 0, "citation": 0, '
        '"passed": true, "reason": "..."}'
    )
    raw = llm_invoke(
        prompt,
        config=config,
        system=cfg["system_prompt"],
        temperature=cfg.get("temperature", 0.1),
    )
    return _parse_judge_output(raw)


def _parse_judge_output(raw: str) -> dict[str, Any]:
    """兼容 ```json 代码块与纯 JSON 输出。"""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            result = json.loads(text[start:end + 1])
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    return {"passed": False, "reason": "裁判输出无法解析为 JSON", "raw": raw}


parse_judge_output = _parse_judge_output
````

### 10.14 `edoc_rag/llm_qwen.py`

````python
"""阿里云百炼 DashScope 通义千问（Qwen）接入。"""

from __future__ import annotations

import os
from typing import Any

from .llm_hunyuan import load_env

DEFAULT_QWEN_CONFIG: dict[str, Any] = {
    "model_name": "qwen-max",
    "api_key_env": "DASHSCOPE_API_KEY",
    "result_format": "message",
    "temperature": 0.1,
}


class QwenError(RuntimeError):
    """千问服务不可用（未配置密钥、依赖缺失、调用失败等）。"""


def qwen_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_QWEN_CONFIG)
    merged.update((config or {}).get("llm", {}).get("qwen", {}) or {})
    return merged


def get_api_key(config: dict[str, Any] | None = None) -> str | None:
    load_env()
    value = os.environ.get(qwen_config(config)["api_key_env"], "").strip()
    return value or None


def masked_api_key(config: dict[str, Any] | None = None) -> str | None:
    key = get_api_key(config)
    if not key:
        return None
    return f"{key[:6]}***{key[-4:]}" if len(key) > 10 else "***"


def is_available(config: dict[str, Any] | None = None) -> bool:
    return get_api_key(config) is not None


def llm_invoke(
    prompt: str,
    config: dict[str, Any] | None = None,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """调用 dashscope.Generation.call，返回回复文本。"""
    cfg = qwen_config(config)
    key = get_api_key(config)
    if not key:
        raise QwenError(
            f"未配置千问 API Key，请设置环境变量 {cfg['api_key_env']} "
            "或在项目根目录 .env 中写入。"
        )
    try:
        import dashscope
    except ImportError as exc:
        raise QwenError("未安装 dashscope，请执行 pip install dashscope") from exc

    dashscope.api_key = key
    messages = [
        {"role": "system", "content": system or "你是一个专业的企业知识库问答助手，回答须简洁准确。"},
        {"role": "user", "content": prompt},
    ]
    try:
        response = dashscope.Generation.call(
            model=cfg["model_name"],
            messages=messages,
            result_format=cfg.get("result_format", "message"),
            temperature=cfg.get("temperature", 0.1) if temperature is None else temperature,
        )
    except Exception as exc:
        raise QwenError(f"千问调用失败: {type(exc).__name__}: {exc}") from exc

    status = getattr(response, "status_code", 200)
    if status != 200:
        raise QwenError(
            f"千问调用失败: status_code={status}, message="
            f"{getattr(response, 'message', '')}"
        )
    try:
        return response.output.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError) as exc:
        raise QwenError(f"千问返回格式无法解析: {exc}") from exc
````

### 10.15 `edoc_rag/llm.py`

````python
"""统一 LLM 门面：在混元（TokenHub）与千问（DashScope）之间选择调用。"""

from __future__ import annotations

from typing import Any

from . import llm_hunyuan, llm_qwen

PROVIDERS = ("hunyuan", "qwen")


class LLMError(RuntimeError):
    """任一在线模型服务调用失败。"""


def resolve_provider(config: dict[str, Any] | None = None, provider: str | None = None) -> str:
    """auto：优先混元，其次千问；也可显式指定 hunyuan / qwen。"""
    requested = provider or (config or {}).get("llm", {}).get("provider", "auto")
    if requested == "auto":
        if llm_hunyuan.is_available(config):
            return "hunyuan"
        if llm_qwen.is_available(config):
            return "qwen"
        return "hunyuan"
    if requested not in PROVIDERS:
        raise ValueError(f"未知 LLM 提供商: {requested}，可选 {PROVIDERS}")
    return requested


def is_available(config: dict[str, Any] | None = None, provider: str | None = None) -> bool:
    selected = resolve_provider(config, provider)
    if selected == "hunyuan":
        return llm_hunyuan.is_available(config)
    return llm_qwen.is_available(config)


def any_available(config: dict[str, Any] | None = None) -> bool:
    return llm_hunyuan.is_available(config) or llm_qwen.is_available(config)


def model_name(config: dict[str, Any] | None = None, provider: str | None = None) -> str:
    selected = resolve_provider(config, provider)
    if selected == "hunyuan":
        return llm_hunyuan.llm_config(config)["model_name"]
    return llm_qwen.qwen_config(config)["model_name"]


def llm_invoke(
    prompt: str,
    config: dict[str, Any] | None = None,
    provider: str | None = None,
    system: str | None = None,
    temperature: float | None = None,
) -> str:
    """按 provider 分发到混元或千问，统一异常类型。"""
    selected = resolve_provider(config, provider)
    try:
        if selected == "hunyuan":
            return llm_hunyuan.llm_invoke(
                prompt, config=config, system=system, temperature=temperature
            )
        return llm_qwen.llm_invoke(
            prompt, config=config, system=system, temperature=temperature
        )
    except (llm_hunyuan.LLMError, llm_qwen.QwenError) as exc:
        raise LLMError(str(exc)) from exc


def build_judge_prompt(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    expected: str | None = None,
) -> str:
    context = "\n".join(
        f"[{source.get('id', '?')}] {source.get('title', '')}: {source.get('abstract', '')}"
        for source in sources
    ) or "（无检索文档）"
    criteria = (
        "请从 relevance（答案与问题的相关度）、faithfulness（答案是否忠于给定文档）、"
        "citation（引用是否合理）三个维度各打 0-10 分，并给出 passed（是否通过）和 reason。"
    )
    if expected:
        criteria += f"\n参考答案要点：{expected}。请对照要点判断是否覆盖。"
    return (
        f"{criteria}\n\n问题：{query}\n\n检索文档：\n{context}\n\n"
        f"待评测答案：\n{answer}\n\n"
        '只输出 JSON，格式：{"relevance": 0, "faithfulness": 0, "citation": 0, '
        '"passed": true, "reason": "..."}'
    )


def llm_judge(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    expected: str | None = None,
    config: dict[str, Any] | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """任选混元或千问作为裁判，输出严格 JSON 评测结果。"""
    raw = llm_invoke(
        build_judge_prompt(query, answer, sources, expected),
        config=config,
        provider=provider,
        system=(config or {}).get("llm", {}).get("system_prompt"),
    )
    return llm_hunyuan.parse_judge_output(raw)


def describe(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """返回当前生效的模型与各提供商状态（密钥掩码）。"""
    selected = resolve_provider(config)

    def info(provider: str) -> dict[str, Any]:
        if provider == "hunyuan":
            cfg = llm_hunyuan.llm_config(config)
            key = llm_hunyuan.masked_api_key(config)
        else:
            cfg = llm_qwen.qwen_config(config)
            key = llm_qwen.masked_api_key(config)
        return {
            "model": cfg["model_name"],
            "configured": key is not None,
            "key": key,
        }

    return {
        "provider": selected,
        "model": model_name(config, selected),
        "providers": {provider: info(provider) for provider in PROVIDERS},
    }
````

### 10.16 `edoc_rag/system.py`

````python
"""完整 RAG 系统装配：数据 → 嵌入 → 索引 → 检索 → 重排 → 生成 → 更新。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import llm
from .config import PROJECT_ROOT, load_config, resolve_path
from .data_source import clean_data, fetch_enterprise_data, load_documents
from .embedding import HashEmbedder, TransformerEmbedder, create_embedder
from .generation import Generator, create_generator
from .indexing import FaissIndex
from .retrieval import Retriever, SearchResult


def format_threshold_summary(trace: dict[str, Any]) -> str:
    """把阈值过滤过程转成可读说明，供 CLI / API / 前端展示。"""
    before = trace.get("retrieved_before_filter", 0)
    after = trace.get("retrieved_after_filter", 0)
    blocked = trace.get("blocked_by_threshold", before - after)
    cutoff = trace.get("score_threshold")
    relative = trace.get("relative_threshold")

    if cutoff is None and relative is None:
        return (
            f"阈值说明：未启用阈值过滤（当前为哈希降级嵌入）；"
            f"召回 {before} 篇，最终保留 {after} 篇。"
        )

    lines = [
        f"阈值说明：原始召回 {before} 篇；"
        f"绝对阈值 {cutoff}，相对阈值 {relative}；"
        f"最高分 {trace.get('best_score')}，最终 cutoff {trace.get('effective_threshold')}。"
    ]
    candidates = trace.get("candidates") or []
    if candidates:
        score_text = "、".join(
            f"{item['id']}={item['score']:.4f}" for item in candidates
        )
        lines.append(f"各候选相似度：{score_text}。")
    kept_ids = ", ".join(item["id"] for item in candidates
                         if item["score"] >= (trace.get("effective_threshold") or 0.0)) or "无"
    lines.append(
        f"阈值拦截 {blocked} 篇，最终保留 {after} 篇（{kept_ids}）。"
    )
    return "\n".join(lines)


class EnterpriseRAGSystem:
    """按 chapter11.py 全流程实现的企业文档问答系统。"""

    def __init__(
        self,
        config_path: str | Path | None = None,
        embedder: TransformerEmbedder | HashEmbedder | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.embedder = embedder or create_embedder(self.config)
        self.generator: Generator = generator or create_generator(self.config)
        self.docstore: pd.DataFrame = pd.DataFrame()
        self.index: FaissIndex | None = None
        self.retriever: Retriever | None = None
        self._stop_event = threading.Event()
        self._updater: threading.Thread | None = None

    @property
    def ready(self) -> bool:
        return self.index is not None and self.retriever is not None and not self.docstore.empty

    def bootstrap(self, raw_data: list[dict[str, Any]] | None = None) -> "EnterpriseRAGSystem":
        """加载/清洗文档、生成嵌入并构建 FAISS 索引。"""
        self.docstore = clean_data(raw_data) if raw_data is not None else load_documents(self.config)
        if self.docstore.empty:
            raise ValueError("没有可用于建立索引的文档，请检查数据源配置。")

        texts = (self.docstore["title"] + " " + self.docstore["abstract"]).tolist()
        embeddings = self.embedder.generate_embeddings(texts)
        self.docstore["embedding"] = list(embeddings)

        self.index = FaissIndex(int(embeddings.shape[1]), self.config["index"])
        self.index.build(embeddings, self.docstore["id"].tolist())
        self.retriever = Retriever(self.index, self.docstore, self.embedder)
        print(f"知识库构建完成：{self.index.ntotal} 篇文档，索引类型 {self.index.index_type}。")
        return self

    def _paths(self) -> tuple[Path, Path]:
        storage = self.config.get("storage", {})
        directory = resolve_path(storage.get("dir", "var"))
        return (
            directory / storage.get("index_file", "faiss.index"),
            directory / storage.get("docstore_file", "docstore.json"),
        )

    def save(self) -> None:
        if not self.ready:
            raise RuntimeError("系统尚未构建完成，无法保存。")
        index_path, docstore_path = self._paths()
        self.index.save(index_path)
        records = []
        for _, row in self.docstore.iterrows():
            record = {
                "id": str(row["id"]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"]),
                "keywords": list(row.get("keywords", []) or []),
                "embedding": np.asarray(row["embedding"]).tolist(),
            }
            records.append(record)
        docstore_path.parent.mkdir(parents=True, exist_ok=True)
        with docstore_path.open("w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)

    def load(self) -> "EnterpriseRAGSystem":
        """加载已持久化的索引与文档库，跳过重复构建。"""
        index_path, docstore_path = self._paths()
        if not index_path.exists() or not docstore_path.exists():
            raise FileNotFoundError("未找到已保存的索引，请先执行 bootstrap()。")
        self.index = FaissIndex.load(index_path)
        with docstore_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        for record in records:
            record["embedding"] = np.asarray(record["embedding"], dtype="float32")
        self.docstore = pd.DataFrame(records)
        self.retriever = Retriever(self.index, self.docstore, self.embedder)
        print(f"已加载知识库：{self.index.ntotal} 篇文档。")
        return self

    def ensure_ready(self) -> None:
        if not self.ready:
            index_path, docstore_path = self._paths()
            if index_path.exists() and docstore_path.exists():
                self.load()
            else:
                self.bootstrap()

    def _search_internal(
        self,
        query: str,
        top_k: int | None = None,
        nprobe: int | None = None,
        threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> tuple[list[SearchResult], dict[str, Any]]:
        """检索打分并按绝对/相对阈值过滤，返回结果与过程信息。"""
        self.ensure_ready()
        index_cfg = self.config["index"]
        retrieval_cfg = self.config.get("retrieval", {})
        k = top_k or index_cfg.get("top_k", 5)
        probe = nprobe if nprobe is not None else index_cfg.get("nprobe", 10)
        cutoff = threshold if threshold is not None else retrieval_cfg.get("score_threshold")
        relative = (
            relative_threshold if relative_threshold is not None
            else retrieval_cfg.get("relative_threshold")
        )
        # 哈希降级向量的分数不代表语义相似度；未显式指定阈值时不过滤，避免误杀。
        if isinstance(self.embedder, HashEmbedder) and threshold is None and relative_threshold is None:
            cutoff, relative = None, None

        results = self.retriever.dynamic_search_documents(query, top_k=k, nprobe=probe)
        before_filter = len(results)

        # cosine 分数才可与阈值比较；即使关闭重排序也补算分数但不打乱顺序。
        query_embedding = self.embedder.generate_embedding(query)
        results = self.retriever.rerank_results(
            query_embedding, results, sort=retrieval_cfg.get("use_rerank", True)
        )

        candidates = [
            {
                "id": item.id,
                "title": item.title,
                "score": round(float(item.similarity_score), 6),
            }
            for item in results if item.similarity_score is not None
        ]
        scores = [item["score"] for item in candidates]
        best_score = max(scores) if scores else 0.0
        effective_cutoff = 0.0
        if cutoff is not None:
            effective_cutoff = max(effective_cutoff, float(cutoff))
        if relative is not None:
            effective_cutoff = max(effective_cutoff, best_score * float(relative))
        if cutoff is not None or relative is not None:
            results = [item for item in results
                       if item.similarity_score is not None
                       and item.similarity_score >= effective_cutoff]

        trace = {
            "top_k": k,
            "nprobe": probe,
            "score_threshold": cutoff,
            "relative_threshold": relative,
            "best_score": round(best_score, 6),
            "effective_threshold": round(effective_cutoff, 6),
            "retrieved_before_filter": before_filter,
            "blocked_by_threshold": before_filter - len(results),
            "retrieved_after_filter": len(results),
            "candidates": candidates,
            "reranked": retrieval_cfg.get("use_rerank", True),
        }
        return results, trace

    def search(
        self,
        query: str,
        top_k: int | None = None,
        nprobe: int | None = None,
        threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> list[SearchResult]:
        """动态检索：可覆盖 top_k / nprobe / 绝对阈值 / 相对阈值。"""
        results, _ = self._search_internal(query, top_k, nprobe, threshold, relative_threshold)
        return results

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        nprobe: int | None = None,
        optimized: bool = False,
        provider: str | None = None,
        threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> dict[str, Any]:
        """检索增强问答，provider / 阈值可临时覆盖配置。"""
        results, search_trace = self._search_internal(
            query, top_k, nprobe, threshold, relative_threshold
        )
        if optimized:
            answer = self.generator.generate_professional_response(query, results,
                                                                   provider=provider)
        else:
            answer = self.generator.generate_response(query, results, provider=provider)
        return {
            "query": query,
            "answer": answer,
            "sources": [result.to_dict() for result in results],
            "retrieval_summary": format_threshold_summary(search_trace),
            "trace": {
                "embedding_model": self.embedder.model_name,
                "embedding_dim": int(self.embedder.dim),
                "index_type": self.index.index_type if self.index else None,
                "index_total": self.index.ntotal if self.index else 0,
                **search_trace,
                "generator": getattr(self.generator, "model_name", "extractive"),
                "provider": llm.resolve_provider(self.config, provider),
            },
        }

    def answer_document_query(self, query: str) -> dict[str, Any]:
        """基础问答（chapter11.py: answer_medical_query）。"""
        return self.answer(query)

    def answer_query_with_optimization(self, query: str) -> dict[str, Any]:
        """优化提示词后的问答（chapter11.py: answer_medical_query_with_optimization）。"""
        return self.answer(query, optimized=True)

    def ping_llm(self, provider: str | None = None) -> dict[str, Any]:
        """测试当前选择的在线模型连通性。"""
        selected = llm.resolve_provider(self.config, provider)
        model = llm.model_name(self.config, selected)
        try:
            reply = llm.llm_invoke(
                "请仅回复 OK。", config=self.config, provider=selected,
                system="你是连通性测试助手。"
            )
        except Exception as exc:
            return {"ok": False, "provider": selected, "model": model, "error": str(exc)}
        return {
            "ok": bool(reply.strip()), "provider": selected, "model": model,
            "reply": reply.strip()[:100],
        }

    def judge(
        self,
        query: str,
        answer: str | dict[str, Any],
        sources: list[dict[str, Any]] | None = None,
        expected: str | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """LLM-as-Judge：传入 answer() 的返回对象或答案字符串。"""
        if isinstance(answer, dict):
            sources = sources or answer.get("sources", [])
            answer = answer.get("answer", "")
        if sources is None:
            sources = [result.to_dict() for result in self.search(query)]
        try:
            return llm.llm_judge(query, answer, sources, expected=expected,
                                 config=self.config, provider=provider)
        except Exception as exc:
            return {"passed": False, "reason": f"评测调用失败: {exc}"}

    def refresh(self, api_url: str | None = None, raw_data: list[dict[str, Any]] | None = None) -> int:
        """单次增量更新知识库，返回本次新增文档数。"""
        self.ensure_ready()
        if raw_data is None:
            url = api_url or self.config["data"].get("api_url")
            raw_data = fetch_enterprise_data(url, self.config["data"].get("request_timeout", 15))
        if not raw_data:
            print("没有获取到新文档。")
            return 0

        incoming = clean_data(raw_data)
        existing_ids = set(self.docstore["id"].astype(str))
        incoming = incoming[~incoming["id"].isin(existing_ids)]
        if incoming.empty:
            print("新文档均已存在于知识库，无需更新。")
            return 0

        texts = (incoming["title"] + " " + incoming["abstract"]).tolist()
        embeddings = self.embedder.generate_embeddings(texts)
        self.index.add(embeddings, incoming["id"].tolist())
        incoming = incoming.copy()
        incoming["embedding"] = list(embeddings)
        self.docstore = pd.concat([self.docstore, incoming], ignore_index=True)
        self.save()
        print(f"知识库已更新，新增 {len(incoming)} 篇，当前共 {self.index.ntotal} 篇。")
        return len(incoming)

    def update_knowledge_base(self, api_url: str | None = None, interval: int | None = None) -> None:
        """阻塞式定时更新（chapter11.py: update_knowledge_base）。"""
        seconds = interval or self.config.get("update", {}).get("interval", 86400)
        while not self._stop_event.is_set():
            print("正在检查知识库更新...")
            self.refresh(api_url=api_url)
            self._stop_event.wait(seconds)

    def start_update_scheduler(self, api_url: str | None = None, interval: int | None = None) -> None:
        """在后台线程启动定时更新，避免阻塞问答服务。"""
        if self._updater and self._updater.is_alive():
            return
        self._stop_event.clear()
        self._updater = threading.Thread(
            target=self.update_knowledge_base,
            kwargs={"api_url": api_url, "interval": interval},
            daemon=True,
            name="knowledge-base-updater",
        )
        self._updater.start()

    def stop_update_scheduler(self) -> None:
        self._stop_event.set()
        if self._updater and self._updater.is_alive():
            self._updater.join(timeout=2)

    def status(self) -> dict[str, Any]:
        llm_info = llm.describe(self.config)
        active = llm_info["providers"][llm_info["provider"]]
        return {
            "ready": self.ready,
            "documents": len(self.docstore),
            "index_type": self.index.index_type if self.index else None,
            "index_total": self.index.ntotal if self.index else 0,
            "embedding_model": self.embedder.model_name,
            "embedding_dim": int(self.embedder.dim),
            "generator": getattr(self.generator, "model_name", "extractive"),
            "generation_backend": self.config.get("generation", {}).get("backend", "extractive"),
            "llm_provider": llm_info["provider"],
            "llm_model": llm_info["model"],
            "llm_configured": active["configured"],
            "llm_key": active["key"],
            "llm_providers": llm_info["providers"],
            "updater_running": bool(self._updater and self._updater.is_alive()),
            "project_root": str(PROJECT_ROOT),
        }
````

### 10.17 `edoc_rag/cli.py`

````python
"""命令行入口：python -m edoc_rag.cli <command>。"""

from __future__ import annotations

import argparse
import json

from .config import PROJECT_ROOT, resolve_path
from .data_source import load_local_documents
from .system import EnterpriseRAGSystem


def add_provider_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider", choices=["auto", "hunyuan", "qwen"], default=None,
        help="选择在线模型：auto 按配置，hunyuan 混元，qwen 千问",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="企业文档问答系统（RAG）")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="构建/重建知识库索引").add_argument(
        "--source", choices=["sample", "local", "api"], default=None
    )
    ask = sub.add_parser("ask", help="提问并获得带引用的回答")
    ask.add_argument("query")
    ask.add_argument("--top-k", type=int, default=None)
    ask.add_argument("--nprobe", type=int, default=None)
    ask.add_argument("--optimized", action="store_true")
    ask.add_argument("--threshold", type=float, default=None,
                     help="绝对相似度阈值，覆盖 config 中 retrieval.score_threshold")
    ask.add_argument("--relative-threshold", type=float, default=None,
                     help="相对最高分的比例阈值，覆盖 retrieval.relative_threshold")
    add_provider_arg(ask)

    search = sub.add_parser("search", help="仅检索相似文档")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=None)
    search.add_argument("--nprobe", type=int, default=None)
    search.add_argument("--threshold", type=float, default=None,
                        help="绝对相似度阈值，覆盖 config 中 retrieval.score_threshold")
    search.add_argument("--relative-threshold", type=float, default=None,
                        help="相对最高分的比例阈值，覆盖 retrieval.relative_threshold")

    refresh = sub.add_parser("refresh", help="增量更新知识库")
    refresh.add_argument("--file", help="本地 JSON 文档文件（可选）")
    refresh.add_argument("--api-url")

    sub.add_parser("status", help="查看系统状态")
    sub.add_parser("demo", help="运行端到端演示")
    ping = sub.add_parser("ping", help="测试在线模型连通性")
    add_provider_arg(ping)

    judge = sub.add_parser("judge", help="LLM-as-Judge 评测回答质量")
    judge.add_argument("query")
    judge.add_argument("--answer", help="待评测答案；不传则先自动问答再评测")
    judge.add_argument("--expected", help="参考答案要点")
    add_provider_arg(judge)

    serve = sub.add_parser("serve", help="启动 HTTP API 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    system = EnterpriseRAGSystem()

    if args.command == "build":
        if args.source:
            system.config["data"]["source"] = args.source
        system.bootstrap().save()
        print(json.dumps(system.status(), ensure_ascii=False, indent=2))

    elif args.command == "ask":
        result = system.answer(args.query, top_k=args.top_k, nprobe=args.nprobe,
                               optimized=args.optimized, provider=args.provider,
                               threshold=args.threshold,
                               relative_threshold=args.relative_threshold)
        print("\n" + result["answer"] + "\n")
        print(result.get("retrieval_summary", "") + "\n")
        for idx, source in enumerate(result["sources"], 1):
            print(f"[{idx}] {source['id']} {source['title']} (score={source.get('similarity_score')})")

    elif args.command == "search":
        results = system.search(args.query, top_k=args.top_k, nprobe=args.nprobe,
                                threshold=args.threshold,
                                relative_threshold=args.relative_threshold)
        for idx, source in enumerate(results, 1):
            print(f"[{idx}] {source.id} {source.title}")
            print(f"    {source.abstract[:160]}")

    elif args.command == "refresh":
        raw = load_local_documents(resolve_path(args.file)) if args.file else None
        system.refresh(api_url=args.api_url, raw_data=raw)

    elif args.command == "status":
        print(json.dumps(system.status(), ensure_ascii=False, indent=2))

    elif args.command == "demo":
        from scripts.demo import run_demo

        run_demo(system)

    elif args.command == "ping":
        print(json.dumps(system.ping_llm(args.provider), ensure_ascii=False, indent=2))

    elif args.command == "judge":
        if args.answer:
            result = system.judge(args.query, args.answer, expected=args.expected,
                                  provider=args.provider)
        else:
            answer_result = system.answer(args.query, provider=args.provider)
            print(f"待评测回答：\n{answer_result['answer']}\n")
            result = system.judge(args.query, answer_result, expected=args.expected,
                                  provider=args.provider)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.command == "serve":
        import uvicorn

        uvicorn.run("edoc_rag.api:create_app", factory=True, host=args.host, port=args.port,
                    reload=False)


if __name__ == "__main__":
    main()
````

### 10.18 `edoc_rag/api.py`

````python
"""FastAPI 服务：HTTP 问答、检索、重建与增量更新。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT
from .data_source import load_local_documents
from .system import EnterpriseRAGSystem

_SYSTEM: EnterpriseRAGSystem | None = None


def get_system() -> EnterpriseRAGSystem:
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = EnterpriseRAGSystem()
        _SYSTEM.ensure_ready()
    return _SYSTEM


class AskRequest(BaseModel):
    query: str
    top_k: int | None = None
    nprobe: int | None = None
    optimized: bool = False
    provider: str | None = Field(default=None, description="auto / hunyuan / qwen")
    threshold: float | None = Field(default=None, description="绝对相似度阈值，覆盖配置")
    relative_threshold: float | None = Field(default=None, description="相对最高分比例阈值")


class SearchRequest(BaseModel):
    query: str
    top_k: int | None = None
    nprobe: int | None = None
    threshold: float | None = Field(default=None, description="绝对相似度阈值，覆盖配置")
    relative_threshold: float | None = Field(default=None, description="相对最高分比例阈值")


class RebuildRequest(BaseModel):
    documents: list[dict] | None = None
    source: str | None = Field(default=None, description="sample / local / api")


class RefreshRequest(BaseModel):
    documents: list[dict] | None = None
    api_url: str | None = None


class JudgeRequest(BaseModel):
    query: str
    answer: str
    sources: list[dict] | None = None
    expected: str | None = None
    provider: str | None = Field(default=None, description="auto / hunyuan / qwen")


def create_app() -> FastAPI:
    app = FastAPI(title="企业文档问答系统", version="1.0.0")

    @app.get("/")
    def index():
        page = PROJECT_ROOT / "web" / "index.html"
        return FileResponse(page) if page.exists() else {"message": "API 已启动"}

    @app.get("/api/meta")
    def meta():
        return get_system().status()

    @app.post("/api/model/ping")
    def model_ping(provider: str | None = None):
        return get_system().ping_llm(provider)

    @app.post("/api/eval/judge")
    def judge(request: JudgeRequest):
        return get_system().judge(
            request.query, request.answer, request.sources, request.expected,
            request.provider,
        )

    @app.post("/api/ask")
    def ask(request: AskRequest):
        return get_system().answer(request.query, request.top_k, request.nprobe,
                                   request.optimized, request.provider, request.threshold,
                                   request.relative_threshold)

    @app.post("/api/search")
    def search(request: SearchRequest):
        results = get_system().search(request.query, request.top_k, request.nprobe,
                                      request.threshold, request.relative_threshold)
        return {"count": len(results), "results": [item.to_dict() for item in results]}

    @app.post("/api/rebuild")
    def rebuild(request: RebuildRequest):
        system = get_system()
        if request.source:
            system.config["data"]["source"] = request.source
        system.bootstrap(raw_data=request.documents).save()
        return system.status()

    @app.post("/api/refresh")
    def refresh(request: RefreshRequest):
        return {"added": get_system().refresh(api_url=request.api_url,
                                              raw_data=request.documents)}

    @app.post("/api/updater/start")
    def start_updater(interval: int = 86400):
        system = get_system()
        system.start_update_scheduler(interval=interval)
        return system.status()

    @app.post("/api/updater/stop")
    def stop_updater():
        system = get_system()
        system.stop_update_scheduler()
        return system.status()

    return app


app = create_app()
````

### 10.19 `scripts/demo.py`

````python
"""端到端演示：构建索引 → 检索 → 重排 → 回答 → 增量更新。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edoc_rag.data_source import load_local_documents  # noqa: E402
from edoc_rag.system import EnterpriseRAGSystem  # noqa: E402

QUERIES = [
    "差旅住宿费标准是多少？",
    "机密数据可以发到个人邮箱吗？",
    "合同金额超过多少需要总经理审批？",
    "员工旷工多久可以解除劳动合同？",
]


def run_demo(system: EnterpriseRAGSystem | None = None) -> None:
    system = system or EnterpriseRAGSystem()
    system.bootstrap()

    for query in QUERIES:
        result = system.answer(query)
        print(f"\n问题：{query}")
        print(f"回答：{result['answer']}")
        for idx, source in enumerate(result["sources"][:3], 1):
            print(f"  引用[{idx}] {source['id']} {source['title']} "
                  f"score={source.get('similarity_score')}")

    new_doc = {
        "id": "FIN-003",
        "title": "报销单据电子化归档规定",
        "abstract": "自本年度起所有报销单据须通过电子档案系统归档，纸质原件由部门留存一年备查。电子档案与纸质原件具有同等效力。",
        "keywords": ["报销", "电子档案"],
    }
    system.refresh(raw_data=[new_doc])
    system.save()
    print("\n系统状态:", system.status())


if __name__ == "__main__":
    run_demo()
````

### 10.20 `tests/test_smoke.py`

````python
"""冒烟测试：离线哈希嵌入，无需下载模型即可验证全链路。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edoc_rag.embedding import HashEmbedder  # noqa: E402
from edoc_rag.generation import ExtractiveGenerator  # noqa: E402
from edoc_rag.system import EnterpriseRAGSystem  # noqa: E402
from edoc_rag.data_source import load_local_documents  # noqa: E402


class SmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.system = EnterpriseRAGSystem(
            embedder=HashEmbedder(64), generator=ExtractiveGenerator()
        )
        self.system.config["storage"]["dir"] = self.temp_dir.name
        documents = load_local_documents(ROOT / "data" / "samples" / "enterprise_documents.json")
        self.system.bootstrap(raw_data=documents)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_index_and_search(self) -> None:
        self.assertEqual(self.system.index.ntotal, 16)
        results = self.system.search("差旅住宿费标准是多少？", top_k=3)
        self.assertLessEqual(len(results), 3)
        self.assertTrue(all(result.id for result in results))
        self.assertTrue(all(result.similarity_score is not None for result in results))

    def test_all_index_types(self) -> None:
        documents = load_local_documents(ROOT / "data" / "samples" / "enterprise_documents.json")
        for index_type in ["flat", "ivf", "ivfpq"]:
            with self.subTest(index_type=index_type):
                system = EnterpriseRAGSystem(embedder=HashEmbedder(64))
                system.config["index"]["type"] = index_type
                system.config["storage"]["dir"] = self.temp_dir.name
                system.bootstrap(raw_data=documents)
                results = system.search("合同审批流程", top_k=2)
                self.assertGreater(len(results), 0)

    def test_answer_has_citations(self) -> None:
        result = self.system.answer("合同金额超过多少需要总经理审批？")
        self.assertIn("合同", result["answer"])
        self.assertGreater(len(result["sources"]), 0)
        self.assertIn("embedding_dim", result["trace"])

    def test_incremental_update_and_persistence(self) -> None:
        added = self.system.refresh(raw_data=[{
            "id": "TEST-001",
            "title": "测试文档",
            "abstract": "这是一份用于验证增量更新的企业文档。",
        }])
        self.assertEqual(added, 1)
        self.assertEqual(self.system.index.ntotal, 17)
        restored = EnterpriseRAGSystem(embedder=HashEmbedder(64))
        restored.config["storage"]["dir"] = self.temp_dir.name
        restored.load()
        self.assertEqual(restored.index.ntotal, 17)


if __name__ == "__main__":
    unittest.main()
````

### 10.21 `web/index.html`

````html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>企业文档问答系统</title>
  <style>
    :root { color-scheme: light; font-family: "Microsoft YaHei", system-ui, sans-serif; }
    body { margin: 0; background: #f4f6fb; color: #1f2937; }
    .wrap { max-width: 860px; margin: 40px auto; padding: 0 20px; }
    h1 { font-size: 24px; }
    .card { background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 4px 18px rgba(0,0,0,.06); }
    textarea { width: 100%; box-sizing: border-box; min-height: 84px; padding: 12px; border: 1px solid #d1d5db; border-radius: 8px; font-size: 15px; }
    button { margin-top: 12px; padding: 10px 20px; border: 0; border-radius: 8px; background: #2563eb; color: #fff; cursor: pointer; }
    button:disabled { background: #93c5fd; cursor: wait; }
    .answer { white-space: pre-wrap; line-height: 1.7; margin-top: 20px; padding: 16px; background: #eff6ff; border-radius: 8px; }
    .source { padding: 10px 0; border-bottom: 1px solid #e5e7eb; font-size: 13px; color: #4b5563; }
    small { color: #6b7280; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>企业文档问答系统</h1>
    <small id="meta">加载中…</small>
    <div class="card" style="margin-top:16px">
      <textarea id="query" placeholder="例如：差旅住宿费标准是多少？"></textarea>
      <button id="ask">提问</button>
      <div id="answer" class="answer" hidden></div>
      <div id="summary" class="source" style="white-space:pre-wrap;margin-top:12px" hidden></div>
      <div id="sources" style="margin-top:16px"></div>
    </div>
  </div>
  <script>
    fetch('/api/meta').then(r => r.json()).then(d => {
      document.getElementById('meta').textContent =
        `索引: ${d.index_type} | 文档: ${d.documents} | 向量: ${d.embedding_model} (${d.embedding_dim}维)`;
    }).catch(() => {});

    document.getElementById('ask').onclick = async () => {
      const btn = document.getElementById('ask');
      const query = document.getElementById('query').value.trim();
      if (!query) return;
      btn.disabled = true; btn.textContent = '检索中…';
      try {
        const res = await fetch('/api/ask', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({query})
        });
        const data = await res.json();
        const answer = document.getElementById('answer');
        answer.hidden = false; answer.textContent = data.answer;
        const summary = document.getElementById('summary');
        summary.hidden = false; summary.textContent = data.retrieval_summary || '';
        document.getElementById('sources').innerHTML = data.sources.map((s, i) =>
          `<div class="source">[${i+1}] ${s.title}（${s.id}）｜相似度 ${s.similarity_score?.toFixed(3) ?? '-'}<br>${s.abstract.slice(0,120)}…</div>`
        ).join('');
      } catch (e) {
        alert('请求失败: ' + e);
      } finally {
        btn.disabled = false; btn.textContent = '提问';
      }
    };
  </script>
</body>
</html>
````

---

## 11. 结语

该项目把 `chapter11.py` 的教学示例拆成了可维护的生产骨架：配置集中、模块职责单一、失败可降级、在线模型可插拔（混元 / 千问 / GPT-2）、服务形态完整（Python API / CLI / HTTP / Web）。

如需继续生产化，建议优先补齐：权限与密级前置过滤、向量库替换为 Milvus/pgvector、审计与反馈闭环、评测集与指标门槛、模型调用成本与配额告警。
