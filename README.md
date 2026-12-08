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

## 10. 三条常用 CLI 命令说明

三条命令均通过 `python -m edoc_rag.cli` 调用；`--provider` 只切换在线大模型，不影响 Embedding 模型（默认 `BAAI/bge-small-zh-v1.5`）。

````powershell
python -m edoc_rag.cli ping --provider qwen
python -m edoc_rag.cli ask "合同用印需要哪些审批？" --provider qwen
python -m edoc_rag.cli judge "问题" --answer "答案" --provider hunyuan
````

### 10.1 `ping --provider qwen`

测试千问连通性，不建索引、不检索。

流程：加载配置 → 解析 provider 为 `qwen`、模型 `qwen-max` → 调用“请仅回复 OK” → 输出 JSON。

成功示例：

````json
{"ok": true, "provider": "qwen", "model": "qwen-max", "reply": "OK"}
````

当前账号会返回欠费错误，`ok: false`，这是阿里云百炼账号问题，不是代码问题。

### 10.2 `ask "合同用印需要哪些审批？" --provider qwen`

完整 RAG 问答，本次生成临时改用千问。

流程：

1. 加载已有 `var/` 索引（17 篇），没有则构建
2. 检索 5 篇候选，按绝对阈值 `0.6` + 相对最高分 `0.85` 过滤
3. 打印阈值说明：召回数、各候选分数、拦截数、保留数
4. 用保留文档拼 Prompt，调用千问生成
5. 千问失败则自动回退抽取式生成

启动时打印 `在线生成模型就绪: hunyuan/hy4` 是默认后端提示，`--provider qwen` 在实际问答时覆盖它。当前千问欠费，所以会回退，但检索结果和阈值说明正常。

### 10.3 `judge "问题" --answer "答案" --provider hunyuan`

用混元做 LLM-as-Judge，评测给定答案质量。因为传了 `--answer`，不检索、不生成答案。

流程：把问题、答案、裁判规则组装成 Prompt → 调用混元 `hy4` → 解析 JSON，输出 `relevance / faithfulness / citation / passed / reason`。

若不传 `--answer`，会先自动 `ask` 生成答案再评测。

当前混元免费额度耗尽（HTTP 402），会返回 `passed: false` 和错误原因；开通后付费后无需改代码即可恢复。示例里的 `"问题"`、`"答案"` 是占位文本，建议换成真实内容。

