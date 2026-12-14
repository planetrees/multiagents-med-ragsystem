# MedWeave 开发指南

[返回首页](../README.md) · [工作流](../src/graph/clinical_pipeline.py) · [检索器](../src/services/hybrid_retriever.py) · [评测用例](../evals/clinical_cases.py)

## 从一条问题开始

启动服务后，在另一个终端使用当前虚拟环境运行：

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000/api/v1/") as client:
    answer = client.post("qa/knowledge", json={"question": "肺炎有哪些症状"})
    print(answer.raise_for_status().json()["hits"])
    ranking = client.post("qa/retrieve", json={"query": "发热、咳嗽、胸痛", "top_k": 3})
    print(ranking.raise_for_status().json()["candidates"])
```

字段问答先检查 `answerable`，失败时读取 `refusal_reason`。检索接口返回 `bm25_rank`、`overlap_rank` 和 `evidence`，其中 `line` 从 1 开始。RRF 分数仅用于排序，不是概率。索引版本变化时应重新核对行号。

## 向量索引与证据问答

**离线基线**：安装主依赖后运行 `python -m src.services.rag`。默认 `RAG_BACKEND=demo` 采用 384 维哈希投影与词项覆盖率，使用真实 sqlite-vec 存储和检索，但不提供预训练语义能力。SQLite 需要支持加载扩展。

**神经后端**：使用 `python -m pip install -r requirements-rag.txt`，将以下非敏感配置写入本机 `.env`，然后重新建库、重启服务。

```dotenv
RAG_BACKEND=fastembed
RAG_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
RAG_RERANK_MODEL=BAAI/bge-reranker-base
RAG_RERANK_ENABLED=true
RAG_INDEX_DIR=.medweave
```

FastEmbed 在本地 CPU 执行推理。首次建库下载双编码器，首次重排下载交叉编码器，请预留模型缓存空间并核对模型许可。索引按知识库摘要、文本模板版本、后端和 Embedding 模型隔离。重排器不改变文档向量。同一目录中的临时库完整写入后才替换目标文件。更新知识库时先对新文件建库，再重载知识库；缺少匹配版本时返回 503，不使用旧库回答。清理历史文件前请确认没有进程正在使用。

将 `RAG_RERANK_ENABLED` 设为 `false` 并重启服务，可直接返回过滤后的三路 RRF 顺序，不加载重排器，也无需重新建库。此时 `reranker` 和 `rerank_score` 均为 `null`。对于明确的疾病字段问题，向量摘要只用于检索，生成阶段从该条记录提取命中字段并标注来源。

以下为 `POST` 请求示例（前缀 `/api/v1`），仅后两项调用聊天模型：

- `/qa/retrieve`：`{"query":"发热、咳嗽、胸痛","mode":"hybrid","top_k":4}`。三路各取最多 40 个候选，按 `Σ 1/(60+rank)` 融合，默认对前 16 条重排。明确的单病种字段查询限定在该疾病；纯向量召回使用启发式相似度阈值，不是诊断置信度。
- `/qa/rag`：`{"question":"肺炎有哪些症状","mode":"direct"}`。最多使用 4 条证据，检查 `[E1]` 等编号是否来自当前请求，不校验语义蕴含关系。
- `/qa/rag`：`{"question":"ICD-10 J18.9 是什么？","mode":"agent"}`。提供方必须支持 OpenAI 风格的工具调用。`SearchEvidence`、`LookupICD10`、`CheckInteractions` 按需调用；工具名与参数白名单校验失败、工具预算耗尽、无证据或无效引用均拒答。最多两轮选工具、四次工具调用，最后可追加一次不绑定工具的生成。上限不包含 SDK 内部重试。

读取 `answerable`、`refusal_reason`、`citations`、`tools` 和 `trace.llm` 排查结果。接口使用已有 API Key、按调用方限流和生成并发控制；不接受用户提供的任意函数。请勿将真实患者数据、凭证、向量文件或模型缓存提交到 Git。

## 本地配置

服务从环境变量或工作目录的 `.env` 读取配置。修改后重启服务。默认仅建议在本机回环地址运行。

- `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`：仅调用真实模型时配置。不要将提供方密钥填入网页。不要提交本机配置。
- `API_KEYS`：逗号分隔的工作台访问密钥，默认关闭鉴权。启用时在前端「服务访问设置」或客户端 `X-API-Key` 中填写。它与上游模型密钥无关。
- `MEDICAL_KG_JSON`：自备且有使用权的 UTF-8 JSONL 文件。字段见 [kg_demo.jsonl](../data/kg_demo.jsonl)，每行一条记录。未随发布包分发完整 OpenKG 数据。
- `CHECKPOINT_DB`：例如 `review.sqlite3`。未设置时仅用内存。SQLite 模式在启动时清理过期任务，`CHECKPOINT_TTL_SECONDS` 默认 86400。数据库可能包含完整输入，请勿公开。

`/health/live` 检查进程；`/health/ready` 区分流程可用性、索引、模型配置、鉴权和 Redis 状态。离线运行时 `degraded` 并不代表检索不可用。`/metrics` 提供 Prometheus 文本指标。并发限制和审批锁按单进程设计；限流、答案缓存和会话在配置 `REDIS_URL` 后可跨进程共享。

## Redis、缓存与上下文预算

安装可选依赖 `python -m pip install -r requirements-redis.txt` 并在 `.env` 设置：

```dotenv
REDIS_URL=redis://127.0.0.1:6379/0
REDIS_PREFIX=medweave
REDIS_TIMEOUT=0.25
RAG_CACHE_TTL_SECONDS=3600
SESSION_TTL_SECONDS=1800
SESSION_MAX_TURNS=4
CONTEXT_TOKEN_BUDGET=1800
CONTEXT_ITEM_TOKENS=420
```

- **限流**：Redis ZSET 加 Lua 脚本，原子完成清理、计数与写入，时间取 Redis 服务端。超时后熔断并退回进程内限流，不会放开限制；`redis_fallback_total` 记录降级。
- **答案缓存**：仅 `/qa/rag` 的 `direct` 模式且无历史时启用，响应体含缓存状态（`hit`、`coalesced`、`miss`、`bypass`）。键由索引版本、检索配置、提示词版本、模型名与规范化问题决定；只缓存有引用且通过校验的答案。热点问题用 `SET NX PX` 保证一次只计算一次，其余请求等待结果，等待超时则自行计算。
- **会话**：请求体加 `session_id`（8 到 64 位字母、数字、下划线或连字符）。会话键含调用方哈希，只存问题、答案与疾病名，不存证据原文。读取后追加不是原子操作，同一会话并发请求可能丢轮；Redis 不可用时内存兜底按进程各自保存。
- **上下文预算**：Token 为估算值。预算不足时先保留最新历史与最相关证据，响应的 `context` 字段给出保留、截断、丢弃情况。预算越小越省，但可能丢掉目标证据。
- **本地验证**：`MEDWEAVE_TEST_REDIS_URL=redis://127.0.0.1:6390/0 python -m pytest tests/test_redis_live.py -q`，可用 `docker run -d --name medweave-redis-test -p 6390:6379 redis:7-alpine` 启动测试实例。未设置该变量时这些用例跳过，其余用例使用 fakeredis。

## SSE 流式输出与异步任务队列

**流式** `POST /api/v1/qa/rag/stream`（仅直接问答，请求体同 `/qa/rag` 的 `question`、`session_id`）：

```dotenv
STREAM_MAX_SECONDS=60
STREAM_HEARTBEAT_SECONDS=10
STREAM_QUEUE_CHUNKS=64
LLM_STREAM_USAGE=false
```

- **事件**：`meta`（请求编号与证据编号）、`delta`（答案文本片段）、`done`（与阻塞接口同样经 JSON 结构与引用编号校验的结果）或 `error`。`delta` 在引用校验前发出，因此是临时的：校验失败时 `done` 为拒答并带 `retract: true`，客户端应清除已显示内容。空闲时发送 `: ping` 注释。
- **网关行为**：限流与并发许可不足时在流开始前返回 429/503。缓存命中和无证据拒答只发 `meta` 与 `done`，不占并发许可。一条流整段时间持有一个许可，客户端断开时关闭上游流并归还许可；`STREAM_MAX_SECONDS` 到时发 `error` 并结束。模型线程到事件循环之间是有界队列，客户端消费慢会让模型线程等待而不是堆积内存。
- **限制**：不支持 `Last-Event-ID` 续传；流式路径命中缓存，但未命中时不做 single-flight，同一问题的并发流各自调用模型；上游卡在读取中时线程要等上游返回或超时才退出。`LLM_STREAM_USAGE` 让上游返回流式 Token 用量，部分兼容网关不接受该参数，默认关闭，此时流式调用的 Token 统计为 0。
- **指标**：`rag_stream_total{outcome}`、`rag_stream_first_token_seconds`、`rag_stream_seconds`、`rag_streams_active`。

**异步任务** 需要 `REDIS_URL`：

```bash
python -m src.worker --concurrency 2
curl -X POST localhost:8000/api/v1/qa/rag/jobs -H "Idempotency-Key: client-key-0001" \
     -H "Content-Type: application/json" -d '{"question":"肺炎有哪些症状"}'   # 202 + job_id
curl localhost:8000/api/v1/qa/rag/jobs/<job_id>                               # queued | running | retrying | done | dead
```

```dotenv
JOBS_MAX_ATTEMPTS=3
JOBS_BACKOFF_SECONDS=2
JOBS_VISIBILITY_SECONDS=60
JOBS_RESULT_TTL_SECONDS=3600
JOBS_MAX_QUEUE=200
```

- **幂等**：键由调用方与 `Idempotency-Key` 共同决定，原子写入。相同键、相同请求体返回同一任务（200）；相同键、不同请求体返回 409；不带键每次都是新任务。
- **投递语义**：至少一次。worker 在模型调用后、确认前崩溃会导致任务重跑；本任务只读，重跑只多花 Token。`attempts` 记录投递次数，反复拖垮 worker 的任务在第 `JOBS_MAX_ATTEMPTS` 次之后不再执行，直接进入死信流 `{prefix}:jobs:dlq`。需要副作用的处理函数必须自带幂等键。
- **重试**：处理函数抛出 `RetryableJobError`（上游 429/5xx/超时、并发闸门忙、索引暂不可用）时，任务进入延迟集合，延迟为 `JOBS_BACKOFF_SECONDS × 2^(n-1)` 并带 20% 抖动，上游给出 Retry-After 时以其为准。认证失败等致命错误不重试，直接进入死信；任务记录只保存错误类型，不保存异常文本。
- **回收**：超过 `JOBS_VISIBILITY_SECONDS` 仍未确认的消息会被其他 worker 用 `XAUTOCLAIM` 接管。该值必须大于处理函数的 P99 耗时，否则存活但较慢的 worker 会和接管者重复处理。
- **积压与隔离**：积压（stream 长度加延迟集合）达到上限时提交返回 503 与 `Retry-After`。任务按调用方隔离，他人的任务编号按不存在处理。
- **边界**：这是 Redis Streams，不是 Kafka：没有分区并行、没有历史回放、没有恰好一次。Redis 不可用时接口返回 503，不会退化为会丢任务的进程内队列。

## 复核协议

以下路径均带 `/api/v1` 前缀，建议使用 `/docs` 操作合成病例。

1. `POST /clinical/analyze` 接收 `patient_description`。工作流读取模型输出、执行规则校验并记录节点轨迹。输入内容会发往模型服务。
2. 返回 HTTP 202 时，保存 `review_id`，用相同调用方的 `GET /clinical/review/{review_id}` 查看冲突。此时不应把缺少编码解释为任务失败。
3. `POST /clinical/review/{review_id}` 接收 `decision`、`reviewer` 与可选 `note`。`reject` 终止任务，`approve` 恢复编码；未完成复核时不自动批准。已完成或不存在的任务返回 404。
4. 根据 `status`、`errors` 和各节点校验字段判断处理结果。HTTP 200 不代表所有建议正确。使用 `X-Request-ID` 关联日志与响应。

## 评测范围

`python -m evals.clinical_eval` 自动替换模型，运行 75 例脚本化测试。包含正常对照、规则内外冲突、编码缺陷与上游异常；不验证临床有效性。

`python -m evals.rag_eval` 需要自备完整兼容知识库。历史离线实验采用 8,800 种疾病、5,995 个症状词的索引。600 条同库合成三症状查询中，旧路由、BM25、RRF 的 Hit@8 分别为 23.7%、98.3%、99.2%；19 条手写口语样例的完整方案仅为 31.6%。留出问法曾用于定位通用缺陷，不视为独立外部验证。演示库不能复现这些数字。

神经后端建库后，保持 `RAG_RERANK_ENABLED=true`，运行 `python -m evals.evidence_eval`。在 8,800 条记录（版本 `268f8e824df0`）上，从 20 条[手写口语问题](../evals/rag_templates.py)中选取目标疾病在库的 19 条。本地测得：

- 双路词法 RRF：Hit@8 为 7/19，MRR@8 为 0.2474。
- 加入 `bge-small-zh-v1.5` 的三路混检：Hit@8 为 10/19，MRR@8 为 0.2790。
- 在相同短名单上使用 `bge-reranker-base` 重排：Hit@8 为 9/19，MRR@8 为 0.2368。相比重排前，Hit@5 从 7/19 增至 8/19，但 Hit@1 从 4/19 降至 2/19。

双路与三路方案的候选深度和过滤策略不同，差异不能全部归因于向量模型。仅重排前后使用同一批候选，通过 `rrf_rank` 还原原始顺序。以上只评估检索排名，样本少且未经临床标注；旧版 31.6% 含拒答路由，不是这里的基线。`python -m pytest tests/test_evidence_qa.py -q` 通过模拟 HTTP 模型响应验证 LangChain 工具协议，不衡量在线模型的工具选择或生成正确率。

`python -m evals.load_test` 使用本机回环和模拟模型上游。排队可以减少上游限流，但会增加尾延迟。脚本输出不是线上容量承诺。

## 使用边界

项目未接入医院业务系统。影像模块只按像素特征路由。审计中部分检查为占位值，正则扫描不构成可靠脱敏。请勿输入或上传真实患者材料、原始影像、院内文件或带身份信息的日志。
