![MedWeave · 医衡](assets/medweave.svg)

# MedWeave · 医衡

**医学知识检索与病历复核工作台** · LangGraph / FastAPI / sqlite-vec / FastEmbed

当模型生成的用药建议与过敏史冲突，系统应在哪里停下来？查询疾病症状时，能否指出答案来自哪条记录？MedWeave 用两条独立路径处理这两类任务，并提供可复现的离线评测。

[快速体验](#快速体验) · [复核流程](#复核流程) · [离线评测](#离线评测) · [API 与配置](docs/guide.md)

> 研究原型，非诊疗产品。仅使用合成数据。规则未命中不等于用药安全，候选排序不是诊断，审计结果不构成隐私合规认证。

## 快速体验

在本文件所在目录使用 Python 3.11 或 3.12 创建虚拟环境：

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m src.services.rag
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

打开 [工作台](http://127.0.0.1:8000) 或 [API 文档](http://127.0.0.1:8000/docs)。无需模型密钥即可尝试：

1. **检索答案**：输入「肺炎有哪些症状」，核对命中字段、源文件行号与索引版本。
2. **症状反查**：输入「发热、咳嗽、胸痛」，比较 BM25 排名、症状重合排名和融合结果。
3. **检查拒答**：输入「肺炎的停车费是多少」，观察无法识别查询意图时的处理。

公开版仅附带 [6 条手写演示记录](data/kg_demo.jsonl)。默认 `demo` 用哈希向量和词项覆盖率重排验证流程，**不是神经语义模型**。完整病历分析、RAG 生成与工具问答需配置 OpenAI 兼容模型，问题和证据会发送给指定提供方并可能计费。影像入口只用像素规则演示模态路由。

## 复核流程

**WeaveFlow** 是基于 LangGraph 的工作流。模型负责抽取与生成，代码负责决定哪些结果可以继续处理。

```mermaid
flowchart LR
    A[病历抽取] --> B[鉴别诊断]
    B --> C[用药建议与规则校验]
    C -->|无需阻断| D[编码与校验]
    C -->|重规划后仍冲突| H[暂停并请求人工复核]
    H -->|明确批准| D
    H -->|拒绝| X[终止]
    D --> E[审计记录]
    A -->|失败| X
    B -->|失败| X
```

- [流程与状态](src/graph/clinical_pipeline.py)：接诊和诊断失败时停止。诊断信息缺失时保留标注，不重复处理相同输入。
- [规则校验](src/agents/verification.py)：复核当前用药、过敏史、药物相互作用和 ICD-10 编码。用药、编码各允许一次重规划；人工复核分支仅针对未解决的阻断性用药冲突。
- [任务恢复](src/graph/checkpoint_sqlite.py)：可选 SQLite 检查点保留待审任务；默认内存模式，服务重启后不保留。

## WeaveSearch · RAG 与 Tool Calling

- **本地检索**：[词法基线](src/services/hybrid_retriever.py)无需模型。新增[向量混检](src/services/rag.py)使用 sqlite-vec 余弦检索、BM25 和症状 IDF 匹配，以 RRF 融合，再对短名单重排。
- **直接问答**：先检索，再让模型根据证据回答。返回引用的文件名、行号和版本。无证据不生成，缺少有效引用时拒答。编号校验不能证明每个事实都正确。
- **[工具问答](src/agents/evidence_agent.py)**：由模型选择知识检索、ICD-10 码表或药物相互作用查询。工具均只读，每请求最多 2 轮、4 次工具执行。病历工作流中的用药复核仍由代码强制执行。

- **[上下文预算](src/agents/context.py)**：按估算 Token 装配证据与历史，历史最多占 25%，截断与丢弃清单随响应的 `context` 字段返回。历史和证据放入数据块并去除伪造边界标记，降低提示注入风险，但不能保证完全防御。
- **[会话](src/services/session.py)**：请求带 `session_id` 时保留最近几轮问答，按调用方哈希隔离，设 TTL，“它”类指代只在确定时继承上一轮疾病。
- **[Redis 共享状态（可选）](src/services/kv.py)**：设置 `REDIS_URL` 后，限流窗口、答案缓存与会话在多副本间共享；不设置则保持单进程行为，Redis 故障时降级为进程内实现。答案缓存仅用于无历史的直接问答，键含索引、检索配置、提示词与模型版本。

- **[SSE 流式问答](src/services/streaming.py)**：`POST /api/v1/qa/rag/stream` 依次返回 `meta`（证据编号）、`delta`（临时文本）和 `done`（校验后的结果）。引用校验需要完整答案，所以 `delta` 只是临时展示；校验失败时 `done` 带 `retract: true`，客户端应丢弃已显示文本。模型线程经有界队列向事件循环交付，客户端变慢会反压模型线程；客户端断开会关闭上游流并归还并发许可；空闲时发送心跳注释，整条流有时长上限。超过并发或限流在流开始前返回 429/503。仅支持直接问答，不支持断点续传。
- **[异步任务队列](src/services/jobs.py)**：`POST /api/v1/qa/rag/jobs` 返回 202，`GET /api/v1/qa/rag/jobs/{id}` 轮询，`python -m src.worker` 消费。基于 Redis Streams 消费组：同一调用方的 `Idempotency-Key` 幂等（请求体不同返回 409）、至少一次投递、指数退避重试、超过次数进入死信流、`XAUTOCLAIM` 回收崩溃 worker 的任务、积压超限返回 503。没有 `REDIS_URL` 时拒绝服务，不会退化为会丢任务的内存队列。这不是 Kafka，不提供分区、回放或恰好一次。

要启用 **BGE 中文语义检索与 Cross-Encoder 重排**，安装 `requirements-rag.txt`，在本地 `.env` 设 `RAG_BACKEND=fastembed`，再次执行 `python -m src.services.rag` 并重启服务。首次运行会下载模型，详情见[配置与 API](docs/guide.md)。原诊断节点使用独立小型症状映射，不会自动调用问答服务。

## 离线评测

**WeaveBench** 使用脚本化模型输出，比较仅生成、规则校验与重规划、增加人工复核三种配置。无需真实模型或医院数据。

```bash
python -m pytest tests -q
python -m evals.clinical_eval
```

基于 [75 例故障注入报告](evals/results/clinical_eval.md)：

- 28 例规则内用药冲突：16 例经重规划消除，12 例暂停等待复核；18 例无冲突对照均未误拦。
- 12 例编码缺陷：10 例经重规划修复，2 例保留无效标记；11 例上游异常按预期终止。
- **6 例规则库外冲突全部漏检**。上述结果衡量流程行为，不衡量诊断准确率、真实医生决策或临床获益。

后端与上下文评测（桩模型，仅验证逻辑）：

```bash
python -m evals.backend_bench   # 设置 REDIS_URL 则连真实 Redis，否则用 fakeredis
python -m evals.context_eval    # 需要完整知识库
python -m evals.stream_bench    # 真实 uvicorn + 模拟上游模型
python -m evals.vector_bench    # sqlite-vec 精确 KNN 的规模与延迟
```

在本地真实 Redis 7 上，每分钟限 100、2 个副本各发 150 个请求：进程内限流放行 200，共享窗口放行 100；60 个请求（5 个不同问题）的模型调用由 60 次降至 5 次。上下文预算压到 400 时，口语查询的证据平均由 731.8 降至 384.9 估算 Token，19 条中目标疾病保留 5/6，压缩前为 6/6。数字不代表真实模型的延迟、成本或答案质量。

流式基准的上游为模拟模型（首 token 前 0.3 秒，其后每 0.04 秒一段，完整生成约 1.5 秒）：单客户端首段文字可见 p50 为 472 ms，阻塞调用为 1511 ms；32 并发时 p95 为 555 ms 与 1610 ms；16 个客户端抢 4 个许可时 12 个在流开始前收到 503；4 路客户端读 2 段后断开，上游 5 路流全部被关闭，只生成了 29 段，跑完应为 150 段。这些数字衡量网关行为，不是真实供应商的速度。

向量引擎基准（随机 512 维向量，k=40，本机单进程）：sqlite-vec 为精确扫描，8,800 条 p50 为 39 ms，5 万条 215 ms，10 万条 431 ms，延迟随条数线性增长，recall 与 numpy 暴力解一致为 1.0。当前知识库规模可用；到数万条以上需要换近似索引，本项目没有实现，也没有评测过 Milvus 或 Chroma。

完整知识库的检索评测、运行配置和使用限制见[开发指南](docs/guide.md)。

## 来源与许可

MedWeave 是 [planetrees](https://github.com/planetrees) 基于 MIT 许可的 `medical-multi-agent-system` Python 原型二次开发的个人项目，重点改造了规则复核、人工审批、状态恢复、可追溯检索及自动化评测。保留原始 MIT 许可及版权声明。检索字段兼容 RAGQnASystem 使用的 OpenKG 数据格式，不分发完整数据集、模型权重或患者资料。
