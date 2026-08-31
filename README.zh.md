# Inland Empire

**Language / 语言**: [English](README.md) · [中文](README.zh.md)

> "你的脑海深处有一扇窗。一扇脏了的窗。你正透过它向外望。"

**Inland Empire** 是一个开源的叙事日记引擎：你的经历会唤醒不同的内在之声，
而思维会在数天、数周之间生长与内化。

给它一篇帖子、一条评论或一段日记 —— 24 种技能之声以复调合唱回应你，
你所拥有的思维会因你写下的内容而激活，并随着时间与你的生活产生共鸣。
它是*表演，而非分析*：这些声音会反应、会评判、会低语；它们从不诊断你。

底层是由框架无关契约隔离的有状态认知运行时：LangGraph 是默认实现，
显式 plain-Python 对等引擎复用相同节点。运行时包含确定性的安全/治理层、
两种响应模式（表现式与调查式）、记忆召回，以及面向事实性
陈述的可选联网事实查证（web grounding）。持久化副作用通过
`EffectIntent` 协议与认知决策分离。`AgentSession.observe()` 是稳定的认知
引擎 API；适配器通常调用 `AgentRuntime.observe()` 编排边界（上下文水合 +
存档门控的效应应用）。完整产品方向见
[docs/product_direction.md](docs/product_direction.md)。

## 当前形态

- **Agent**：`AgentSession.observe()` —— 效应驱动的认知流水线，不写持久化
- **效应系统**：`EffectIntent` 协议把认知结果与数据库副作用解耦；适配器在显式存档策略下应用效应
- **CLI**：`ie gui`、`ie demo`、`ie observe`、`ie observe --save`、`ie status`、`ie thoughts`、`ie init`
- **本地 HTTP 适配器**：`ie gui`（交互式参考体验）、`ie serve`（旧版浏览器扩展的 HTTP 端点 —— 扩展本身仅限本地、已不再维护）
- **认知流水线**：框架无关的 `CognitivePipeline`；当前默认适配器为
  LangGraph StateGraph，并按模式条件路由；设置
  `COGNITIVE_PIPELINE_ENGINE=plain` 可选择对等引擎：
  - *表现式*：安全 → 思维激活 → 现实之门 → 共鸣 → 技能路由 → 执行 → 思维柜 → 合成
  - *调查式*：计划 → 校验 → 执行（工具注册表）→ 评估证据 → 基于事实的求解 → 合成
- **工具注册表**：`ToolRegistry`，含供应商可配置的 `search_web`（默认 OpenRouter 服务端搜索）与 `retrieve_memory`；带预算、可追踪的执行框架
- **存储**：本地优先 —— SQLite + Chroma（`DATABASE_BACKEND=auto` / `=sqlite`；托管的 Postgres 后端已移除）
- **供应商路由**：自带模型 —— OpenAI 兼容或 Anthropic 协议，通过环境变量或供应商 JSON 文件配置
- **稳定联网搜索**：OpenRouter 服务端搜索，默认引擎 Exa（可用 `OPENROUTER_WEB_ENGINE` 覆盖）

思维激活保持如下边界：

```text
runtime truth eligibility -> vector ranking within candidates -> runtime truth hydrate
```

## 交互式界面

*感受*这个引擎最快的方式是本地交互界面 —— 一条命令启动本地服务器并打开浏览器：

```bash
ie gui
```

深色三栏界面：写一篇日记，看着技能之声掷骰与反应，在侧栏观察思维柜的演化
（进度条、跨天内化通知、技能计数器）。提交默认保存（侧栏可切换），让长周期
循环真实运转；"使用演示人格"按钮一键播种"活了一年"的演示人格。使用你配置的
LLM 供应商产生真实回应。

## 离线演示（无需模型服务）

两层体验，均完全离线（无网络访问、无 API key、无模型下载）：

1. **参考体验 —— `ie demo`。** 播种一个"活了一年"的演示人格（一个已发现的
   思维、一个约 80% 研究进度的思维、一个已内化的思维、一段记忆史，以及真实
   的技能使用统计），然后运行脚本化的三日之旅：第一天一篇日记与研究中的思维
   共鸣（进度 +1），第二天内化，第三天跨天事件被呈现并确认。

   ```bash
   ie demo
   ```

2. **有界 Agent 路径 + 确定性评测。**

   ```bash
   .venv/bin/python scripts/run_demo.py
   .venv/bin/python scripts/run_evals.py
   .venv/bin/pytest tests -q
   ```

   三个有界场景证明：表现式输入不会触发不必要的规划；调查式输入使用经过校验
   的 Hybrid ReWOO 计划与并行只读工具；工具超时产生有界的恢复决策而不是死循环。

## 快速开始

```bash
# 一次性安装（uv 会安装 Python 3.12 与全部依赖，含开发工具）
uv sync --group dev

# 初始化一个人格
uv run ie init --intellect 5 --psyche 4 --physique 2 --motorics 3

# 让内容通过认知流水线
uv run ie observe "I just got laid off from my job of 5 years"

# 从任何地方管道输入
echo "something strange is happening in the city" | uv run ie observe
uv run ie observe --json < article.txt

# 查看人格状态
uv run ie status
uv run ie thoughts
```

### 图片上下文

本地适配器把第一张帖子图片 URL 作为 `image_url` 发送，最多三个候选 URL 作为
`image_urls`。服务端目前在调用 `observe()` 之前描述第一张图片：

```text
[附图中显示：<vision summary / OCR>] <post text>
```

图片描述使用配置的 `vision_model`。如果图片 URL 不可达或供应商调用失败，
服务端静默回退为纯文本观察。

## 运行时模式

```text
DATABASE_BACKEND=auto    -> 本地 SQLite + Chroma（默认）
DATABASE_BACKEND=sqlite -> 强制本地 SQLite + Chroma
DATABASE_BACKEND=postgres -> 拒绝：托管的 Postgres 后端已移除
```

## 配置

运行时与供应商无关 —— 自带 API key、端点和模型名。支持两种线上协议：

| 协议 | 适用场景 | 默认端点 |
|----------|-------------|------------------|
| `openai` | OpenAI、OpenRouter、Together、Groq、vLLM、本地 Ollama（`http://localhost:11434/v1`） | `https://api.openai.com/v1/chat/completions` |
| `anthropic` | Anthropic Messages API 及兼容代理 | `https://api.anthropic.com/v1/messages` |

最小环境配置（OpenAI 兼容）：

```text
LLM_PROVIDER=byom
LLM_PROTOCOL=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-key
LLM_FAST_CHAT_MODEL=gpt-4.1-mini
LLM_HEAVY_CHAT_MODEL=gpt-4.1
LLM_EMBEDDING_MODEL=text-embedding-3-large
LLM_VISION_MODEL=gpt-4.1-mini
LLM_IMAGE_MODEL=gpt-image-1
```

Anthropic 协议：

```text
LLM_PROVIDER=byom
LLM_PROTOCOL=anthropic
LLM_BASE_URL=https://api.anthropic.com
LLM_API_KEY=your-key
LLM_FAST_CHAT_MODEL=claude-sonnet-4-5
LLM_HEAVY_CHAT_MODEL=claude-sonnet-4-5
```

Anthropic 没有 embeddings API，请把 `LLM_EMBEDDINGS_URL` 指向任意 OpenAI 兼容
的 embeddings 端点（例如本地 Ollama 服务），或保持本地 embedding 回退已配置。

配置也可以放在 JSON 文件里（见
[`llm_providers/byom.example.json`](llm_providers/byom.example.json)）：

```text
LLM_PROVIDER_CONFIG=llm_providers/byom.json
```

所有值也都可以用 `LLM_*` 环境变量单独覆盖（`LLM_CHAT_URL`、
`LLM_EMBEDDINGS_URL`、`LLM_FAST_CHAT_MODEL`、`LLM_HEAVY_CHAT_MODEL`、
`LLM_EMBEDDING_MODEL`、`LLM_VISION_MODEL`、`LLM_IMAGE_MODEL`、
`LLM_REASONING` / `LLM_FAST_REASONING_*` / `LLM_HEAVY_REASONING_*`）。
供应商 JSON 可以内联提供 API key（`api_key`），也可以**按引用**提供
（`api_key_env`：持有 key 的环境变量名）—— 优先使用引用形式，让密钥永不进入
受版本管理的文件。

完整的环境变量清单（名称、类型、默认值、归属模块）见
[docs/env_config.md](docs/env_config.md)（由 `src/inland_empire/config.py` 的
`ENV_CATALOG` 生成）—— 那是单一事实来源，本节只是快速路径。

思维图片默认使用本地 ComfyUI workflow；使用它时把 `LLM_IMAGE_MODEL_BASE_URL`
指向你的 ComfyUI 服务并设置 `LLM_IMAGE_WORKFLOW_PATH`。

## 运行时数据

受版本管理的源数据：`data/source_data/`

### 洁净室语音包（默认）

默认体验自带一个**原创语音包**
（`src/inland_empire/lore/data/original_voice_pack.json`，随 wheel 打包）：
24 个技能之声，含原创系统提示、lore 描述与示例台词。不含任何 Disco Elysium
文本或专有名词。完整版权审计与剩余分发门槛见
[docs/clean_room_audit.md](docs/clean_room_audit.md)。

### 可选第三方语料（用户自行导入）

`data/source_data/skill_dialogues.json` 含有来自 *Disco Elysium*（© ZA/UM）的
对话文本，`data/source_data/images/` 含有游戏衍生的思维图片。它们都是
**可选**的演示/种子素材：缺失时运行时优雅降级。要在没有它们的情况下分发或
运行：

```bash
.venv/bin/python scripts/export_original_corpus.py
```

这会把两者移到 `data/original/`（不受版本管理）。要重新导入，把它们移回来并
重新运行 `scripts/bootstrap_data.py`。如果你是权利方并希望移除这些数据，请
开 issue 或联系维护者，我们会立即下架。本项目与 ZA/UM 无隶属关系，也未获其
背书。

本地运行时数据（git 忽略）：`data/database/`

显式引导运行时数据（绝不自动执行 —— 会花钱）：

```bash
.venv/bin/python scripts/bootstrap_data.py --skip-reset
.venv/bin/python scripts/bootstrap_data.py --force-thought-rebuild
```

## 可观测性

`ie serve` 与 `ie observe` 会在 `data/logs/` 下配置按日期命名的本地日志：

```text
backend-YYYY-MM-DD.log
llm_calls-YYYY-MM-DD.log
tool_calls-YYYY-MM-DD.log
vector_search-YYYY-MM-DD.log
```

`llm_calls-YYYY-MM-DD.log` 记录经由运行时 LLM 客户端的每一次 LLM 调用，包括
来自安全、路由、技能执行、现实与合成的图调用。每个请求/响应对包含：

```text
request_id  # 一个观察回合，回合内所有 LLM 调用共享
call_id     # 一次供应商调用，其请求/响应/错误日志共享
provider, model, temperature, max_tokens
messages / tools / response_format
完整的供应商响应与用量
```

浏览器适配器使用的 vision 调用同样记录为 `vision_request`、`vision_response`
与 `vision_error`。本地图片日志只记录路径与媒体类型，不记录 base64 图片字节。

日志完整性是一条**经过测试的不变量**，而非约定俗成：
`tests/test_model_visible_logged.py` 钉死了"实际发给供应商的 HTTP 正文必须
等于 `chat_request` 追踪记录"（"model-visible ⟺ logged"）。

有用的日志环境变量：

```text
IE_LOG_DIR=data/logs
IE_LOG_MAX_BYTES=26214400
IE_LLM_TRACE_MAX_CHARS=0   # 0 = 完整 LLM 输入/输出；当前默认
IE_TRACE_MAX_CHARS=1200    # 非 LLM 追踪截断
IE_LOG_DATE=2026-06-14     # 可选覆盖，用于确定性测试
```

## 仓库地图

```text
src/inland_empire/
  agent.py            # AgentSession + ObservationResult（效应感知的认知引擎）
  cli.py              # ie CLI（adapters/ + AgentRuntime 之上的薄适配器）
  main.py             # 可选直接入口（python -m inland_empire.main）
  config.py           # 环境变量读取的唯一入口：类型化 getter + ENV_CATALOG
  errors.py           # 稳定的机器可路由错误码（InlandEmpireError）
  types.py            # 跨接缝值的品牌化 id（UserId / ThoughtId）
  adapters/           # HTTP 适配器共享逻辑（观察编排、载荷整形、vision）
  cognitive/          # 共享契约/路由/累积器 + LangGraph/plain 引擎
  core/               # 过渡期图构建器 + 节点、psyche 模型、骰子、安全
    nodes/
      planning.py     # ReWOO 规划器 + 计划校验器
      execution.py    # 确定性执行框架
      evidence.py     # 证据评估 + 基于事实的求解器
      cognition.py    # 技能合唱、安全技能策略
      narrative.py    # 声音合成
  logic/              # 思维柜、事实记忆、技能路由器（技能选择唯一 owner）、
                      #   响应模式、grounding（纯信任重排）、天气
  llm/
    transport.py      # 聊天传输 + _client 单例 + facade 函数
    structured.py     # schema 形态抽取 + 工具调用
    local_embedding.py# embedding 函数 + 指纹
    providers/        # chat.py（配置解析器）、anthropic.py（载荷/归一化）
  memory/             # Chroma 向量存储
  managers/           # AgentManager（带缓存的会话生命周期）
  observability/      # 日志配置、追踪文件、回合追踪（纯渲染器）
  persistence/
    runtime_store.py  # 显式的运行时真相边界（再导出 SQLite barrel）
    sqlite/           # 聚焦的本地 SQLite 仓库
  persona/            # 技能定义库
  prompts/            # 所有节点的提示模板
  runtime/
    effects.py        # EffectIntent + EffectApplier（原子 advance_thought_research）
    agent_runtime.py  # AgentRuntime 编排接缝（水合 → 观察 → 存档门控应用）
    readiness.py      # /health 就绪探测
  schemas/            # pydantic 单一来源：初始状态 + 响应分析
  tools/              # ToolRegistry；web_search.py（搜索传输 + asearch_web_queries）；
                      #   memory.py（RetrieveMemoryTool）
  lore/               # lore 存储 + 洁净室语音包数据
  demo/               # 离线演示人格 + 脚本化参考之旅
  gui/                # stdlib HTTP GUI 服务器 + 静态页面
llm_providers/        # 各供应商 JSON 配置（密钥按引用：api_key_env）
scripts/              # bootstrap、审计、评测、verify_all.sh、assets/（ComfyUI workflow）
tests/                # pytest 套件 —— 含护栏与不变量测试
data/
  source_data/        # 受版本管理的规范种子资产（游戏思维、技能对话）
  database/           # 忽略的本地运行时状态（SQLite + Chroma）
docs/                 # 产品方向、运行时架构、ADR、postmortem、
                      #   env 目录、系统流程图
.github/workflows/    # CI：pytest + ruff + mypy + vulture + wheel 构建
```

## 测试

```bash
scripts/verify_all.sh                             # 一次跑全部本地门（镜像 CI）
.venv/bin/python scripts/run_memory_maintenance.py # 处理持久化记忆任务
.venv/bin/pytest tests -q                         # 完整套件
.venv/bin/pytest tests/test_agent.py -q           # agent 接口测试
.venv/bin/ruff check src tests                    # lint（配置在 pyproject.toml）
.venv/bin/mypy                                    # 接缝模块的增量类型检查
.venv/bin/vulture src --min-confidence 80         # 死代码门（零白名单基线）
```

CI（`.github/workflows/ci.yml`）在每次 push/PR 运行同样的门；本地 pre-commit
钩子（`.pre-commit-config.yaml`）保持暂存改动 lint 干净。

## 文档

> 以下文档均为英文。

- [AGENTS.md](AGENTS.md) — 面向编码代理的项目规则
- [CONTEXT.md](CONTEXT.md) — 领域词汇与模块术语（人与代理的单一语言）
- [docs/product_direction.md](docs/product_direction.md) — 产品定位与方向决策
- [docs/runtime_architecture.md](docs/runtime_architecture.md) — 认知流水线细节
- [docs/memory_runtime_and_pipeline_decoupling_spec.md](docs/memory_runtime_and_pipeline_decoupling_spec.md) — 记忆运行时路线图与 LangGraph 隔离方案
- [docs/env_config.md](docs/env_config.md) — 环境变量目录（单一事实来源）
- [docs/adr/](docs/adr/) — 架构决策记录
- [docs/postmortem/](docs/postmortem/) — 事故故事
- [docs/system_flowchart.md](docs/system_flowchart.md) — 完整运行时流程图

> "一切都会好起来的。至少眼下是这样。"
