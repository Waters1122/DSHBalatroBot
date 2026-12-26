# BalatroBot MCP Server

`balatrobot-mcp` 是一个本地 **stdio MCP Server**：把 [BalatroBot](https://github.com/coder/balatrobot) 的 JSON-RPC 2.0 HTTP API 封装成 10 个 MCP 工具，供 DSH 或其他 MCP 客户端调用。没有启动 Balatro 时，也可以打开 `MOCK_MODE`，用内置的离线状态机验证完整工具链路。

- MCP Server 本身使用 **stdio**，不监听网络端口。
- 真实模式默认连接 BalatroBot Mod 的 **`http://127.0.0.1:12346/`**；这个 HTTP 端点由 BalatroBot 提供，不由本项目的 MCP Server 提供。
- 所有 MCP 列表索引都是 **0-based**；BalatroBot RPC 同样使用 0-based。
- 7 个动作工具支持 `thought`（1–2 句中文决策理由）：日志写入项目根目录的 `live_thoughts.jsonl`，并可由 `thought_overlay.py` 实时显示与中文语音播报。默认 `BALATRO_TTS_ENGINE=auto` 按「本地流式 **FeiyuVoice-CosyVoice3**（cute，1.1x）→ Feiyu HTTP → Fish Audio 免费 `s3-pro-free` → SAPI5」依次选择；已在 `feiyu_cosyvoice\` 准备好 `.venv` 与模型时，悬浮窗启动会在后台自动拉起并复用常驻 GPU 流式服务（默认 `http://127.0.0.1:18923`，空闲 30 分钟自动退出），并优先使用本地 `cute` 音色。旧「蓝色大肥鱼」ONNX 已移出 `auto`，仅在显式 `BALATRO_TTS_ENGINE=onnx` 时保留兼容。默认**同步A**（`BALATRO_TTS_INTERRUPT=0`）：当前整句播完后只挑此刻最新的一条待播句；单槽流式后端在当前句播完前绝不预合成下一句，避免服务端 preempt 截断当前句；设 `BALATRO_TTS_INTERRUPT=1` 为同步B，新思路立即打断旧句。默认音量 **20**（`BALATRO_TTS_VOLUME`）。收起态由语音 token 驱动字幕并同步逐字输出（`BALATRO_TYPEWRITER_MS`，默认 `65`，兜底 600ms）；待机时支持 3 / 8 / 25 秒三段式思考演出（`BALATRO_IDLE_ANIMATION`、`BALATRO_IDLE_QUIP_SECONDS`）。

## 1. 项目简介与架构

```text
MCP 客户端（DSH 等）
        │ MCP over stdio
        ▼
balatro_mcp.py ── RPCBackend.call(method, params) ──┬─ MOCK_MODE 开启 → mock_rpc.py
                                                     └─ 否则         → balatro_rpc.py
                                                                                 │
                                                                                 │ HTTP POST JSON-RPC 2.0
                                                                                 ▼
                                                              BalatroBot Mod API（默认 127.0.0.1:12346）
```

| 文件 | 职责 |
| --- | --- |
| `balatro_mcp.py` | `FastMCP` 服务与 10 个工具；`main()` 仅以 stdio 启动，首次成功读取并解析 `gamestate` 后才尝试自动拉起实时思考悬浮窗，单纯启动 MCP/DSH 不会弹窗。多数写工具先读取最新 `gamestate`，再在本地校验阶段、索引、排列或卡包选项；7 个动作工具在本地校验通过后、发送写 RPC 前记录 `thought`。`play_cards` 支持可选 `move_first`：把选中的单张核心计分牌移到最左侧后再出牌，一步完成重排与出牌；`start_run` 先校验 `deck`/`stake`/`seed`/`force`，再读取最新状态，并支持 `force=True` 主动弃局重开；`cash_out` 若返回空商店或旧分数，会短轮询确认 `SHOP` 稳定后再返回；`shop_action(sell)` 在 Verdant Leaf 卖小丑后若 `sell` 响应手牌仍全员 `debuff: true`，会短轮询 `gamestate` 直到解除（默认 0.8s / 0.05s，可注入；超时返回最新状态）。所有业务错误、RPC 错误和笔记错误都会转成统一的结果信封。 |
| `balatro_rpc.py` | 基于 `httpx` 的异步 JSON-RPC 2.0 客户端 `BalatroRPC`；负责超时、读操作重试、连接前写重试、错误分类，以及 `health()` / `gamestate()`。`create_rpc()` 根据 `MOCK_MODE` 选择真实客户端或 `MockRPC`。 |
| `mock_rpc.py` | 离线 `MockRPC`：用与真实后端相同的 `call(method, params)` 接口模拟选盲注、出牌、弃牌、结算、商店、优惠券、重掷、开包、消耗牌和 Boss 限制等流程；同步负片小丑满槽购买/开包豁免、`joker_limit += 1` 及卖出负片小丑 `joker_limit -= 1`。用于联调和自动化测试，不是完整的 Balatro 规则引擎。 |
| `models.py` | 宽松兼容 BalatroBot 返回的原始 `gamestate`（`RawGameState` 等），并投影成供决策使用的精简 `StateView`；**每张 `jokers` / `consumables` / `shop` / `pack` 卡牌透出 `zh_name`（由 key 查官方 `balatro_zh_names.KEY_TO_ZH_NAME`，未知时省略），`blinds` 透出官方 `zh_name` 与 `tag_zh_name`（翻面牌仍完全脱敏）**；入口对 `state.hidden` 的翻面手牌与小丑彻底脱敏（公平模式），接入 `hand_eval.py` 输出基于明牌的 `best_plays`（含极简 `calc`）、`eval_unmodeled`、`draw_hints`、`deck_summary` 与 `power_hint`（仅 `SHOP`/`BLIND_SELECT` 且无暗面小丑时的战力基线），提供 `shop_offers()` 统一商店候选列表与索引，并结合 `joker_data.py` 输出小丑稀有度与经过升级的 `alerts` 战术提醒；暴露 `highlighted`、`hand_stats`（商店/开包阶段额外收录 `played > 0` 的常用牌型）、`used_vouchers`、`active_tags`、`deck_summary.ranks` 等字段，`GAME_OVER` 未达标时兜底 `won=false`，`alerts` 适配等离子牌组、强制选中牌、满槽跳盲预警及 Verdant Leaf 分阶段强提醒。 |
| `hand_eval.py` | 本地扑克牌型识别与保守估分模块：识别全部标准牌型及 Wild / Stone / Debuff 兼容规则，并建模 `Four Fingers` / `Shortcut` / `Smeared` / `Ancient` / `Idol` / `Card Sharp` / `Pareidolia` / `Raised Fist`、`Ice Cream` / `Popcorn` / `Ramen` 等衰减型小丑；**新增/补全确定性计分小丑：Vampire（before 阶段先剥离所有计分牌增强——含 Glass/Bonus/Mult/Lucky/Wild/Stone/Gold/Steel——石头恢复原牌点数，且每剥离 1 张本次计分 X+0.1，正确联动 Blueprint/Brainstorm、多张 Vampire 与重触发）、Ceremonial Dagger（解析当前 +Mult 含 +0）、Triboulet（K/Q 每触发 ×2）、Flower Pot、Seeing Double、Supernova（需 `hand_played_counts` 总打出次数）、Hologram / Constellation / Lucky Cat / Glass Joker / Canio / Yorick / Campfire / Hit the Road / Obelisk / Throwback / Madness / Steel Joker / Joker Stencil（解析 effect 当前 X 倍率）、Stone Joker、Bull / Bootstraps / Swashbuckler / Erosion / Fortune Teller / Square / Runner / Castle / Wee / Red Card / Flash / Green Joker / Ride the Bus / Spare Trousers 等当前值小丑，并补全红蜡封对留手 Baron/Shoot the Moon 的重触发**；**修复 Driver's License（驾驶执照）：除 `16/16` 比例格式外，正确解析官方简体中文实际 effect 的 `（当前17）` / `（当前 17）` / `(Currently 17)` 纯计数格式，阈值 ≥16 时激活 X3，未达标不乘，无法解析当前数量时才标未建模**；`best_plays()` 输出最多 4 个候选（含筹码×倍率简写 `calc`，跳过所有 `face_down` 暗牌与暗面小丑，全暗牌时返回空列表），支持等离子牌组、小丑版本、中英文成长小丑 `effect`、重触发/留手/复制及常见 Boss 约束（The Flint / The Eye / The Mouth / Cerulean Bell 强制选中牌），并为首张牌重排提分给出 `move_first=i` 直出提示 `note`；同牌型最优含玻璃牌且存在无玻璃安全版（可过关或估分 ≥ 最优 50%）时额外保留安全版（总候选仍 ≤4）；支持 `Blueprint`/`Brainstorm` 动态换位提分提示 `先 reorder_jokers(order=[...]) 估分可达 ~...`；`unmodeled_scoring_jokers()` 仅保留刻意不建模的随机/复杂项 `Misprint`、`Bloodstone`（1/2 概率）与 `Loyalty Card`（倒计时状态耦合）；`compute_draw_hints()` 基于公开牌堆分布给出至多 3 条精确超几何听牌/弃牌建议（追同花/顺子/葫芦/三条/四条 + **后期留手倍率引擎：保留 Steel/红蜡封/Baron K/Shoot the Moon Q 核心牌 + 人头单牌追对、已有对子/高牌弃杂牌摸更多 Steel/Baron K/Q 进留手区、三条/四条/五条/同花五条追牌**，修复低分葫芦 `already_full_house` 过度屏蔽）；`compute_power_hint()` 生成 `SHOP`/`BLIND_SELECT` 单手常规战力基线；`build_deck_summary()` 从剩余牌堆明细生成紧凑透视（含全点数 `ranks`）。1 亿会话 4 组算分快照（step 134/212/275/319）、2.58 亿新会话快照（step 272 实得 12,496,225 与 step 287 实得 258,212,761）与后期钢铁对子局 draw_hints 回放（step 280/282/315）已纳入回归测试。 |
| `joker_data.py` | 从本机 `Balatro.exe` 内嵌 `game.lua` 的 `P_CENTERS` 只读解析得到的 150 张小丑静态稀有度字典 `JOKER_RARITIES`（Common / Uncommon / Rare / Legendary），以及 `XMULT_JOKERS`、`PLUS_MULT_JOKERS`、`PLUS_CHIPS_JOKERS`、`POSITION_SENSITIVE_JOKERS` 轻量分类集合（`PLUS_CHIPS_JOKERS` 收录 `j_ice_cream`）。 |
| `balatro_zh_names.py` | 从本机 `Balatro.exe` 内嵌官方 `localization/zh_CN.lua`（并用 `localization/en-us.lua` 对齐）静态导出的官方简体中文名称表，无外部运行时依赖：`JOKER_ZH_NAMES`（150）、`CONSUMABLE_ZH_NAMES`（52）、`VOUCHER_ZH_NAMES`（34，含 2 个官方占位券）、`PACK_ZH_NAMES`（15）、`BLIND_ZH_NAMES`（30）、`TAG_ZH_NAMES`（24）、合并总表 `KEY_TO_ZH_NAME` 与 `EN_CARD_NAME_TO_ZH`（仅具体小丑/消耗牌/Boss 专有英文名，排除 `Joker`、`Small Blind`、`Big Blind`、`DNA` 等）；提供 `lookup_zh_name(key, fallback_en=None)` 查询官方中文名。 |
| `run_notes.py` | 跨局笔记持久化：默认写项目根目录的 `memory.json`；追加带 UTC 时间戳的记录，单条笔记最长 4000 字符，使用进程内锁与同目录临时文件原子替换；读到损坏文件只报错、不会覆盖。 |
| `balatro_runtime.py` | 低完整性沙盒统一运行时目录解析：`resolve_runtime_dir()` 依次探测 `<repo>/.balatro_runtime` → `%LOCALAPPDATA%\BalatroBot` → `<tempdir>\BalatroBot`（实际创建目录并写探针文件确认可写），并提供 `tmp/`、`cache/` 子目录与 `configure_runtime_environment()`，把 `TEMP`/`TMP`/`TORCH_HOME`/`TORCHINDUCTOR_CACHE_DIR`/`HF_HOME`/`HUGGINGFACE_HUB_CACHE`/`MODELSCOPE_CACHE` 统一切到工作区可写目录。 |
| `thought_log.py` | 实时思考日志与悬浮窗自动拉起：`append_thought()` 以线程锁追加 `live_thoughts.jsonl`，写失败只写 stderr；`ensure_overlay_running()` 用命名互斥量判重，优先同目录 `pythonw.exe` 以无窗口后台方式拉起悬浮窗，每个 MCP 进程最多尝试一次；自动拉起时把子进程 stderr 追加到可写运行时目录的 `thought_overlay.log`（默认 `.balatro_runtime\thought_overlay.log`，启动前若超过 512 KiB 自动截断清空，打不开则回退 `DEVNULL`）。 |
| `thought_overlay.py` | 基于 **PySide6 (Qt6)** 的只读透明漫画思考气泡：每像素 Alpha、抗锯齿 QPainter 绘制、微软雅黑与平滑缩放挂件，默认置顶、屏幕右下方（底边距底部 72px），50ms 增量轮询思考日志；启动时调用语音后台预热并显示逐字兜底 600ms。默认收起只显示最新一句；悬停控制条或双击气泡可「展开 / 收起」最近 50 条可平滑滚轮滚动的历史，展开时底边锚定、按所在屏幕可用区域向上扩展。可拖到虚拟桌面任意屏幕（负坐标/右侧副屏均可）、自动吸附并记忆位置、右下角可缩放宽度；默认加载本地小鲸鱼立绘 `assets/whale_mascot.png`（可替换或隐藏），支持单击隐藏/唤回、双击展开、右键菜单与滚轮互动；同名互斥量保证单实例。 |
| `feiyu_cosy_server.py` | 常驻本地流式 CosyVoice3 服务（stdlib `ThreadingHTTPServer`，手动 chunked 零额外缓冲并 flush）：`/health` 加载期间立即响应、`POST /stream` 输出 24 kHz 单声道 PCM16 s16le、`POST /cancel`、`POST /shutdown`。复用 Stage A/B 已验证优化：CPU ONNX 前端、TF32、FP32 LLM/Flow/HiFT、`add_zero_shot_spk` 缓存、Flow 6 步、事件唤醒、`18→25→37→50→100` 零欠载调度、有状态 WSOLA 1.1x，并注入 Flow 扩散步/LLM token/音频循环取消检查，实现旧流抢占与新流 GPU 启动 <100 ms；单实例文件锁 + 端口检测，空闲 30 分钟自动退出释放显存。 |
| `thought_tts.py` | 双线程（合成 + 播放）低延迟语音流水线：`BALATRO_TTS_ENGINE` 默认 `auto`，路由 `cosyvoice → feiyu_http → fish → sapi`，支持显式 `cosyvoice`/`feiyu_http`/`fish`/`edge`/`sapi`，以及显式旧 ONNX 兼容 `onnx`/`dafeiyu`/`local`。默认同步A（`interrupt=False`）：当前整句自然播完后，只取此刻最新 `_pending_job` 合成/播放，中间积压旧句标 `superseded`；单槽流式后端（`cosyvoice`/支持 `synthesize_stream` 的后端）在当前句完整播完前绝不提前发起下一句 `/stream`，避免服务端 preempt；非流式后端保留预合成。同步B（`interrupt=True`）新句立即抢占。CosyVoice 走端到端流式：≤90 字整条发送、超长仅按句末标点切分，边收 PCM 边直接喂 `WinMMWaveOutPlayer.play_stream()`，首包即触发 `on_playback_start`；Fish 复用长连接 `httpx.Client`；云端 MP3 兼容 WinMM MCI，本地 PCM16 用 WinMM waveOut 流式播放（音量 0–100 按 100ms 块缩放，`abort()` 立即停止）。结束原因区分 `completed` / `error` / `superseded` / `stopped`，每句输出 `[thought_tts] engine=... chars=... clauses=... ttfa=...ms synth_total=...ms status=... ttfa_ms=... total_ms=...` 诊断日志。 |
| `tts_local.py` | 本地低延迟 TTS 支撑模块：`CosyVoiceLocalBackend`（探测 `feiyu_cosyvoice\.venv\Scripts\python.exe` + `feiyu_cosyvoice\model` 或 `BALATRO_COSY_URL`；`warmup()` 探测/隐藏窗口拉起 GPU 服务、复用健康实例；`synthesize_stream()` 流式 POST 并支持 stop_event 触发 `/cancel`，跨 HTTP chunk 保留 1 字节做 16-bit PCM 帧对齐，只向下游输出偶数长度帧）；`WinMMWaveOutPlayer.play_stream()` 单次 `waveOutOpen` 连续喂入多个到达块、跨 chunk 2 字节帧对齐、实时音量、提交结束后追加 40ms 零值尾垫并严格等待全部 `WHDR_DONE`/Unprepare 完成后才释放缓冲、`stop_event` <10ms `waveOutReset`；旧大肥鱼模型目录/就绪检查/清单 SHA-256 校验/下载 CLI；Balatro 符号与术语规范化（`normalize_balatro_speech(text, translate_terms=False)` 默认面向中英双语 CosyVoice/wetext：**通用英文 `Boss/Ante/Tag/Reroll/Steel/Glass/DNA/Buff/Debuff/J/Q/K/A` 与阿拉伯数字原样保留，具体小丑/消耗牌/Boss 的官方英文牌名会按 `balatro_zh_names.EN_CARD_NAME_TO_ZH` 以词边界、长度降序自动替换为官方简体中文名**，如 `Hanging Chad→未断选票`、`Mime→哑剧演员`、`Driver's License→驾驶执照`、`Riff-Raff→乌合之众`、`Turtle Bean→黑龟豆`、`Cryptid→神秘生物`、`Violet Vessel→靛紫之杯`、`The Needle→针`，不误伤 `Boss/DNA/Tag/Buff/Debuff/Reroll/Steel/Glass/J/Q/K/A` 与数字；只口语化 `$5→5块`、`X3/×3/x3→乘3`、`+10→加10`、`-2→减2`，阿拉伯数字原样交给 wetext；仅旧版显式 ONNX/dafeiyu 传 `translate_terms=True` 套用英中术语表）、受保护小数的中文分句；`DaFeiYuOnnxBackend`（仅显式 `onnx` 兼容）；`FeiyuHttpBackend`（202 提交 → 轮询 job → WAV/PCM16）；`SapiFallbackBackend`（Windows SAPI5 `Microsoft Huihui` 兜底）。对应 `pyproject.toml` 的 `[local-tts]` 可选依赖。 |
| `tests/` | `pytest` 自动化测试（模型、笔记、RPC 客户端、MCP 工具、stdio 冒烟、实时思考日志、悬浮窗与 TTS 语音）。 |
| `pyproject.toml` | 项目元数据、依赖和 pytest 配置。 |

服务的工具名固定为：`get_state`、`select_blind`、`play_cards`、`discard_cards`、`reorder_jokers`、`reorder_hand`、`shop_action`、`save_run_note`、`read_run_notes`、`start_run`。

## 2. 前置环境检查

### 2.1 Python 与项目依赖

要求 **Python >= 3.10**（本项目在 Windows、Python 3.10.6 下验证）。在项目根目录执行：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

运行依赖：`edge-tts==7.4.2`、`fastmcp==4.1.8`、`httpx==0.29.0`、`pydantic==2.14.4`、`PySide6==6.12.1`；测试依赖：`pytest==9.2.0`。本地「蓝色大肥鱼」可选依赖：`sherpa-onnx>=1.13.8`、`numpy>=1.24`，安装命令为 `.\.venv\Scripts\python.exe -m pip install -e ".[local-tts]"`。如果已有 `.venv`，只需安装更新本项目及所需 extras。语音播报不需要安装 `ffmpeg`、`pygame` 等重型音频库。

### 2.2 真实游戏：Lovely / Steamodded / BalatroBot 检查项

以下只说明真实模式的**外部前置条件**；本仓库不安装 Mod，也不启动游戏。版本与安装方式以 [BalatroBot 官方安装页](https://coder.github.io/balatrobot/installation/) 为准。

| 组件 | 官方输入要求 | 检查点 |
| --- | --- | --- |
| Balatro | Steam 版 v1.0.1+ | 游戏能正常启动并进入主菜单。 |
| [Lovely Injector](https://github.com/ethangreen-dev/lovely-injector#manual-installation) | v0.8.0+ | 已按其手动安装说明安装；Windows 下通常是将 `version.dll` 放在 `Balatro.exe` 同目录。 |
| [Steamodded](https://github.com/Steamodded/smods/wiki) | v1.0.0-beta-1221a+ | 已安装到 `%AppData%\Balatro\Mods\smods\`。 |
| BalatroBot Mod | [最新 release](https://github.com/coder/balatrobot/releases) | 已放入 `%AppData%\Balatro\Mods\balatrobot\`，目录内有 `balatrobot.json`、`balatrobot.lua`、`src\lua\` 等文件；`DebugPlus` 仅调试时需要。 |
| BalatroBot CLI 用 uv | v0.9.21+ | 用官方推荐的 `uvx balatrobot serve` 启动游戏与 API；这不属于本 MCP Server 的 Python 依赖。 |

启动后确认 BalatroBot API 在默认 `127.0.0.1:12346` 可用。若使用 `uvx balatrobot serve --port PORT` 改了端口，请同步把本项目的 `BALATROBOT_URL` 设为 `http://127.0.0.1:PORT`。

### 2.3 连通性检查（直接访问 BalatroBot HTTP API）

以下 PowerShell 命令使用 `Invoke-RestMethod` 发送 JSON-RPC 2.0 请求（不是访问 MCP Server）：

```powershell
# health
$body = @{ jsonrpc = "2.0"; method = "health"; id = 1 } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:12346/" -ContentType "application/json" -Body $body

# gamestate
$body = @{ jsonrpc = "2.0"; method = "gamestate"; id = 2 } | ConvertTo-Json -Compress
$response = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:12346/" -ContentType "application/json" -Body $body
$response.result.state
```

`health` 的期望响应形如 `{"jsonrpc":"2.0","result":{"status":"ok"},"id":1}`；`gamestate` 的 `result.state` 应是一个非空状态名，例如 `BLIND_SELECT` 或 `SELECTING_HAND`。如果连接被拒绝，先检查游戏是否在运行、BalatroBot 是否加载、端口是否被占用。

在 bash / Git Bash 中也可以直接用 `curl`：

```bash
curl -s -X POST http://127.0.0.1:12346/ -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","method":"health","id":1}'
```

## 3. 环境变量速查表

本项目读取下表中的 **41 个可配置环境变量**；不会自动加载 `.env` 文件。请在 Shell 或 MCP 客户端的 `env` 中显式设置。

| 环境变量 | 默认值 | 用途与取值 |
| --- | --- | --- |
| `MOCK_MODE` | 未设置（关闭） | 开启 Mock 后端。去掉首尾空白并转小写后为 `1`、`true`、`yes`、`on` 时启用，其余值/未设置均关闭。开启时 `create_rpc()` 返回 `MockRPC(seed=0)`，不访问 HTTP。 |
| `BALATROBOT_URL` | `http://127.0.0.1:12346` | BalatroBot JSON-RPC 服务根地址，必须以 `http://` 或 `https://` 开头；客户端会去掉末尾 `/` 后再访问 `/`。非默认端口时修改这里。 |
| `BALATROBOT_TIMEOUT` | `30.0` | 单次 HTTP 请求超时（秒）。意外值、非数字或 `<= 0` 回退到 `30.0`。 |
| `BALATROBOT_RETRIES` | `2` | 只读方法（`health`、`gamestate`、`rpc.discover`）的额外重试次数。意外值或负数回退到默认值 `2`。 |
| `BALATRO_MEMORY_PATH` | `<项目根目录>\memory.json` | 笔记文件路径。相对路径相对项目根目录（不是当前工作目录）；支持 `~`；空字符串回退默认路径。 |
| `BALATRO_THOUGHT_LOG_PATH` | `<项目根目录>\live_thoughts.jsonl` | 实时思考 JSONL 路径。相对路径相对项目根目录；空字符串或未设置回退默认路径。MCP Server 与手动启动的悬浮窗必须指向同一文件。 |
| `BALATRO_AUTO_OVERLAY` | 开启（Mock 模式除外） | 自动拉起悬浮窗开关。值为 `0`、`false` 或 `off`（忽略首尾空白与大小写）时关闭；`MOCK_MODE` 开启时默认不拉起，只有显式值为 `1` 才会覆盖。`pytest` 进程因 `PYTEST_CURRENT_TEST` 存在而自动跳过。 |
| `BALATRO_IDLE_ANIMATION` | 开启（`1`） | 悬浮窗三段式待机演出总开关。去除首尾空白并转小写后为 `0`、`false` 或 `off` 时完全关闭（不启动待机计时、呼吸/思考点动画、垫场碎碎念和长等待提示）；其余值（含未设置/空字符串）开启。 |
| `BALATRO_IDLE_QUIP_SECONDS` | `8.0` | 进入垫场碎碎念的待机秒数阈值（非负有限数）。`0` 时只保留呼吸/思考动画与 25 秒长等待提示，不替换正文；负数、非数字、`nan`、`inf` 记 stderr 并回退 `8.0`；空值或未设置使用 `8.0`。 |
| `BALATRO_MASCOT_PATH` | `<项目根目录>\assets\whale_mascot.png` | 挂件 PNG 路径；相对路径相对项目根目录，支持 `~`。手动启动的 `--mascot 路径` 优先于此变量。默认使用仓库内本地小鲸鱼素材；路径不存在时静默回退纯气泡，不留空白占位。 |
| `BALATRO_MASCOT_SIZE` | `112` | 挂件目标高度（像素）；`0` 隐藏挂件并回退纯气泡。正数小于 64 按 64、大于 220 按 220 钳制；负数或非整数记 stderr 并回退 `112`；空值或未设置使用默认值。 |
| `BALATRO_TTS_ENABLED` | 开启（`1`） | 悬浮窗语音播报开关。去除首尾空白并转小写后为 `0`、`false` 或 `off` 时静音；未设置或为空字符串时开启。 |
| `BALATRO_TTS_INTERRUPT` | 关闭（`False`，同步A） | 默认同步A：当前整句自然播完后只取此刻最新一条待播句，期间积压旧句全部 `superseded` 跳过；单槽流式后端（CosyVoice 等）在当前句完整播完前不会提前发起下一句 `/stream`，避免服务端 preempt 截断当前句。设为 `1`、`true`、`yes`、`on` 等真值时切换为同步B：新 thought 到达立即打断当前句并播最新句。静音与关闭窗口不受该变量影响，始终立即停止。 |
| `BALATRO_TTS_VOLUME` | `20` | 语音播报音量，整数 `0–100`。超出范围自动钳制到 `0..100`；非整数记 stderr 并回退默认值 `20`，空值或未设置直接使用默认值 `20`。悬浮窗运行中可用控制条 `音-` / `音+` 或语音区域滚轮实时调节（`±10`）；调节只改音量数值，不解除手动静音。 |
| `BALATRO_TYPEWRITER_MS` | `65` | 收起态逐字输出基础间隔（毫秒）；仅在语音开启且收到开播回调时生效。`0` 关闭打字机、直接显示全文；非整数字符串或负数记 stderr 并回退默认值 `65`；空值或未设置使用默认值。`duration_ms` 有效时实际间隔按本句音频时长自适应（见第 4.2 节），无法取得时使用本值。静音（语音关闭）、等待兜底或合成失败时直接显示全文，不启动打字。 |
| `FISH_API_KEY` | 空（未配置） | Fish Audio API Key。`auto` 路由中本地 CosyVoice 与 Feiyu 均不可用或失败时，非空 Key 才会使用 Fish Audio 免费模型；超时、限流（429）或报错时本次自动静默回退 SAPI。显式 `BALATRO_TTS_ENGINE=fish` 时仍保留 Fish → Edge 路径。 |
| `FISH_AUDIO_MODEL` | `s3-pro-free` | Fish Audio 模型，默认严格为免费模型 `s3-pro-free`，不会自动回落到付费模型。 |
| `FISH_AUDIO_VOICE_ID` | `fe50cdf3040449298470d58ff0991e1d` | Fish Audio 参考声线 ID（「蓝色大肥鱼」）；备用声线：`4414d91f86844e57ba5e511ccb78fa6d`。 |
| `FISH_AUDIO_SPEED` | `1.15` | Fish Audio 语速（正数，放在请求体 `prosody.speed`）。非数字或 `<= 0` 时记 stderr 并回退默认值。 |
| `FISH_AUDIO_TIMEOUT` | `6.0` | Fish Audio 请求超时（秒，正数）。非数字或 `<= 0` 时回退默认值；超时会触发本次 `edge-tts` 回退。 |
| `BALATRO_EDGE_VOICE` | `zh-CN-XiaoyiNeural` | `edge-tts` 音色，默认偏活泼少女解说感。 |
| `BALATRO_EDGE_RATE` | `+15%` | `edge-tts` 语速。 |
| `BALATRO_EDGE_PITCH` | `+10Hz` | `edge-tts` 音调。 |
| `BALATRO_EDGE_BYPASS_PROXY` | `1`（开启） | 是否仅在 `edge-tts` 合成期间临时绕过系统代理、直连 `speech.platform.bing.com`。去空白转小写后为 `0`、`false` 或 `off` 时关闭；未设置或为空字符串时开启。不会关闭全局代理或修改注册表，合成结束（含异常）后恢复原 `NO_PROXY` / `no_proxy`。 |
| `BALATRO_EDGE_TIMEOUT` | `8.0` | 单次 `edge-tts` 合成超时（秒，正数，按 `asyncio.wait_for` 执行）。非数字、零或负数记 stderr 并回退默认值 `8.0`；空值或未设置直接使用默认值。超时会抛出并记录合成错误、清理临时文件，不会卡住语音线程，后续句子仍会继续处理。 |
| `BALATRO_TTS_ENGINE` | `auto` | 语音引擎路由：`auto` 依次尝试 `cosyvoice`（本地 CosyVoice3 资产/URL 就绪或注入后端时）→ `feiyu_http`（配置了 URL/后端时）→ `fish`（配置了 `FISH_API_KEY` 时）→ `sapi`；也可显式指定 `cosyvoice` / `feiyu_http` / `fish` / `edge` / `sapi`。旧 ONNX 已移出 `auto`，仅在显式 `onnx`（兼容别名 `dafeiyu` / `local`）时使用。未知值记 stderr 并回退 `auto`。 |
| `BALATRO_TTS_MODEL_DIR` | `%LOCALAPPDATA%\BalatroBot\models\digitallife-dafeiyu-voice` | 本地「蓝色大肥鱼」ONNX 模型目录；支持 `~` 与覆盖默认路径。`is_dafeiyu_model_ready()` 检查 6 个核心运行时文件；`verify_dafeiyu_model()` 按 `DaFeiYuVoice.json` 校验全部文件字节数与 SHA-256。 |
| `BALATRO_LOCAL_TTS_THREADS` | `min(6, CPU 核数)` | 本地大肥鱼 ONNX 推理线程数（正整数）；非法或非正数记 stderr 回退自动值。本机 9800X3D 上默认 6。 |
| `BALATRO_LOCAL_TTS_SPEED` | `1.15` | 本地大肥鱼 ONNX 语速（正数）；非法或非正数记 stderr 回退 `1.15`。 |
| `BALATRO_FEIYU_API_URL` | 空（未配置） | 可选 Feiyu HTTP 服务根地址（如 `http://127.0.0.1:9880`）。配置后 `auto` 会在本地 CosyVoice 不可用/失败时尝试 `feiyu_http`；端点契约为 `POST /v1/speech`（202）→ `GET /v1/jobs/{id}` 轮询 → `GET /v1/jobs/{id}/audio`。 |
| `BALATRO_FEIYU_API_KEY` | 空（未配置） | 可选 Feiyu HTTP `Authorization: Bearer <key>` 密钥；为空时不发送 Authorization。 |
| `BALATRO_FEIYU_VOICE` | `feiyu` | Feiyu HTTP 请求体 `voice` 字段。 |
| `BALATRO_FEIYU_STYLE` | `cute` | Feiyu HTTP 请求体 `style` 字段。 |
| `BALATRO_COSY_URL` | 未设置（`http://127.0.0.1:18923`） | 本地 CosyVoice 流式服务根地址；设置后客户端直接复用该地址（即使未放本地资产也可作为 `auto` 候选）。未设置时按 `BALATRO_COSY_HOST`/`BALATRO_COSY_PORT` 组合。 |
| `BALATRO_COSY_HOST` | `127.0.0.1` | 服务监听地址；客户端自动拉起服务时同步使用该地址。 |
| `BALATRO_COSY_PORT` | `18923` | 服务监听端口；客户端也用它构造默认 URL。 |
| `BALATRO_COSY_STYLE` | `cute` | CosyVoice3 本地音色（`cute` 微调音色 / `gentle` 基础音色），客户端 `/stream` 请求体和自动拉起服务共用。 |
| `BALATRO_COSY_SPEED` | `1.1` | CosyVoice3 语速（范围 0.25–4.0）；默认 1.1x 由有状态 WSOLA 实现，不改变音高。 |
| `BALATRO_COSY_FLOW_STEPS` | `6` | Flow 扩散步数（1–100）；默认 6 步为低延迟最优平衡。 |
| `BALATRO_COSY_IDLE_MINUTES` | `30` | 服务空闲自动退出分钟数（0 表示永不退出）；退出后释放约 3.3 GiB 显存。 |
| `BALATRO_COSY_HOP_SCHEDULE` | `18,25,37,50,100` | 流式 token hop 调度（逗号分隔正整数，最后一项重复）；默认细化调度在 3 条基准文本×3 次测试中实现 0 ms 播放欠载。 |

补充：`BALATRO_TTS_VOLUME`、`BALATRO_TTS_INTERRUPT`、`BALATRO_TTS_ENGINE`、`BALATRO_TTS_MODEL_DIR`、`BALATRO_LOCAL_TTS_THREADS`、`BALATRO_LOCAL_TTS_SPEED`、`BALATRO_FEIYU_*`、`BALATRO_COSY_*`、`FISH_API_KEY`、`FISH_AUDIO_*` 与 `BALATRO_EDGE_*` 由 `thought_tts.py` / `tts_local.py` 读取（`BALATRO_COSY_*` 中的服务端设置也由 `feiyu_cosy_server.py` 读取）；`BALATRO_TYPEWRITER_MS`、`BALATRO_IDLE_ANIMATION`、`BALATRO_IDLE_QUIP_SECONDS`、`BALATRO_MASCOT_PATH`、`BALATRO_MASCOT_SIZE` 由 `thought_overlay.py` 读取；`BALATRO_AUTO_OVERLAY`、`BALATRO_THOUGHT_LOG_PATH` 由 `thought_log.py` 读取。悬浮窗/Cosy 服务的日志、文件锁与位置记忆文件优先写入工作区可写运行时目录 `.balatro_runtime/`（`thought_overlay.log`、`feiyu_cosy_server.log`、`feiyu_cosy_server.lock`、`thought_overlay_state.json`，并含 `tmp/`、`cache/` 子目录），实际不可写时依次回退 `%LOCALAPPDATA%\BalatroBot` 与 `<tempdir>\BalatroBot`，不再依赖低完整性沙盒不可写的 AppData/Temp。文本值为空字符串时回退默认值。写操作的重试数固定默认为 `1`，且只对“连接尚未建立”的错误重试，不会在写请求可能已送达后盲目重放；`retry_backoff=0.25` 秒是 `BalatroRPC` 的构造参数，不是环境变量。`BALATROBOT_RETRIES` 不控制写重试次数。`PYTEST_CURRENT_TEST` 是 `pytest` 自动写入的环境标志，本项目只读取它以跳过自动拉起悬浮窗，不是可配置项。`feiyu_cosy_server.py` 另支持高级变量 `BALATRO_COSY_MODEL_DIR`、`BALATRO_COSY_REPO_DIR`、`BALATRO_COSY_LOCK_PATH` 与对应 CLI 参数 `--model-dir` / `--cosyvoice-repo` / `--host` / `--port` / `--style` / `--speed` / `--flow-steps` / `--idle-minutes` / `--hop-schedule`；`BALATRO_COSY_LOCK_PATH` 显式指定但不可写时会自动回退到可写运行时锁并记录日志。

## 4. 启动、模式切换与测试

### 4.1 Mock 模式（无需 Balatro）

在 DSH 配置中设置 `"MOCK_MODE": "1"`（见第 6 节），或在当前 PowerShell 会话中直接启动 stdio Server：

```powershell
$env:MOCK_MODE = "1"
.\.venv\Scripts\python.exe .\balatro_mcp.py
```

`balatro_mcp.py` 是 stdio MCP Server：它启动后等待 MCP 客户端发消息，**不会打开菜单或打印普通 CLI 提示**；请通过 MCP 客户端调用或用 `Ctrl+C` 结束。

验证方式：接入 DSH 后调用 `get_state`。当前 Mock 初始应为 `ok: true`，`state.state == "SELECTING_HAND"`、`state.current_blind == "small"`、`state.blind_target == 300`、`state.money == 20`、手牌 8 张、小丑牌 2 张、消耗牌 2 张。也可以不接 DSH，运行下面的内存内客户端自检（预期输出 `SELECTING_HAND`）：

```powershell
$env:MOCK_MODE = "1"
@'
import asyncio
from fastmcp import Client
from balatro_mcp import create_server

async def main():
    async with Client(create_server()) as client:
        result = await client.call_tool("get_state", {})
        print(result.structured_content["state"]["state"])

asyncio.run(main())
'@ | .\.venv\Scripts\python.exe -
```

Mock 的初始状态故意停在 `SELECTING_HAND`，此时默认的 `start_run({})` 会被 `INVALID_STATE` 拦截；传 `force=True` 才会主动弃局重开。要手工验证普通开局，可先在 Python 中执行 `rpc = MockRPC(seed=0)`、`await rpc.call("menu")` 把该实例切到 `MENU`，再把它传给 `create_server(rpc)` 并调用 `start_run({})`；`GAME_OVER` 自动 `menu` → `start` 与 `force=True` 主动重开流程由自动测试覆盖。

### 4.2 真实游戏模式

先满足第 2.2 节检查项并启动 BalatroBot API，然后关闭 Mock（`MOCK_MODE` 为 `0` 或删除该变量）：

```powershell
Remove-Item Env:MOCK_MODE -ErrorAction SilentlyContinue
$env:BALATROBOT_URL = "http://127.0.0.1:12346"  # 可选，默认即此值
.\.venv\Scripts\python.exe .\balatro_mcp.py
```

真实模式只使用 `BalatroRPC`；游戏或 BalatroBot 不可用时会返回 `RPC_UNAVAILABLE` 等错误，**不会自动降级到 Mock**。在 DSH 中切换时，把配置里的 `"MOCK_MODE": "1"` 改成 `"0"`（或删掉该键），并重新加载 MCP 连接。

### 4.3 自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

当前基线共 **590 个测试**（当前环境全部通过）：`tests/test_hand_eval.py`（150）、`tests/test_models.py`（68）、`tests/test_jokers.py`（33）、`tests/test_run_notes.py`（12）、`tests/test_rpc_client.py`（22）、`tests/test_thought_log.py`（58）、`tests/test_thought_tts.py`（29）、`tests/test_tts_local.py`（27）、`tests/test_cosyvoice_stream.py`（15）、`tests/test_feiyu_cosy_server.py`（12）、`tests/test_runtime_dir.py`（15）、`tests/test_mcp_tools.py`（117）、`tests/test_consumable_guards.py`（29）、`tests/test_balatro_zh_names.py`（3）。测试用 `tmp_path` 隔离 `BALATRO_MEMORY_PATH` 与 `BALATRO_THOUGHT_LOG_PATH`；`test_mcp_tools.py` 还通过 `BALATRO_AUTO_OVERLAY=0` 防止测试触发真实悬浮窗；`test_thought_log.py`、`test_thought_tts.py`、`test_tts_local.py` 与 `test_cosyvoice_stream.py` 通过 `BALATRO_TTS_ENABLED=0` 或显式引擎隔离并用替身 mock 掉 `edge_tts`、`httpx`、`sherpa_onnx`、`winmm`、CosyVoice 推理器与 HTTP 客户端，不会联网、加载真实模型或真实发声；`test_feiyu_cosy_server.py` 用 mock engine 覆盖 WSOLA、加载状态、chunked 流、取消/抢占、断开与单实例锁，不加载真实权重。逐字输出使用 fake TTS 回调与 Qt 离屏事件循环验证；待机演出由虚拟时钟直接推进 `_idle_tick` 验证，不等待真实 3/8/25 秒。悬浮窗测试在 `tests/conftest.py` 中设置 `QT_QPA_PLATFORM=offscreen` 并共享一个 `QApplication`，所有 Qt 用例在离屏后端运行、不访问真实显示桌面；鲸鱼挂件用例使用临时目录中的素材/位置状态文件（`state_path`），不读写真实用户状态。若根目录已有真实对局的 `memory.json`，测试会断言其前后字节不变，不会新建、修改或删除该文件；stdio 子进程测试也断言根目录 `live_thoughts.jsonl` 前后字节不变。

**Windows / 沙箱注意：** `tests/test_mcp_tools.py` 中的 stdio 冒烟测试会用 `PythonStdioTransport` 实际拉起一个 Python 子进程并建立 stdio 管道。在 DSH 等受限沙箱中运行时，需要允许创建子进程/管道的权限（本仓库验收时以 `danger-full-access` 运行全量测试）；否则该用例可能因 `WinError 5`（拒绝访问）失败。普通 Windows 终端不受此限制。

**推荐推理等级：** DSH 桌面端实际打牌推荐 **`Medium`**（快车道直接执行，只有弃牌选路线、商店换核心/预算权衡、Boss 天克破局三类节点需要慢想）；无头开发、批量联调与调试可开 **`Max`**。

### 4.4 实时思考悬浮窗

- **自动拉起**：仅仅通过 `python balatro_mcp.py` 或 DSH 的 stdio MCP 配置启动 MCP 进程不会弹窗，调用 `save_run_note` / `read_run_notes` 也不会触发；只有实际调用游戏工具并首次成功读取、解析 `gamestate` 后，`_fetch_state()` 才调用 `ensure_overlay_running()`（`get_state` 与各动作工具均经过它）。非 Mock 模式默认自动启动；`MOCK_MODE` 开启时默认不启动（即使调用 `get_state` 也不会弹窗），仅在显式 `BALATRO_AUTO_OVERLAY=1` 时覆盖。`pytest` 进程（存在 `PYTEST_CURRENT_TEST`）一律不自动启动。
- **单实例**：悬浮窗持有命名互斥量 `Local\BalatroBotThoughtOverlay`；已有实例时自动拉起直接跳过，手动启动的新进程也会静默退出。每个 MCP 进程最多尝试自动拉起一次，若你关闭悬浮窗，要重连 MCP 或手动启动才会再次出现。
- **手动启动**：双击 `start_overlay.bat`（优先使用 `.venv\Scripts\pythonw.exe`，不存在时回退 `python.exe`），或在项目根目录执行：

```powershell
.\start_overlay.bat
# 或直接运行（需要保留控制台时）
.\.venv\Scripts\python.exe .\thought_overlay.py
# 指定日志文件
.\.venv\Scripts\python.exe .\thought_overlay.py --log .\live_thoughts.jsonl
```

悬浮窗只读取思考日志，不修改日志或游戏状态；文件尚不存在时显示等待提示，之后每 50ms 增量读取。`--log` 未指定时按 `BALATRO_THOUGHT_LOG_PATH`、默认 `live_thoughts.jsonl` 的顺序解析（与 MCP Server 一致）。请在启动悬浮窗的同一 Shell 中设置相同的 `BALATRO_THOUGHT_LOG_PATH`，否则两者可能读/写不同文件。启动时还会调用 `ThoughtTTS.warmup()`（后台守护线程，不阻塞 Qt 主线程与 UI）：`auto`/`cosyvoice` 模式下探测 `http://127.0.0.1:18923/health`，已有常驻服务直接复用（健康实例 warmup 约数毫秒），未运行则以 `CREATE_NO_WINDOW` 隐藏拉起 `feiyu_cosy_server.py`，日志写入 `.balatro_runtime\feiyu_cosy_server.log`（启动前超过 512 KiB 自动截断，打开失败回退 `DEVNULL`），等待模型加载与短句预热完成后才标记就绪；首句因此无需承担约 11 秒加载和冷启动核函数开销。悬浮窗自身 stderr 也会写入 `.balatro_runtime\thought_overlay.log`，可在其中看到启动、引擎、预热与 `ttfa_ms`/`total_ms` 日志。

- **透明漫画气泡外观（PySide6 / Qt6）**：窗口使用 `Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool` 与 `Qt.WA_TranslucentBackground` 实现每像素 Alpha，QPainter 开启抗锯齿/平滑缩放绘制：默认宽 420px，四周约 14px 透明外边距，主气泡为纯白 `#FFFFFF`、约 28px 大圆角、深蓝 `#24346B` 3px 描边，带淡蓝灰柔和投影；右下角两颗一大一小独立椭圆思考泡泡同样是白底、深蓝描边与柔和投影，不被主气泡裁切。字体为 Microsoft YaHei UI 11pt（`A-` / `A+` 可在 9–18pt 间调整，正文约 1.45 倍行高）。默认置顶且**不启用全局半透明**（不透明度 1.0；点 `透明` 依次循环 0.92 / 0.80 / 1.0）。小鲸鱼挂件的替换与互动见下方说明。
- **小鲸鱼挂件与互动**：默认加载随仓库分发的本地透明立绘 `assets/whale_mascot.png`（蓝发小女仆）；也可手动启动时加 `--mascot 路径`，或设置 `BALATRO_MASCOT_PATH` 指向新 PNG。`BALATRO_MASCOT_SIZE` 默认 112px（范围 64–220）；设为 `0` 或图片缺失/损坏时优雅回退纯气泡。挂件默认位于气泡右下方、露出气泡下沿，不遮挡正文；窗口中心位于当前屏幕左半区时，立绘会以 **QPainter 镜像**（水平翻转）贴到气泡左侧，位置与左右镜像随拖动/屏幕切换实时更新。气泡、尾巴、挂件均保持透明背景，挂件按原图比例平滑缩放，底边与气泡下沿对齐。将窗口拖到屏幕左右/顶部/底部附近（约 24px 内）会自动吸附屏幕边缘，并把 `x` 与 `anchor_bottom` 写入可写运行时目录的 `thought_overlay_state.json`（默认 `.balatro_runtime/thought_overlay_state.json`，依次回退 `%LOCALAPPDATA%\BalatroBot`、`<tempdir>\BalatroBot`），下次启动恢复位置并经过虚拟桌面可见性校正，避免完全移出屏幕。
  **互动**：鼠标单击小鲸鱼可隐藏气泡（只留小鲸鱼；`_records`/日志不变），再单击恢复气泡；双击小鲸鱼在气泡可见时切换展开历史、气泡隐藏时恢复气泡并展开；右键小鲸鱼或气泡弹出原生右键菜单（开启/静音语音、同步模式 A/B、展开/收起历史、显示/隐藏气泡、关闭悬浮窗）；按住小鲸鱼拖动超过 5px 才视为拖动（4px 内松开仍算点击，避免误触）；滚轮悬停小鲸鱼时向上/向下每次放大/缩小 8px（钳制 64–220px，底边锚点不变）；滚轮位于控制条语音区域时调音量，展开历史时滚动列表。待机时小鲸鱼会轻呼吸浮动并轻微歪头；语音开播瞬间做一次约 5px 的开心小跳。挂件在展开历史时仍显示在角落；隐藏气泡、展开历史或调整大小时历史真实记录与日志都不受影响。
- **默认收起态**：只渲染当前语音驱动的记录（空闲时为最新 1 条思路），高度随这一句的行数在约 120–220px 内自适应；顶部彩色圆角胶囊按动作着色（出牌绿、弃牌橙、商店金、重排紫、选盲/开局浅蓝，白字），旁边 `A4·R9 · 19:21:04` 为底注/回合与本地时间，随后是思考正文。内存中始终只保留最近 50 条记录；语音开启且上一条仍在合成/播报时，收起态气泡保持正在展示的那一条（不会瞬间跳到最新句），直到新句的 `on_playback_start` 按 token 切过来或合成失败才兜底刷新（详见下文）；无语音时静音直接显示最新全文。
- **向上展开 / 收起与多屏**：悬停显示顶部控制条，按钮中的 `展开` / `收起` 切换两种模式；**双击气泡内容区**也可快速切换（控制条与缩放手柄区域会拦下双击，不会重复触发）。展开时底边 `y + height` 保持不变，窗口向上扩展到约 340px 高；扩展高度通过 `QGuiApplication.screenAt(底边中心/窗口中心)` 找到窗口当前所在屏幕的 `availableGeometry()`，顶边不超过当前屏幕可用区域顶部（靠近任务栏/屏幕顶端时自动减小高度），负坐标和右侧/左侧扩展副屏都按虚拟桌面全局坐标处理，不会钳回主屏。展开态显示最近 50 条按时间排序的记录（彩色动作标签，平滑滚轮滚动、无系统滚动条），进入或收到新消息时自动滚到最新一条；点 `收起` 后底边仍保持不动，窗口向下收紧回最新单句。
- **控制条与其他操作**：控制条按钮依次为 `置顶`（切换置顶）、`透明`（循环透明度）、`展开` / `收起`、`语音`（一键开启 / 静音）、`音-` / `音+`（音量每次 `-10%` / `+10%`）、`A-` / `A+`、`清空`、`×`（关闭悬浮窗，不停止 MCP）；平时完全隐藏，鼠标移入气泡时右上角浮现半透明圆角浅蓝工具条，移出约 350ms 后隐藏。语音按钮开启时显示当前音量（如 `语音20%`），静音时固定显示 `静音`；鼠标悬停在语音按钮或 `音-` / `音+` 区域时，滚轮向上 / 向下可直接 `+10` / `-10` 调音量，且不会误触发历史列表滚动。调节音量（包括在静音状态下调大）只改变数值，**不覆盖手动设置的静音状态**。按住气泡内容任意处可拖动窗口到虚拟桌面任意位置（负坐标/右侧副屏均可；仅保证至少 64×48px 留在虚拟桌面内防止彻底丢失）；右下角隐藏手柄可拖动缩放宽度并自动重排正文和尾巴。收起态点 `清空` 会清空当前显示与内存里的最近 50 条历史缓存，回到等待第一句思路的提示；**不会删除 `live_thoughts.jsonl` 文件**，之后的新记录仍会继续显示（旧行不会重放）。
- **中文语音播报（默认自动优先本地流式 CosyVoice3）**：`thought_overlay.py` 启动时创建 `thought_tts.ThoughtTTS` 并调用非阻塞 `warmup()` 后台探测/拉起/预热常驻 GPU 服务，只自动播报启动之后新追加的 `thought`；历史只显示不重放。只朗读清理后的 `thought` 正文（剔除时间戳/Ante/Round 前缀与换行），界面显示始终保留原文；仅送入 TTS 的文本会通过 `normalize_balatro_speech()` 把 `X3.5`/`x3`/`×3`/`+20`/`-1`/`$15` 转成 `乘3.5`/`乘3`/`加20`/`减1`/`15块`；**默认保留通用游戏英文直念但会把具体英文牌名转成官方简体中文名**（`Boss`/`Ante`/`Tag`/`Reroll`/`Steel`/`Glass`/`DNA`/`Buff`/`Debuff`/`J/Q/K/A` 等通用词与阿拉伯数字保留；`Hanging Chad`→`未断选票`、`Mime`→`哑剧演员`、`Driver's License`→`驾驶执照`、`Riff-Raff`→`乌合之众`、`Turtle Bean`→`黑龟豆`、`Photograph`→`照片`、`Blackboard`→`黑板`、`Blueprint`→`蓝图`、`Brainstorm`→`头脑风暴`、`Vampire`→`吸血鬼`、`Cryptid`→`神秘生物`、`Violet Vessel`→`靛紫之杯`、`The Needle`→`针` 等按 `balatro_zh_names.EN_CARD_NAME_TO_ZH` 词边界、长度降序自动替换，绝不误伤通用词与数字），阿拉伯数字原样交给服务端 `wetext` 读成自然中文（如 `300`→`三百分`、`3.5`→`三点五`，同时避免 raw wetext 把 `X3` 读成 `x三乘三` 或把 `$15` 读成美元）；仅旧版显式 `onnx`/`dafeiyu` 路径传 `translate_terms=True` 保留中文术语表兼容。`BALATRO_TTS_ENGINE` 默认 `auto`，按 `cosyvoice → feiyu_http → fish → sapi` 依次尝试并自动回退；本地 CosyVoice3 资产就绪或配置了 `BALATRO_COSY_URL` 时优先本地 `cute` 1.1x 流式，否则按 Feiyu HTTP、Fish Audio（`FISH_API_KEY`）、SAPI5 兜底；旧 ONNX 仅显式 `BALATRO_TTS_ENGINE=onnx` 时兼容启用。合成与播放分别运行在 `balatro-thought-tts-synth` 与 `balatro-thought-tts-play` 两个守护线程；CosyVoice 到达所选引擎后由合成线程预取首块并交给播放线程，播放线程通过 `WinMMWaveOutPlayer.play_stream()` **单次 `waveOutOpen`** 连续播放后续流式 PCM 块（不重建/不断开设备），首块到达即触发 `on_playback_start`；≤90 字整条发送以保证语调连贯，仅超长文本按句末标点切分并保持连续播放。云端 MP3 走兼容的 WinMM MCI 路径，Fish Audio 在 `ThoughtTTS` 内复用长连接 `httpx.Client`。本地 PCM16 由 `WinMMWaveOutPlayer` 通过 64 位安全的 `ctypes` WinMM `waveOut` 接口按约 100ms 小块施加当前音量（0–100）后流式播放，活跃 `WAVEHDR`/缓冲引用保持到 `WHDR_DONE` 并 `waveOutUnprepareHeader`，`abort()`/`stop_event` 用 `waveOutReset()` 实现快速停播（实测停止事件到 reset 约数毫秒）。音量默认为 `20`（`BALATRO_TTS_VOLUME`，0–100），播放中可继续调节。
- **逐字打字机与语音 token 同步（语音驱动字幕）**：`BALATRO_TYPEWRITER_MS`（默认 65ms，0 关闭）控制收起态逐字显示；每条新日志绑定 token 后调用 `ThoughtTTS.speak(thought, token=token)`，`on_playback_start(token, text, duration_ms)`（兼容旧 2 参回调）与 `on_playback_done(token, reason)` 经 Qt 信号排队到主线程。收起态语音开启时：① 空闲气泡收到新句先锁定整句高度显示 `……`，启动 `TYPEWRITER_FALLBACK_MS = 600ms` 兜底定时器并送去合成；② 正在展示某句时新记录只追加历史与更新待播，不覆盖当前气泡；③ 开播后按 `clamp(duration_ms / max(1, len(text)) * 0.92, 30, 140)` 毫秒逐字显示；本地大肥鱼在首分句开声时给出按分句字符比例估算的总时长，MCI 路径查询音频真实时长；`duration_ms` 无效时使用 `BALATRO_TYPEWRITER_MS`，`0` 或展开时直接全文；④ `completed` 让气泡停在刚念完的完整句，`error` 且无待播时立刻揭示最新全文（含等待兜底），`superseded` 只移除旧 token。静音、清空、展开/收起、关闭窗口会取消打字与兜底定时器；启动时历史不朗读也不播打字动画。
- **三段式待机思考演出**：仅在「已收到至少 1 条真实记录 + 收起态 + 无正在进行的打字机 + 语音空闲（未合成/播报/非忙碌）」时计时，以约 100ms 的低开销刷新驱动；新 `thought` 到达、开始语音播报、点击 `清空` 或关闭窗口都会立刻归零待机状态，展开历史时暂停并在收起后按已累计时间继续（不丢计时）。`3s` 起进入阶段一：两颗思考小圆点按约 2.4 秒周期柔和呼吸，元信息右侧循环显示 `· 思考中.` / `··` / `···`（0.4 秒/步），加载了 `mascot.png` 时挂件以约 2px、2.8 秒周期轻微上下浮动；`8s` 起进入阶段二：按上一条真实记录动作选用本地台词池（`play_cards`/`discard_cards`、`shop_action`、其余动作为一组），约每 9 秒轮换、避免连续重复，气泡胶囊临时改为靛蓝色 `思考`，正文显示垫场碎碎念——这些台词只在展示层生成，**绝不追加进 `_records`、内存历史或 `live_thoughts.jsonl`**；`25s` 起进入阶段三：元信息区显示 `长思考 / 压缩中 · 已等待 XXs`（实时递增）。展开历史始终只显示真实记录。`BALATRO_IDLE_QUIP_SECONDS=0` 只关闭垫场换字（仍保留阶段一动画与阶段三长等待提示）；`BALATRO_IDLE_ANIMATION=0` 完全关闭待机计时与全部三段演出。语音播放/合成/等待开播期间不会误触发待机演出。
- **本地流式 CosyVoice3（默认优先，cute 1.1x）**：模型与独立运行环境位于仓库根目录已忽略的 `feiyu_cosyvoice\`（`model\` 为 `Esmerubphire/FeiyuVoice-CosyVoice3`，`CosyVoice\` 为上游 commit `074ca6dc...` 且保持干净；上游代码不修改，所有调优通过 `feiyu_cosy_server.py` 运行时 monkey-patch/包装注入）。独立 venv 为 `feiyu_cosyvoice\.venv\Scripts\python.exe`（Python 3.11 + CUDA 版 PyTorch，RTX 4080 实测显存约 3.3 GiB allocated / 4.9 GiB device used）。服务启动时可能需约 11 秒加载与短句预热，状态通过 `/health` 的 `ready`/`loading` 暴露，加载期间 `/health` 仍立即响应；空闲默认 30 分钟自动退出释放显存。`auto` 模式不会拉起旧 ONNX 进程，也不会重复拉起第二个 GPU 服务（端口独占 + `.balatro_runtime\feiyu_cosy_server.lock` 文件锁）。手动启停与健康检查见 4.5 节。
- **旧「蓝色大肥鱼」ONNX 模型（仅显式 `BALATRO_TTS_ENGINE=onnx` 兼容，CC BY-NC 4.0 非商用）**：模型来自 HuggingFace `yxengram/digitallife-dafeiyu-voice`（MeloTTS 中文音色，44.1kHz，FP32 ONNX），默认放在仓库外 `%LOCALAPPDATA%\BalatroBot\models\digitallife-dafeiyu-voice\`（可用 `BALATRO_TTS_MODEL_DIR` 覆盖）；包含 `model.onnx`、`tokens.txt`、`lexicon.txt`、`phone.fst`、`date.fst`、`number.fst`、`LICENSE_DATA.md`、`NOTICE.md` 与 `DaFeiYuVoice.json`。许可证为 **CC BY-NC 4.0：仅限非商业使用**；商业用途需另行取得素材权利人许可。ONNX 已移出 `auto`，如仍需旧引擎可显式指定兼容别名 `dafeiyu`/`local`/`onnx`。安装与下载命令：

  ```powershell
  .\.venv\Scripts\python.exe -m pip install -e ".[local-tts]"
  .\.venv\Scripts\python.exe tts_local.py --download
  .\.venv\Scripts\python.exe tts_local.py --verify
  ```

  也可用 `--bench` / `--sample`；`--sample` 将试听 `.wav` 写到 `%LOCALAPPDATA%\BalatroBot\samples\`。推理严格遵循 `NOTICE.md`：`vits` 使用 `model.onnx`/`lexicon.txt`/`tokens.txt`，`rule_fsts` 顺序 `phone.fst,date.fst,number.fst`，`provider="cpu"`、`sid=0`；默认线程 `min(6, CPU 核数)`（`BALATRO_LOCAL_TTS_THREADS`）、语速 `1.15`（`BALATRO_LOCAL_TTS_SPEED`）。
- **Feiyu HTTP / Fish Audio 免费「蓝色大肥鱼」备选**：配置 `BALATRO_FEIYU_API_URL`（如 `http://127.0.0.1:9880`）可走可选 `FeiyuHttpBackend`：`POST /v1/speech`（202）→ 轮询 `GET /v1/jobs/{id}` → `GET /v1/jobs/{id}/audio`，持久化 `httpx.Client(trust_env=False)`，WAV 用标准库 `wave` 解析 16-bit PCM，支持 `BALATRO_FEIYU_API_KEY`、`BALATRO_FEIYU_VOICE`（默认 `feiyu`）、`BALATRO_FEIYU_STYLE`（默认 `cute`）与取消检查。在本地 CosyVoice 不可用/失败后才会按顺序尝试；Fish Audio 仍使用免费 `s3-pro-free` 模型与原有环境变量，`auto` 模式失败后回退 SAPI；显式 `fish` 保留失败回退 `edge-tts` 的历史兼容路径。
- **防积压 / token 生命周期 / 播报策略 / 静音 / 关闭**：待播槽只保留最新 1 条文本；`speak` 递增 `_request_seq`，静音/关闭递增 `_stop_seq`。默认同步A（`BALATRO_TTS_INTERRUPT=False`）：当前句自然播完后，合成线程才取此刻最新 `_pending_job` 合成并播放，期间积压旧句全部 `superseded` 跳过；单槽流式后端（CosyVoice/支持 `synthesize_stream` 的后端）在当前句完整播完前绝不提前发起下一句 `/stream`，因此不会触发服务端 preempt 截断当前句；非流式后端保留无缝预合成。同步B（设 `BALATRO_TTS_INTERRUPT=1`/`true`）：新句到达立即停止当前播放并让旧合成/预合成任务失效（`superseded`）；CosyVoice 流式路径会置位 `stream_stop_event`（后台 watcher 立即 `POST /cancel`，同时新 `/stream` 请求在服务端抢占旧 GPU 任务），播放线程立刻 `abort()` waveOut，并在 <100 ms 内释放 GPU 锁开始新请求合成；旧 ONNX 在分句间隙检查取消。切换同步模式会即时更新队列清理策略（非打断模式下任何尚未开播的旧待播项都会被最新请求顶掉，不会按 FIFO 播旧句）。每条 token 的结束原因为 `completed` / `error` / `superseded` / `stopped`；每句开声/结束向 stderr 输出一行结构化诊断：`[thought_tts] engine=... chars=... clauses=... ttfa=...ms synth_total=...ms status=... ttfa_ms=... total_ms=...`。静音或关闭会立即作废当前与待播 token、停止 waveOut/MCI、取消旧流并清理临时文件；任何网络或播放异常只写 stderr，不影响气泡文字显示或 MCP 返回。

### 4.5 本地流式 CosyVoice3 服务（默认语音引擎）

- **架构与文件边界**：`feiyu_cosy_server.py` 在根目录纳入版本管理；模型与独立 Python 3.11/CUDA 环境放在已 `.gitignore` 的 `feiyu_cosyvoice\`（`model\` = `Esmerubphire/FeiyuVoice-CosyVoice3` revision `f37e9d1dda26e8b45b4e9f1b4c347c0a07b797e2`，`CosyVoice\` 上游 commit `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc` 保持干净）。服务通过运行时 hook 注入 CPU-only ONNX 前端、`soundfile` 替代 `torchaudio.load`、TF32、FP32 LLM/Flow/HiFT、`add_zero_shot_spk` 预缓存音色、Flow 6 步、事件唤醒与每次请求重置/细化 hop 调度、有状态 WSOLA 1.1x；不修改上游文件。模型与独立环境需要按 Stage A 步骤预先准备（主项目 `pyproject.toml` 不依赖 torch/CosyVoice）。
- **HTTP 契约（stdlib `ThreadingHTTPServer`，HTTP/1.1 chunked）**：
  - `GET /health`：加载期间也立即返回 200；`{"ok":true,"ready":false,"loading":true,"style":"cute","speed":1.1,"sample_rate":24000,"pid":...,"vram_mib":0}`，就绪后 `ready:true, loading:false` 且 `vram_mib` 约为实测分配显存；失败时 `ok:false` 并附 `error`。
  - `POST /stream`：JSON `{"text":"...","style":"cute","speed":1.1,"request_id":"可选"}`；响应 `Content-Type: audio/pcm; rate=24000; channels=1; format=s16le`、`X-Sample-Rate: 24000`、`Transfer-Encoding: chunked`、`Connection: close`，每个 PCM 块立即 flush。服务端按配置固定音色，请求的 `style` 必须与服务端一致。
  - `POST /cancel`：JSON 可带 `{"request_id":"..."}`；立即中止当前活跃流并返回 `{"ok":true,"cancelled":true/false}`。
  - `POST /shutdown`：返回 `{"ok":true,"shutting_down":true}` 后优雅退出，释放模型与显存。
- **抢占与取消**：新 `/stream` 到达会先置位旧请求 `abort_event`，再等待 GPU 锁；旧请求在 LLM token 循环、等待条件、Flow 每个扩散步（`forward_estimator` hook）、Flow/HiFT 调用前及 WSOLA/PCM 循环检查取消，单步 flow/hift 最长约数十毫秒，因此旧锁可在 <100 ms 内释放；客户端断开/写失败、`/cancel` 同样置位 abort。错误或抢占不会向旧流写入错误文本，旧客户端只会提前收到流结束。
- **调优结论与样本**：Stage B 在 3 条基准文本 ×3 次试验（RTX 4080，cute，WSOLA 1.1x）对比：
  - `16→25→50→100`：全部试验 0 ms underrun，但 stretched TTFA 中位约 `848 / 886 / 861 ms`，高于 800 ms 目标；
  - `18→25→50→100`：TTFA 中位约 `773 / 780 / 767 ms`，但只检查首块公式边缘时 `c1→c2` 余量过紧，严格 WSOLA 播放仿真在某次试验出现约 `67.1 ms` 欠载；
  - **最终采用 `18→25→37→50→100`**：`prompt_token_pad=4`、首块 22 tokens，TTFA 中位 `723.6 / 745.0 / 741.4 ms`，RTF `0.472 / 0.443 / 0.451`，全部试验 0 ms 欠载；`feiyu_cosyvoice\samples\cute_fast_1..3.wav` 已按该最终调度重新生成。
- **自动拉起与复用**：`CosyVoiceLocalBackend.warmup()` 先探测 `/health`，已有就绪服务直接复用（健康实例约数毫秒）；无服务且本地资产完整时以 `CREATE_NO_WINDOW` 拉起服务并把 stdout/stderr 写入 `.balatro_runtime\feiyu_cosy_server.log`（超过 512 KiB 启动前截断，失败回退 `DEVNULL`），轮询等待 `ready:true`。服务端使用端口独占绑定 + `.balatro_runtime\feiyu_cosy_server.lock` 文件锁避免并发拉起多个约 3.3 GiB GPU 进程；显式 `BALATRO_COSY_LOCK_PATH` 不可写时自动回退到可写运行时锁并记录日志。子进程会注入工作区可写的 `TEMP`/`TMP`、`TORCH_HOME`/`TORCHINDUCTOR_CACHE_DIR`、`HF_HOME`/`HUGGINGFACE_HUB_CACHE`/`MODELSCOPE_CACHE`（`.balatro_runtime/tmp` 与 `.balatro_runtime/cache`）；空闲 `BALATRO_COSY_IDLE_MINUTES`（默认 30）分钟自动退出。客户端请求统一 `httpx.Client(trust_env=False)`。
- **DSH Low-Integrity 运行时目录**：DSH 以 Windows Low Integrity（`S-1-16-4096`）启动 MCP、悬浮框及其子进程，工作区可写（带 Low Mandatory Label）而 `%LOCALAPPDATA%\BalatroBot` 与 `%LOCALAPPDATA%\Temp` 不可写。`balatro_runtime.resolve_runtime_dir()` 统一优先使用 `<repo>/.balatro_runtime`（实际创建目录并写探针文件探测可写，附 `tmp/` 与 `cache/` 子目录），不可写时依次回退 `%LOCALAPPDATA%\BalatroBot`、`<tempdir>\BalatroBot`；`thought_overlay.log`、`feiyu_cosy_server.log`、`feiyu_cosy_server.lock` 与 `thought_overlay_state.json` 均落在该目录。`thought_overlay.py` 启动最早阶段把自身 stderr 重定向到 `.balatro_runtime/thought_overlay.log` 并记录启动/引擎/TTFA 日志；`SapiFallbackBackend` 把 COM `gen_py` 与临时 WAV 指向 `<runtime_dir>/tmp`。
- **Low-Integrity 默认环境实测**：不覆写任何环境变量，默认 `ThoughtTTS(TTSSettings.from_env())` 自动识别 `engine=cosyvoice`，约 15 s 自动拉起服务并写入 `.balatro_runtime/feiyu_cosy_server.{log,lock}`，`/health` 返回 `ready:true`（cute、1.1x、显存约 3315 MiB）；真实 `WinMMWaveOutPlayer.play_stream()` 播放测试句时 `waveOutOpen` 返回 0、39 次 `waveOutWrite` 全部返回 0（累计 172800 字节 / 3600 ms），`thought_tts` 日志 `ttfa=875ms`、`total_ms=4547ms`、状态 `completed`，验证后服务保持常驻。
- **流式播放尾部杂音修复**：HTTP 客户端 `iter_bytes(chunk_size=None)` 在真实网络读取中可能返回奇数长度 chunk（例如 57337/29703 字节），旧版 `WinMMWaveOutPlayer.enqueue()` 按 chunk 独立截断奇数字节且未保留 1 字节 carry，导致后续 16-bit PCM 高低字节错位并产生全幅度白噪；现已在 `CosyVoiceLocalBackend.synthesize_stream()` 与 `WinMMWaveOutPlayer.play_stream()` 双层跨 chunk 帧对齐，并在 `WinMMWaveOutPlayer` 尾部追加 40ms 零值安全垫、严格等待所有已提交 `WAVEHDR` 收到 `WHDR_DONE` 后再 Unprepare 释放缓冲；WSOLA 末尾改为 20ms 半余弦淡出并限制 `final_target` 不越界。修复后实测 2 句牌局台词（原始 HTTP 分片含 4 个奇数分片）后端输出全为偶数帧、WinMM 实际写入字节与对齐 PCM + 1920 字节尾垫逐字节一致、`waveOutOpen`/全部 `waveOutWrite` 返回 0，完整流式 WAV 保存在 `feiyu_cosyvoice\samples\cute_clean_test*.wav`。
- **手动启停与联调**（在项目根目录 PowerShell）：

  ```powershell
  # 手动前台启动（也可省略环境变量使用默认 127.0.0.1:18923 / cute / 1.1x / flow 6 / idle 30）
  .\feiyu_cosyvoice\.venv\Scripts\python.exe .\feiyu_cosy_server.py

  # 健康检查（加载期间也应立即返回 ready:false/loading:true）
  Invoke-RestMethod -Uri "http://127.0.0.1:18923/health" | ConvertTo-Json -Compress

  # 流式试听：必须 trust_env=False，否则系统代理可能劫持 localhost
  @'
  import httpx, wave
  with httpx.Client(trust_env=False, timeout=60.0) as client:
      with client.stream("POST", "http://127.0.0.1:18923/stream",
                         json={"text": "先打小盲，留红桃听同花。", "style": "cute", "speed": 1.1}) as r:
          r.raise_for_status()
          pcm = b"".join(r.iter_bytes(chunk_size=None))
  with wave.open("cosy_test.wav", "wb") as wav:
      wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000); wav.writeframes(pcm)
  '@ | .\.venv\Scripts\python.exe -

  # 取消当前流 / 优雅关闭服务
  Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:18923/cancel" -ContentType "application/json" -Body '{}'
  Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:18923/shutdown" -ContentType "application/json" -Body '{}'
  ```

  服务还支持 `--host`/`--port`/`--style`/`--speed`/`--flow-steps`/`--idle-minutes`/`--hop-schedule` 与 `--model-dir`/`--cosyvoice-repo`；`BALATRO_COSY_MODEL_DIR`、`BALATRO_COSY_REPO_DIR`、`BALATRO_COSY_LOCK_PATH` 等高级变量见环境变量补充说明。服务端日志为 `[feiyu_cosy_server] ...`（加载、请求 `ttfa_ms`/`total_ms`、抢占 `preempt_to_gpu_ms`/`old_released_ms`），客户端日志为 `[thought_tts] engine=cosyvoice ... ttfa=...ms ... ttfa_ms=... total_ms=...`。

## 5. 10 个 MCP 工具速查

### 5.1 通用约定与返回格式

- `indices`、`order`、`target_index`、`card_indices` 中的元素都是整数（不能是字符串或浮点数），全部 **0-based**，直接对应当前返回列表中的位置；不需要加 1。
- 除 `start_run` 的参数会在读取状态前先校验外，每次写操作先读取最新 `gamestate` 并在本地校验；成功时返回新 `state`。购买、出售或使用后列表会变化，下一次操作应以最新 `get_state`/上次返回的 `state` 为准。
- **`thought` 思考参数（7 个动作工具）**：`select_blind`、`play_cards`、`discard_cards`、`reorder_jokers`、`reorder_hand`、`shop_action`、`start_run` 的签名末尾都有 `thought: str = ""`，schema 描述要求具体小丑/消耗牌/优惠券/补充包/Boss 牌名必须直接使用状态里的官方中文 `zh_name`（如 `未断选票`、`哑剧演员`、`驾驶执照`、`黑龟豆`、`乌合之众`、`神秘生物`、`靛紫之杯`），严禁念英文牌名或自创外号（吊挂/拟态/DL/神偷/乌龟豆/鱼老板等）；仍允许阿拉伯数字（如 `300分`、`10和4`、`25块`、`底注10`）和非具体牌名的通用英文词（如 `Boss`、`Ante`、`Tag`、`Reroll`、`Steel`、`Glass`、`DNA`、`Buff`、`Debuff`、`J/Q/K/A`），无需硬翻通用词或把数字全写汉字；仍严禁牌面代码（`D_Q/S_T/C_A/j_xxx`）、长算式堆砌（`+80+55`）或精确零头算账，可直接说“几张杂牌/红桃同花/凑齐了大概四千分”。成就 Agent 每次调用这 7 个工具都必须传，且要说人话、适合直接朗读（详见 `ACHIEVEMENT_PROMPT.md` 第零条第 7 点）；为向后兼容，schema 层默认空字符串，空值或纯空白不写日志。写入发生在本地参数/阶段校验通过之后、发送写 RPC 之前；被拦截的调用不会留下日志。记录字段为 `ts`（本地 `HH:MM:SS`）、`ante`、`round`、`action`、`thought`；`shop_action` 的 `action` 细分为 `shop:buy` / `shop:sell` / `shop:use` / `shop:reroll` / `shop:next_round`。`thought` 不会发给 BalatroBot，也不影响返回信封；日志写入失败只向 stderr 打印提示，动作仍继续。`get_state`、`save_run_note`、`read_run_notes` 没有 `thought` 参数。
- 业务层统一返回：

```json
{"ok": true, "state": {"state": "SHOP", "money": 22, "...": "..."}}
```

  失败时：

```json
{"ok": false, "error": {"code": "NOT_ALLOWED", "message": "Boss 盲注不能跳过，请选择 play", "hint": "仅在存在时出现"}}
```

  工具不会向客户端抛出堆栈。`save_run_note` / `read_run_notes` 的成功结构见下表，不使用 `state`。常见 `error.code`：`BAD_REQUEST`、`INVALID_STATE`、`NOT_ALLOWED`、`RPC_UNAVAILABLE`、`RPC_TIMEOUT`、`RPC_PROTOCOL_ERROR`、`RPC_INVALID_RESPONSE`、`UPSTREAM_INCOMPATIBLE`、`INVALID_NOTE`、`MEMORY_CORRUPT`、`MEMORY_READ_ERROR`、`MEMORY_WRITE_ERROR`、`INTERNAL_ERROR`。
- 不满足 MCP 输入 schema 的请求（例如 `action` 不在枚举中、应传整数却传字符串）会在进入工具前被 FastMCP 的严格参数校验拒绝，不会发送任何写 RPC；这不属于上面的业务错误信封。

### 5.2 `get_state` 的 `StateView`

`get_state()` 不接受参数，只读，返回精简的 `StateView`（值为 `None` 的字段会省略，空列表仍保留）：

| 字段 | 含义 |
| --- | --- |
| `state` | 当前阶段，如 `BLIND_SELECT`、`SELECTING_HAND`、`ROUND_EVAL`、`SHOP`、`SMODS_BOOSTER_OPENED`、`GAME_OVER`。 |
| `round_num`、`ante_num`、`money`、`deck`、`stake`、`won` | 回合号、底注号、金钱、牌组、赌注、是否已获胜；`GAME_OVER` 时若当前分数低于目标分且底注 ≤8，会兜底输出 `won: false`，避免战败误报获胜。 |
| `deck_size` | 当前牌堆张数，取自 `raw.cards.count`（BalatroBot 的 `cards` 只统计尚未摸到的牌，不含手牌与弃牌区）；`raw.cards` 不存在时省略。 |
| `deck_summary` | 仅当 `state` 为 `SELECTING_HAND` / `SHOP` / `SMODS_BOOSTER_OPENED` 且 `raw.cards` 返回牌堆明细时输出：`suits`（`S`/`H`/`C`/`D` 剩余张数）、`wild`、`aces`、`faces`（J/Q/K 总数）、`top_ranks`（数量最多的前 3 个点数）、`ranks`（全点数分布，用于精准算听牌/成牌概率）及仅在非零时出现的 `special`（如 `glass`、`steel`、`red_seal`）。它只统计剩余牌堆，不混入当前手牌（包括翻面手牌）。`raw.cards.cards` 为空/缺失时优雅省略，`deck_size` 仍按 `raw.cards.count` 输出。 |
| `best_plays` | 仅 `SELECTING_HAND` 输出，最多 4 个精简候选：`{"indices":[...], "hand":"Flush", "est":1420, "clears":true, "calc":"117C×12M→等离子"}`，必要时附极短 `note`（如使用玻璃牌、The Psychic 不足 5 张时 `est: 0`、`传 move_first=i 放最左估分可达 ~...` 直出提示、`先 reorder_jokers(order=[...]) 估分可达 ~...` 动态换位提示或 Boss 约束说明）。支持等离子牌组、小丑版本、中英文成长小丑、`Ice Cream`/`Popcorn`/`Ramen` 等衰减型小丑、高频确定性小丑（含 `Four Fingers`/`Shortcut`/`Smeared`/`Ancient`/`Idol`/`Card Sharp`/`Pareidolia`/`Raised Fist`、**`Vampire` 剥离增强、`Ceremonial Dagger`、`Triboulet`、`Flower Pot`、`Seeing Double`、`Supernova`、动态当前 X 倍率及红蜡封留手重触发** 等）、重触发/复制及常见 Boss 约束（含强制选中牌与 The Eye/The Mouth/The Flint）；`calc` 为极简筹码×倍率算式（Boss 规则判 0 分时省略）。**公平模式**：只枚举正面朝上的手牌，绝不读取或计入 `face_down: true` 暗牌的点数、花色、Steel/Glass/蜡封等属性；暗面小丑也不提供任何筹码/倍率，且存在翻面小丑时不做 `Blueprint`/`Brainstorm` 换位推断。全为暗牌时 `best_plays: []`，不报错。`est` 是保守估算分，不是精确承诺；排序优先能一击过关且消耗玻璃/高价值牌更少，其次按估算分降序；同一牌型通常保留最优 1 条，若该最优含玻璃牌且同牌型存在不消耗玻璃的安全版（`clears=true` 或估分 ≥ 最优 50%），会额外保留该无玻璃版（总候选仍 ≤4），稳过时无玻璃版排前。 |
| `eval_unmodeled` | 仅 `SELECTING_HAND` 且存在未建模的计分相关小丑时输出名称列表；跳过 debuff 与暗面小丑（绝不泄露暗面身份）。当前仅刻意保留三项随机/复杂计分小丑：`Misprint`（随机倍率）、`Bloodstone`（1/2 概率 ×倍率）、`Loyalty Card`（倒计时状态与出牌前置耦合）；其余有确定性当前数值/规则的小丑已建模。字段省略即代表场上确定性计分小丑已完整建模，可直接信赖 `best_plays` 的 `est`/`calc` 与 `draw_hints` 的概率。 |
| `draw_hints` | 仅 `SELECTING_HAND`、仍有弃牌次数、`raw.cards.cards` 非空且 `best_plays` 中没有任何 `clears: true` 时输出，最多 3 条：`{"discard":[...], "target":"Flush(H)", "outs":"红桃×9张", "hit_pct":66, "est_if_hit":312}`。基于公开牌堆聚合分布用 `math.comb` 精确超几何概率计算，支持追同花（`Four Fingers`/`Smeared`）、追顺子（两头顺/`Four Fingers`/`Shortcut`）、追葫芦/三条/四条，以及明牌单对追三条；**新增后期路线：留手倍率引擎（Steel/红蜡封钢铁、Baron 的 K、Shoot the Moon 的 Q、Photograph/Card Sharp/高等级 Pair）保留核心留手牌 + 单张人头牌（K/Q/J）或最高收益单牌弃杂牌追对；已有对子/高牌时弃非核心杂牌精确计算摸到 Steel / Baron K / Shoot Q 的概率与命中后留手得分；五条与同花五条追牌（支持 3–4 张同点数/同花色同点数与改牌构筑）；`999+33` 低分葫芦不再屏蔽更高期望候选，所有候选统一要求 `est_if_hit > current_best_est` 且 `hit_pct ≥ 15%` 后按期望竞争（单次耗时 <5ms，既有对子快照保持 <1ms 均摊）**；已适配蔚蓝之铃 `highlighted: true` 强制选中牌（不当作保留骨架牌，并必然计入弃牌与抽牌数），暗牌身份绝不读取。 |
| `power_hint` | 仅 `SHOP` / `BLIND_SELECT` 且场上无翻面暗牌小丑时输出：`{"hand":"Pair", "level":3, "est":806, "calc":"62C×13M", "vs_boss":3000, "hands_est":4}`；参考主牌型优先等级最高、平手按历史 `played` 最高，若全 1 级则选历史 `played` 最高，均无则默认 `Flush`；用 5 张常规基准牌 + 当前明面小丑/金币/牌组（含 Plasma）估算常规单手分，`hands_est` 为预计击败 `vs_boss` 的手数；若有未建模小丑则附 `unmodeled`。 |
| `current_blind`、`blind_target` | 当前/正在选择的盲注（`small` / `big` / `boss`）及其目标分；`ROUND_EVAL` 时指向刚击败的盲注。 |
| `current_score`、`hands_left`、`discards_left`、`reroll_cost` | 当前盲注已得分、剩余出牌/弃牌次数、当前重掷费用。 |
| `joker_limit`、`consumable_limit` | 小丑牌与消耗牌的槽位上限，用来判断还能否购买。 |
| `hand`、`jokers`、`consumables`、`pack` | 当前手牌、持有的小丑牌/消耗牌、开包阶段的选项。每项的 `i` 是其对应列表的 0-based 索引；`jokers` / `consumables` / `pack` 每项额外透出游戏官方简体中文名 `zh_name`（由 key 查 `balatro_zh_names.KEY_TO_ZH_NAME`，未知时省略），`pack` 仅在 `SMODS_BOOSTER_OPENED` 非空。翻面牌额外带 `face_down: true`（见下方脱敏规则）；手牌被蔚蓝之铃（Cerulean Bell）等强制选中时带 `highlighted: true`。 |
| `shop` | 统一商店候选列表：**卡牌 → 优惠券 → 卡包**，每项带 `kind`（`card` / `voucher` / `pack`）、`price`、`key`、`name`、官方中文 `zh_name` 等；只用于 `buy` 的 `target_index`。 |
| `blinds` | 始终包含 `small` / `big` / `boss` 三个键；每项有 `name`、官方中文 `zh_name`、`status`、`score`、`effect`、`tag_name`、`tag_zh_name`、`tag_effect`。Boss 的名称与效果描述在这里。 |
| `hand_levels` | 已升级牌型（等级 > 1）的等级；未列出的牌型为 1 级。 |
| `hand_stats` | 可选字典；收录已升级、本回合用过、Boss 为 The Ox/The Eye/The Mouth 时的相关牌型，以及 `SHOP` / `SMODS_BOOSTER_OPENED` 阶段历史 `played > 0` 的常用牌型，每项含 `level`、`chips`、`mult`（当前精确底分）、`played`（历史次数）与 `played_this_round`。 |
| `used_vouchers` | 已使用的优惠券 key 列表（按字母排序）；没有时省略。 |
| `active_tags` | 当前待触发的 Skip Tag 列表（`name`、可选 `effect`）；没有时省略。 |
| `alerts` | 可选的单行提醒列表；没有提醒时省略。保留小丑站位（`+Mult` 在左、`×Mult` 在右；Blueprint 别放最右；Ceremonial Dagger 右侧不留小丑）、持有或商店出现棒球卡时的当前罕见小丑数量、进入 Boss 盲注前的名称与效果、SHOP 且 `money > 45` 的资金提醒。新增：`SELECTING_HAND` 遇 Boss 时把当前 Boss 硬限制置顶（如 The Psychic 必须出 5 张、The Eye 不能重复牌型、The Needle 只剩 1 手、花色/人头牌削弱等；`BLIND_SELECT` 才保留旧的 Boss 预告）；**Verdant Leaf 强提醒**：`SHOP`/`BLIND_SELECT` 警告切勿提前卖小丑、需在 `SELECTING_HAND` 当场卖 1 张非核心小丑并保留/购买垫子小丑；`SELECTING_HAND` 手牌仍 `debuff: true` 时置顶“立即 `shop_action(sell)`”，已解除后不再误报；手牌被高亮/强制选中时提示对应索引与“出牌或弃牌都会强制带入”；`SHOP` 且 `ante_num <= 6`、`money < 25` 的满额利息纪律提醒；`SHOP` 且 `ante_num >= 4` 且没有已知 `×Mult` 小丑时的乘区短板预警（等离子牌组单独适配：前中期不强求三乘区，高底注或高目标分压力时提示单侧极致爆发）；`BLIND_SELECT` 时小丑槽已满且当前盲注带 Buffoon/Top-up 等小丑标签的满槽跳过预警；持有 Hanging Chad / Photograph 等首张重触发小丑且手牌有玻璃牌、版本牌或红蜡封/人头牌时提示用 `reorder_hand` 或 `play_cards(..., move_first=...)`。**公平模式**：存在翻面手牌/小丑时追加一条“公平模式: 当前含 N 张背面朝上暗牌，已按公平规则隐藏属性，估分仅基于明牌”；同时完全跳过小丑站位、棒球卡计数、缺 `×Mult` 与小丑/手牌站位类可能泄露暗牌身份的提醒（Boss、经济等公开提醒保留）。行动前优先处理。 |

手牌项包含 `i`、`key`、`rank`、`suit`、`enhancement`、`edition`、`seal`、`debuff` 等；小丑牌/消耗牌包含 `i`、`key`、`name`、官方中文 `zh_name`、`effect`、`sell` 等。小丑牌项目还会输出 `rarity`（`Common` / `Uncommon` / `Rare` / `Legendary`，来自 `joker_data.JOKER_RARITIES`）；普通扑克牌、消耗牌、优惠券等非小丑牌不输出 `rarity`。`thought` 中的具体牌名必须使用这里的 `zh_name` 官方中文译名。

**翻面脱敏（公平模式）**：上游 BalatroBot 已通过卡牌 `state.hidden: true` 导出 `facing == "back"`（手牌、小丑、消耗牌、牌堆等所有 `extract_area` 区域统一使用该字段）。`models.py` 在构造 `StateView` 前即按入口脱敏，而不是等客户端隐藏：翻面手牌只保留 `i` 与 `face_down: true`，`rank`/`suit` 均为 `?`，不输出 `key`、`name`、`enhancement`、`edition`、`seal`、`debuff`、`effect`、`rarity`、`sell` 等任何身份字段；翻面小丑只保留 `i`、`name: "Face-down Joker"`、`face_down: true`，同样不输出 `key`、`rarity`、`edition`、`effect`、`sell` 等。正面朝上的卡牌不新增 `face_down` 字段，行为与之前完全一致。`hand_eval.py` 也会在 `parse_card`/`_parse_joker` 入口再次拒绝暗牌，因此估分、候选排序、留手 Steel 与 `alerts` 均不会从暗牌身份或数值获利。

### 5.3 工具一览

| 工具 | 参数 | 行为与限制 |
| --- | --- | --- |
| `get_state()` | 无 | 只读；返回 `{ok: true, state: StateView}`。 |
| `select_blind(action, thought="")` | `action`: `"play"` 或 `"skip"`；`thought`: `str` | 仅 `BLIND_SELECT`。`play`→RPC `select`，进入选牌；`skip`→RPC `skip`，仅可在非 Boss 盲注使用，成功后会跳过当前盲注并继续留在 `BLIND_SELECT`。Boss 跳过返回 `NOT_ALLOWED`。日志 action 为 `select_blind`。 |
| `play_cards(indices, thought="", move_first=None)` | `indices`: `list[int]`，当前手牌的 1–5 张；`thought`: `str`；`move_first`: 可选非 bool 整数 | 仅 `SELECTING_HAND`；不能为空、重复或越界。`move_first` 必须是 `indices` 中的一张：若它不在打出牌的最左侧，会先把该牌移到手牌最左（RPC `rearrange {"hand": new_order}`）并把 `indices` 映射为新索引后再 RPC `play {"cards": mapped}`；已在最左时跳过多余重排。返回新状态（可能仍是 `SELECTING_HAND`，或进入 `ROUND_EVAL` / `GAME_OVER`）。日志 action 为 `play_cards`。 |
| `discard_cards(indices, thought="")` | `indices`: `list[int]`，当前手牌的 1–5 张；`thought`: `str` | 仅 `SELECTING_HAND`，且 `discards_left > 0`；→RPC `discard {"cards": indices}`，返回补牌后的新状态。日志 action 为 `discard_cards`。 |
| `reorder_jokers(order, thought="")` | `order`: `list[int]`，完整排列；`thought`: `str` | 允许 `SELECTING_HAND`、`SHOP`、`SMODS_BOOSTER_OPENED`；没有小丑牌时返回 `NOT_ALLOWED`。`order` 必须恰为 `0..len(jokers)-1` 的完整排列，表示新顺序对应的旧索引，例如 `[1, 0]` 交换前两张。→RPC `rearrange {"jokers": order}`。日志 action 为 `reorder_jokers`。 |
| `reorder_hand(order, thought="")` | `order`: `list[int]`，完整排列；`thought`: `str` | 仅允许 `SELECTING_HAND`、`SMODS_BOOSTER_OPENED`；其他阶段返回 `INVALID_STATE`，没有手牌时返回 `NOT_ALLOWED`。`order` 必须恰为 `0..len(hand)-1` 的完整排列，表示新位置对应的旧 0-based 索引（例如 `[1, 0]` 交换前两张）；非法排列返回 `BAD_REQUEST` 且不发写 RPC。→RPC `rearrange {"hand": order}`。日志 action 为 `reorder_hand`。 |
| `shop_action(action, target_index=None, card_indices=None, thought="")` | `action`: `"buy"` / `"sell"` / `"reroll"` / `"use"` / `"next_round"`；其余两个参数的索引规则见 5.4；`thought`: `str` | 商店交易、消耗牌/开包选项与牌局推进；各 action 的阶段、索引和 RPC 映射见下方。日志 action 为 `shop:<action>`；仅在校验通过后、发送写 RPC 前记录。 |
| `save_run_note(note)` | `note`: `str` | 去掉首尾空白后必须非空且 ≤ 4000 字符；追加一条 `{"created_at": "<UTC ISO8601 Z>", "note": "..."}` 到 `memory.json`。成功：`{"ok": true, "count": N, "note": {"created_at": "...", "note": "..."}}`。 |
| `read_run_notes()` | 无 | 读取全部笔记。文件不存在时成功返回 `{"ok": true, "count": 0, "notes": []}`；文件损坏返回 `ok: false`、`code: "MEMORY_CORRUPT"`，且不会覆盖原文件。成功：`{"ok": true, "count": N, "notes": [...]}`。 |
| `start_run(deck="RED", stake="WHITE", seed=None, force=False, thought="")` | `deck`/`stake`: 枚举字符串；`seed`: 可选非空、非纯空白字符串；`force`: `bool`；`thought`: `str` | `MENU` → RPC `start`；`GAME_OVER` 先 RPC `menu`，轮询确认进入 `MENU` 并等待约 0.5 秒后再 `start`。对局进行中 `force=False` 返回 `INVALID_STATE` 且零写 RPC；`force=True` 先 `menu` 再 `start`（主动弃局重开）。参数非法时在任何 RPC 之前返回 `BAD_REQUEST`；通过状态校验后、首次写 RPC 前记录 `start_run` 日志。详见 5.5。 |

### 5.4 `shop_action` 的索引与阶段映射

签名：`shop_action(action, target_index=None, card_indices=None, thought="")`。`target_index` 必须为整数或省略，`card_indices` 必须为整数列表或省略（传 `[]` 也会被拒绝）。`thought` 不参与 RPC 参数，仅在合法写操作前记录为 `shop:<action>` 日志。下表里的“禁止”表示传入非 `None` 值会返回 `BAD_REQUEST`，不会发出写 RPC。

| `action` | 允许阶段 | `target_index` 的含义 | `card_indices` 的含义 | 对应 RPC |
| --- | --- | --- | --- | --- |
| `buy` | `SHOP` | `state.shop` 的统一 0-based 索引：**card → voucher → pack** | 禁止 | `buy {"card": 原始索引}`、`buy {"voucher": 原始索引}` 或 `buy {"pack": 原始索引}` |
| `sell` | `SELECTING_HAND`、`SHOP` | 合并 0-based 索引：**先全部 `jokers`，再全部 `consumables`** | 禁止 | 若 `target_index < len(jokers)`：`sell {"joker": target_index}`；否则 `sell {"consumable": target_index - len(jokers)}`。Verdant Leaf 下卖小丑且 `sell` 返回手牌仍全员 `debuff: true` 时会短轮询 `gamestate` settle 后再返回 |
| `reroll` | `SHOP` | 禁止 | 禁止 | `reroll`（无参数） |
| `use`（开包阶段） | `SMODS_BOOSTER_OPENED` | `state.pack` 选项的 0-based 索引 | 可选；1–5 个当前 `hand` 的 0-based 索引，映射为 RPC `targets` | `pack {"card": target_index}`；若传 `card_indices` 则附加 `"targets": card_indices` |
| `use`（使用消耗牌） | `SELECTING_HAND`、`SHOP` | `state.consumables` 的 0-based 索引 | 可选；需要目标手牌的消耗牌必须传，且只能在 `SELECTING_HAND` 阶段传；不需要目标时省略 | `use {"consumable": target_index}`；若传 `card_indices` 则附加 `"cards": card_indices` |
| `next_round` | `SHOP` → `next_round`；`ROUND_EVAL` → `cash_out`；`SMODS_BOOSTER_OPENED` → `pack {"skip": true}` | 禁止 | 禁止 | 按左侧阶段映射；没有独立的“next_round”RPC 用于结算或开包 |

要点：

- **`buy`：**`target_index` 始终按 `StateView.shop`（即 `shop_offers(raw)` 的结果）计数，不是原始 `cards`、`vouchers` 或 `packs` 子列表的索引。Mock 第一次从首轮结算进入 `SHOP` 时（`seed=0`），`shop` 是 `0..5`：`0 card j_abstract`、`1 card j_scholar`、`2 card c_strength`、`3 voucher v_overstock`、`4 pack p_arcana`、`5 pack p_spectral`。购买后列表会变化，请重新读 `state.shop`；别用过期索引。
- **`sell`：**目标按 `jokers + consumables` 的拼接顺序编号；例如有 2 张小丑牌时，卖第 1 张消耗牌用 `target_index=2`。开包阶段不能出售；卖出后索引会前移。若在 `SELECTING_HAND` 且当前 Boss 为 Verdant Leaf（或卖前手牌有 `debuff` 且当前是 boss）时卖出小丑，而 `sell` RPC 立即返回的手牌仍全部 `debuff: true`，服务会以默认 `0.8s` 超时、`0.05s` 间隔短轮询 `gamestate`，一旦手牌不再全员削弱立即返回，超时优雅返回最新状态；参数可通过 `create_server(sell_settle_timeout=..., sell_settle_poll_interval=...)` 注入以便测试。
- **`use`（消耗牌）：**在 `SELECTING_HAND`/`SHOP` 中，`target_index` 是 `state.consumables` 的下标。无目标消耗牌（如 Hermit）可省略 `card_indices`；需要手牌目标的牌（如 Magician、Strength）须在 `SELECTING_HAND` 阶段把目标手牌的 0-based 索引放进 `card_indices`。**在 `SHOP` 阶段传 `card_indices` 会返回 `INVALID_STATE`**，即使传了也不会发写 RPC。
- **`use`（开包阶段）：**在 `SMODS_BOOSTER_OPENED` 中，`shop_action("use", ...)` 不是使用已有消耗牌，而是选择 `state.pack` 里的选项：`target_index` 是 `state.pack` 的 0-based 索引；需要目标手牌时把 `card_indices` 传入（服务端转成 `targets`）。例如 Mock 的 Arcana Pack 里 Strength 选项可用 `target_index=1, card_indices=[0, 1]`。选择后可能仍在开包阶段，末次选择后回到 `SHOP`。
- **`next_round` 是三阶段复用动作：**`ROUND_EVAL` 阶段调用它会发送 `cash_out`（进入 `SHOP`）；`SHOP` 阶段调用它才发送 `next_round`（进入 `BLIND_SELECT`）；`SMODS_BOOSTER_OPENED` 阶段调用它会发送 `pack {"skip": true}` 跳过剩余开包选项。`SELECTING_HAND` / `BLIND_SELECT` 不能使用该 action——在选牌阶段用 `play_cards` 或 `discard_cards`，在选盲注阶段用 `select_blind`。
- 所有阶段/索引/重复项校验发生在发送写 RPC 之前；`buy`、`sell`、`reroll`、`use` 的 `target_index` 必须落在当时列表范围内。`next_round`、`reroll` 传任何 `target_index` 或 `card_indices` 都会被拒绝。

### 5.5 `start_run`：开新局、从 GAME_OVER 重开或主动弃局重开

签名：`start_run(deck="RED", stake="WHITE", seed=None, force=False, thought="")`。未指明时 `deck="RED"`、`stake="WHITE"`、`seed=None`、`force=False`、`thought=""`。`thought` 在全部参数与状态校验通过后、第一次写 RPC（`menu` 或 `start`）之前记录一次，action 为 `start_run`。

- **先校验参数，再读取状态。**`deck`/`stake`/`seed`（以及 `force`）在读取 `gamestate`、发送任何 RPC 之前校验完成；任何参数非法都会返回 `BAD_REQUEST`，不读状态、不写 RPC，也不会因为 `force=True` 而先弃局。
- 参数通过后才读取最新 `gamestate`：
  - `MENU`：直接 RPC `start`；无论 `force` 为 `False` 还是 `True` 都不会调用 `menu`。
  - `GAME_OVER`：先 RPC `menu` 回到主菜单，轮询确认进入 `MENU` 后，再等待约 0.5 秒并再次确认仍为 `MENU`，最后才发送 `start`。
  - `BLIND_SELECT`、`SELECTING_HAND`、`ROUND_EVAL`、`SHOP`、`SMODS_BOOSTER_OPENED` 等对局进行中的阶段：`force=False` 返回 `INVALID_STATE` 且**不发送任何写 RPC**，`hint` 会提示传 `force=True` 或先手动退出到主菜单；`force=True` 才会主动弃局：先 RPC `menu`，轮询并缓冲确认 `MENU`，再发送 `start`。
- **`menu` 后的轮询与超时：**每隔 0.05 秒读取 `gamestate`，最长等待 2 秒；进入 `MENU` 后再等待约 0.5 秒并再次确认仍为 `MENU`，才发送 `start`。如果轮询超时或缓冲后状态已变化，返回 `INVALID_STATE` 且**不发送** `start`。
- `force` 只决定是否绕过对局进行中的拦截，不会转发给 BalatroBot 的 `start` RPC；`start` 的参数始终只有 `deck`、`stake` 以及非 `None` 时的 `seed`。
- `deck` 只接受 BalatroBot v1.5.2 `start.lua` 的 15 个枚举值：`RED`、`BLUE`、`YELLOW`、`GREEN`、`BLACK`、`MAGIC`、`NEBULA`、`GHOST`、`ABANDONED`、`CHECKERED`、`ZODIAC`、`PAINTED`、`ANAGLYPH`、`PLASMA`、`ERRATIC`。
- `stake` 只接受 8 个枚举值：`WHITE`、`RED`、`GREEN`、`BLACK`、`BLUE`、`PURPLE`、`ORANGE`、`GOLD`。
- `seed` 省略或为 `null` 时不发送该字段，由游戏使用随机种子；非空字符串原样作为 `"seed"` 传给 RPC。**空字符串或纯空白字符串返回 `BAD_REQUEST`**（`hint` 提示省略 `seed` 或传 `None`），不会误开种子局，且不发送任何 RPC。服务端不推断更细的 seed 格式。类型不符合 schema（例如 `seed` 传整数、`force` 传字符串）由 FastMCP 严格校验在进入工具前拦截；非法 `deck`/`stake` 返回 `BAD_REQUEST`。
- 成功返回 `{ok: true, state: StateView}`；新局通常为 `BLIND_SELECT`、`round_num == 0`、`ante_num == 1`、`money == 4`、`current_blind == "small"`、`blind_target == 300`，手牌/小丑牌/消耗牌/商店为空。
- Mock：初始状态仍是 `SELECTING_HAND`；`MockRPC.call("menu")` 可把任意 Mock 状态切回 `MENU`（幂等），`start` 会重置新一局（所选 `deck`/`stake`、`seed` 字段、金币、牌组、手牌、商店与盲注），新局首次 `select_blind({"action": "play"})` 后 `round_num` 变为 `1`。自动测试覆盖 MENU 开局、GAME_OVER 自动 `menu` → `start`、`force=True` 从全部活动阶段重开、`force=False` 拦截且零写、`force=True` 下非法参数零写、`menu` 后轮询到 `MENU`、超时保护不发送 `start`，以及非法 `seed`（空串/纯空白）拦截。
- **Steamodded 实机兼容说明（BalatroBot v1.5.2）：** 当前 Steamodded 的选牌组 UI 不会设置 `G.GAME.viewed_back`，而原版 `start.lua:116` 直接调用 `G.GAME.viewed_back:change_to(deck_data)`，因此实机从主菜单（包括 `GAME_OVER → menu` 后）调用 `start` 会报 `attempt to index field 'viewed_back' (a nil value)`；这不是等待时间不足。MCP 会把这类 `start.lua` 的 Lua 错误映射为 `UPSTREAM_INCOMPATIBLE`，不自动重试 `start`，并在 `hint` 中说明修复方向。本机已对已安装的 `%AppData%\Balatro\Mods\balatrobot\src\lua\endpoints\start.lua` 做最小兼容修补：在 `G.GAME.selected_back:change_to(deck_data)` 之后、`G.GAME.viewed_back:change_to(deck_data)` 之前加入 `if not G.GAME.viewed_back then G.GAME.viewed_back = Back(deck_data) end`，重启 Balatro 后生效。未打该补丁的环境请先打补丁并重启，否则 `start_run` 仍无法开局。

## 6. MCP 客户端（DSH）接入配置

当前安装的 DSH 0.3.0-rc.3 由 `@deepseek-ai/dsh-mcp-manager` 的 **`servers` 映射**管理 MCP 服务器，不是通用的顶层 `mcpServers` 字段。在 DSH 的 MCP 服务器管理/配置中增加名为 `balatro` 的 stdio 条目，或把下面 `servers.balatro` 合并进已有 `servers` 映射（**只合并这一个键，不要覆盖已有的其它服务器**）：

```json
{
  "servers": {
    "balatro": {
      "transport": "stdio",
      "command": "E:\\DSH_WorkSpace\\BalatroBotWorkspace\\.venv\\Scripts\\python.exe",
      "args": [
        "E:\\DSH_WorkSpace\\BalatroBotWorkspace\\balatro_mcp.py"
      ],
      "cwd": "E:\\DSH_WorkSpace\\BalatroBotWorkspace",
      "env": {
        "MOCK_MODE": "1"
      },
      "enabled": true
    }
  }
}
```

- 如果项目不在 `E:\DSH_WorkSpace\BalatroBotWorkspace`，把 `command`、`args`、`cwd` 及下方可选路径替换成实际绝对路径；JSON 字符串中的反斜杠要写成 `\\`。
- `MOCK_MODE` 的值必须是字符串 `"1"` 或 `"0"`。上面的片段是 **Mock 模式**；真实游戏模式把 `"MOCK_MODE": "1"` 改为 `"MOCK_MODE": "0"`（或删掉该键），并确保 BalatroBot API 正在运行。也可在 `env` 中显式加入 `BALATROBOT_URL`、`BALATROBOT_TIMEOUT`、`BALATROBOT_RETRIES`、`BALATRO_MEMORY_PATH`、`BALATRO_THOUGHT_LOG_PATH`、`BALATRO_AUTO_OVERLAY`，取值见第 3 节。
- 以 `balatro` 注册后，DSH 中工具通常显示为 `mcp__balatro__get_state`、`mcp__balatro__shop_action` 等（前缀由客户端的 MCP server 名称决定）。修改配置或 `env` 后重新加载/重连该 MCP 服务器。

## 7. 首次联调验收清单

按顺序执行，每步都先看返回的 `ok` 与 `state`。所有动作工具都按第 5 节要求传入简短的 `thought`（下面示例已附上）；把 `BALATRO_THOUGHT_LOG_PATH` 指向同一个文件后，可在第 4.4 节的悬浮窗里看到这些解说。

1. **检查真实 API 连通性（仅真实模式）**：用第 2.3 节的 PowerShell 命令分别调用 `health` 与 `gamestate`，确认 `result.status == "ok"` 且能读到 `result.state`。Mock 模式跳过此步，直接进入第 2 步。
2. **读取初始状态**：在 DSH 调用 `get_state`（即 `mcp__balatro__get_state`，参数 `{}`）。Mock 初次应看到 `state.state == "SELECTING_HAND"`、`current_blind == "small"`、`blind_target == 300`、`money == 20`、`hands_left == 4`、`discards_left == 3`；真实游戏可能在 `BLIND_SELECT`，以实际返回为准。若真实游戏当前是主菜单（`MENU`）或 `GAME_OVER`，可先调用 `start_run({"thought": "主菜单开一局默认红色牌组"})` 开一局默认的红色牌组/白色赌注新局，再确认 `state == "BLIND_SELECT"`、`round_num == 0`、`money == 4`；若明确要放弃当前进行中的对局，才调用 `start_run({"force": true, "thought": "主动弃局，重开默认新局"})`（详见 5.5；Steamodded 实机若报 `UPSTREAM_INCOMPATIBLE`，见第 8 节的 `start.lua` 兼容说明）。
3. **选盲注并出牌**：如果 `state.state == "BLIND_SELECT"`，先调用 `select_blind({"action": "play", "thought": "选择小盲，开始本轮"})`。进入 `SELECTING_HAND` 后，Mock 可直接调用 `play_cards({"indices": [0, 1, 2, 3, 4], "thought": "手牌已成皇家同花顺，直接打出"})`，预期进入 `ROUND_EVAL`（当前 Mock 的初始手牌足以过小盲）；真实游戏请按手牌选择 1–5 个合法索引，若仍为 `SELECTING_HAND` 就继续出牌/弃牌，直到 `ROUND_EVAL`。
4. **结算并做一次商店操作**：在 `ROUND_EVAL` 调用 `shop_action({"action": "next_round", "thought": "结算本轮奖励并进入商店"})`（映射为 `cash_out`，应进入 `SHOP`；Mock 此时 `money == 27`）。随后例如 `shop_action({"action": "buy", "target_index": 0, "thought": "买第一个商店报价补充战力"})` 买第一个商店报价，确认 `ok: true`、`money` 减少且 `state.shop` 已更新；再试一次 `shop_action({"action": "reroll", "thought": "重掷商店寻找更合适的牌"})`，确认 `reroll_cost` 按返回结果变化。真实游戏按 `state.shop` 的 `kind`/`price` 选择当前买得起的索引。
5. **写入并读回笔记**：调用 `save_run_note({"note": "首次联调：小盲已过，记录当前路线"})`，确认返回 `ok: true`、`count` 增加且含 UTC 的 `created_at`；再调用 `read_run_notes({})`，确认能读回同一条。检查默认项目根目录的 `memory.json`（或 `BALATRO_MEMORY_PATH` 指向的文件）内容为 `{"notes": [...]}`。
6. **推进到下一轮**：在 `SHOP` 调用 `shop_action({"action": "next_round", "thought": "商店结束，前往下一轮盲注选择"})`，确认 `state.state == "BLIND_SELECT"`；再调用一次 `get_state` 核对新的阶段/回合信息。最后用 `git status --short` 确认本地 `memory.json` 与 `live_thoughts.jsonl` 未进入版本控制（均已在 `.gitignore` 中）。

## 8. 已知边界

- 自动化测试以 `MockRPC` 和 `httpx.MockTransport` 为主；本项目已在本机用 Balatro + Lovely v0.9.0 + Steamodded 26.1002.0 + BalatroBot v1.5.2 完成一次真实 API 首轮联调（读取状态、选盲注、出牌、商店操作、笔记读写与推进到下一盲注）。修复 `start.lua` 的 `viewed_back` 兼容问题并重启游戏后，又实机验证了 `MENU → start_run` 与 `GAME_OVER → menu → start_run`（`BLUE` / `RED` / `seed="GAMEOVER-FIX"`）均成功。真实环境仍请按第 2、7 节检查。
- **本机 `cash_out.lua` 本地补丁（BalatroBot Issue #231 结算抢跑 + 通关弹窗/无尽模式崩溃修复）：** 已修改已安装的 `%AppData%\Balatro\Mods\balatrobot\src\lua\endpoints\cash_out.lua`。等待事件显式设置 `pause_force = true`，保证暂停期间也能推进；但仅当 `not G.SETTINGS.paused and not G.OVERLAY_MENU and G.round_eval` 且真实 Cash Out 按钮就绪后才调用 `G.FUNCS.cash_out({ config = {} })`（`cash_out_started` 防重入）。就绪判据改为遍历 `G.I.UIBOX` 查找 `cash_out_button` 且其 `.config.button == "cash_out"`：该按钮由 `add_round_eval_row` 的 `bottom` 分支创建（`common_events.lua:1308-1337`），在所有底注/盲注（包括 $0 奖励、Boss 与无尽模式）下都会创建，并且一定在 `game.lua:3505-3519` 的嵌套事件调用 `evaluate_round()` 并返回 `true` 之后出现；不再使用旧的 `current_round.dollars ~= nil` 判据（`dollars` 在 `game.lua:1997` 初始化为 0 且 `new_round()` 不清空，会在结算完成前放行）。通关后若弹窗仍打开，先用 `G.GAME.won and G.OVERLAY_MENU:get_UIE_by_ID("from_game_won")` 精准识别通关弹窗（`create_UIBox_win()` 中唯一的“开始新局”按钮；Ante 9+ 的 `G.GAME.won` 仍为 true，因此不能只判 `won`，否则会误关 ESC/设置菜单），仅首次调用 `G.FUNCS.exit_overlay_menu()`（等价点击“无尽模式”）关闭弹窗并解除暂停，然后返回 `false` 等后续帧让 `update_round_eval` 队列事件跑完，避免 `G.round_eval` 被销毁后旧事件在 `game.lua:3508` 崩溃；其他暂停/弹窗则继续等待，绝不在暂停或弹窗开启时调用 `cash_out`。响应端仍保留等待 `G.STATE == G.STATES.SHOP and G.STATE_COMPLETE` 与商店物品就绪的原有逻辑。已安装文件 SHA-256：`5cf5a71b6ed306e44f4c9251a23ba101197ffab523e7acde0b7a684145e35cd3`；原件备份：仓库 `backups/balatrobot_mod/cash_out.lua`（SHA-256 `782265384129259A50FA3A78AD0B6D92E935423D1C30ACC054005694609D0FD7`，未覆盖）；历史补丁审计文件仍保留在 `%AppData%\Balatro\balatrobot-local-patches\`。将来升级 BalatroBot Mod 会覆盖 `start.lua` 与 `cash_out.lua`，升级后需重新应用本地补丁。
- **本机 `pack.lua` / `gamestate.lua` 本地补丁：** 原文件已备份到仓库 `backups/balatrobot_mod/`。`pack.lua` 修复跳盲卡包选择后返回 `BLIND_SELECT` 时的 30 秒超时；`gamestate.lua` 在状态中导出 `tags` 数组，供 `models.py` 生成 `StateView.active_tags`；`cash_out.lua` 的加固与通关弹窗修复见上一条。将来升级 BalatroBot Mod 会覆盖这些本地补丁，升级后需重新应用。
- **本机 `buy.lua` / `pack.lua` 负片小丑槽位豁免本地补丁：** 满槽购买/开包选择 `NEGATIVE` 小丑时，`buy.lua` 对 `gamestate.shop` 提取表检查 `modifier.edition == "NEGATIVE"`（同时兼容原始 `card.edition.negative` / `edition.type == "negative"`），`pack.lua` 对原始 `G.pack_cards.cards` 检查 `card.edition.negative` / `edition.type == "negative"`（同时兼容提取表 `modifier.edition`），满足负片条件时豁免 `joker slots are full` 检查；普通小丑满槽仍正常拒绝。`mock_rpc.py` 已同步满槽买/选负片小丑成功并 `joker_limit += 1`、卖出负片小丑 `joker_limit -= 1`。`buy.lua` 与 `pack.lua` 原件均已备份至仓库 `backups/balatrobot_mod/`；将来升级 BalatroBot Mod 会覆盖这两个补丁，升级后需重新应用。
- **本机 `play.lua` / `discard.lua` 的 `G.buttons` 竞态本地补丁：** 已修改已安装的 `%AppData%\Balatro\Mods\balatrobot\src\lua\endpoints\play.lua` 与 `discard.lua`。两份端点在修改手牌高亮/点击前先校验 `G.STATE == G.STATES.SELECTING_HAND` 且 `G.hand` 存在；按钮查找改为 `(G.buttons and G.buttons.UIRoot) and UIBox:get_UIE_by_ID(...) or nil`，不再直接索引 `G.buttons.UIRoot` 或依赖随后的 `assert`，按钮尚未重建时把 `nil` 传给 `G.FUNCS.play_cards_from_highlighted` / `discard_cards_from_highlighted`。同回合完成等待不再死等 `G.buttons`，改为检查 `G.STATE == G.STATES.SELECTING_HAND`、`G.STATE_COMPLETE` 与 `not G.CONTROLLER.locked`（`ROUND_EVAL` / `GAME_OVER` 分支保持原样）；这修复了 `G.buttons` 为 nil 时的崩溃，以及牌堆预览（`deck_preview`）阻止按钮重建时的 30 秒 `RPC_TIMEOUT` 与滞后响应。原件已备份至仓库 `backups/balatrobot_mod/play.lua`（SHA-256 `43C3A8D26EF80A3F2F25098B96C14DF5BB31A15133F086579166AB42CFB49BAC`）与 `backups/balatrobot_mod/discard.lua`（SHA-256 `237BA5E21F26896121173772A6E0F2B98F909A01A4689EC7FE11B6C8C4A21C81`）；将来升级 BalatroBot Mod 会覆盖这两个文件，升级后需重新应用。
- **本机 `pack.lua` / `use.lua` 消耗牌空目标防护本地补丁：** 已修改已安装的 `%AppData%\Balatro\Mods\balatrobot\src\lua\endpoints\pack.lua` 与 `use.lua`。`pack.lua` 在目标牌高亮之后、调用 `G.FUNCS.use_card(btn)` 之前，仅对具有 `card.ability.consumeable` 的塔罗/星球/幻灵牌调用原版 `card:can_use_consumeable()`，并补充 Ankh 在满小丑槽位时的空间检查；不可用时执行 `if G.hand then G.hand:unhighlight_all() end`、返回 `BB_ERROR_NAMES.NOT_ALLOWED` 与清晰错误消息，绝不调用 `use_card`。这会拦截无合法无版本小丑时的 `Ectoplasm` / `Hex` / `The Wheel of Fortune`（避免 `card.lua:1804` 的 `eligible_card` nil 崩溃）以及无小丑/槽位上限为 1/满槽时的 `Ankh`；小丑包 Joker 与标准包 Playing Card 因没有 `ability.consumeable` 不调用该检查，不会被误拦。`use.lua` 保留原有 `can_use_consumeable()` 与 `check_use()` 校验，并在两处返回 `NOT_ALLOWED` 前清理前面步骤高亮的手牌。`pack.lua` 原有备份保留未覆盖，`use.lua` 原件已备份至仓库 `backups/balatrobot_mod/use.lua`（SHA-256 `3CBBE615494849F056F87D070BDDBA9A8C1A39ACA295EA15CA3FDF21E234E733`），`pack.lua` 原备份为 `backups/balatrobot_mod/pack.lua`（SHA-256 `262AE0EC84B596B7D662C90B818D683627D9DCA1A20576BFFDF00E0C9DECB25B`）；将来升级 BalatroBot Mod 会覆盖这两个补丁，升级后需重新应用。
- **RPC 客户端回环代理隔离：** `balatro_rpc.py` 创建 `httpx.AsyncClient` 时显式传入 `trust_env=False`，不再读取 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` 及 Windows 系统代理设置（例如 `127.0.0.1:7897`），避免本地 `127.0.0.1:12346` 请求被系统代理转发产生误导性的 `HTTP 502 Bad Gateway`；`tests/test_rpc_client.py` 已覆盖该配置。
- **实时思考日志与悬浮窗是旁路辅助，不是对局状态：** `live_thoughts.jsonl` 由 `thought_log.append_thought()` 追加；目录不存在会尝试创建，写入失败只写 stderr、不会阻断游戏动作。`BALATRO_THOUGHT_LOG_PATH` 为相对路径时始终相对项目根目录。自动拉起只发生在 `balatro_mcp._fetch_state()` 成功解析 `gamestate` 之后（即首次实际调用 `get_state` 或任一会读取状态的游戏工具时），仅仅启动 `balatro_mcp.main()` 不会触发；自动拉起时子进程 stderr 重定向到可写运行时目录的 `thought_overlay.log`（默认 `.balatro_runtime\thought_overlay.log`，启动前若文件 > 512 KiB 自动截断清空；运行时目录不可写时回退 `%LOCALAPPDATA%\BalatroBot`/`<tempdir>\BalatroBot`，仍打不开才回退 `DEVNULL`），便于排查启动/语音问题。单元测试固定 `BALATRO_AUTO_OVERLAY=0` 并把日志路径隔离到 `tmp_path`。手动启动的悬浮窗与本 MCP 进程必须看到同一环境变量/文件；`thought_overlay.py` 基于 `PySide6`（Qt6）与图形桌面，支持 Windows 虚拟桌面的负坐标/右侧扩展副屏；无桌面环境仍可运行 MCP 与写日志，但悬浮窗无法显示。单元测试经 `QT_QPA_PLATFORM=offscreen` 运行，不访问真实桌面；`BALATRO_MASCOT_PATH` 指向不存在的文件时不报错。悬浮窗的 `清空` 会清空当前显示与内存中的最近 50 条缓存并回到等待提示，但不会删除 `live_thoughts.jsonl`；`×` 关闭后当前 MCP 进程不会自动重开。
- **语音播报是尽力而为的辅助功能：** `auto` 默认优先本地大肥鱼，但可选依赖/模型缺失、推理失败或云端限流/断网时会按 `feiyu_http → fish → edge → sapi` 依次回退；所有失败只记 stderr，不会影响悬浮窗更新或游戏动作。默认同步A（`BALATRO_TTS_INTERRUPT=False`）：当前整句自然播完后只挑此刻最新待播句，旧句跳过；单槽流式后端不会在当前句播完前预合成下一句。设为 `1` 时同步B，新思路立即打断旧句。启动时已有日志不回放，因此若在悬浮窗启动之前断线重连，只能重播启动后的新记录。本地 PCM16 播放依赖 Windows WinMM `waveOut`，云端 MP3 兼容 WinMM MCI；非 Windows 或音频设备不可用时文字显示仍正常，只会在 stderr 留日志并在无可用后端时落到 SAPI 兜底。单元测试全部 mock `sherpa_onnx`/网络/`edge_tts`/WinMM，不会真正联网、加载真实模型或发声。
- `MockRPC` 覆盖常用流程与上述测试场景，但不实现全部 Balatro 规则、全部卡牌或所有异常状态组合；真实游戏请以 BalatroBot API 返回的 `gamestate` 为准。
- 写操作发生超时/断连时，游戏状态可能已改变：返回 `RPC_TIMEOUT` 或相关 RPC 错误时，先调用 `get_state` 核对，再决定是否重试下一条操作。
