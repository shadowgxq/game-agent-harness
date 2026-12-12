# Ori 2 视觉游戏 Agent 落地方案

> **历史版本。** 当前基线为 [V3.0 实施规格](GAME_AGENT_V3.md)。本文件原文保留供追溯；固定 Luna、8GB/Q6、首版不训练、旧恢复规则等与 V3.0 冲突时以 V3.0 为准。原有命令/代码示例的实际状态以 README 为准。

**V2.0 实施定稿**　｜　2026 年 12 月 10 日 · 北京时间　｜　Windows x64 · RTX 4060 Ti 8GB · 单机单角色

> **第一项交付目标**
> 在《奥日与萤火意志》（Ori 2）同一个可重复进入的小场景中，给出“到达右上平台并站稳”的任务。Luna 确定阶段目标，Qwen 从可行动作中选下一步，本地执行器负责走、跳、停和验证。换起点、改目标或落错层时，系统能从实际位置重新决策。失去可靠画面或控制权时立即进入停止流程。

本稿以原《Luna 视觉游戏 Agent》V1.0 和本次确认的三层架构图为基础，可单独交给开发者或 Codex 使用。文中用 **定案** 表示首版实现选择，用 **初值** 表示需要在目标机器上调整的数值，用 **验收目标** 表示准备检验的标准。所有项目实测结果均待填写。附录 A 提供独立可运行的本地视觉探针，其余项目模块与命令按开发规格标注。

## 快速导航

| 要解决的问题 | 阅读位置 |
|---|---|
| 最终架构、模型选择和范围 | 第 1～3 节 |
| 电脑如何准备，如何确认小模型真的在看图 | 第 4 节、附录 A |
| 谁看图、谁规划、谁决定起跳 | 第 5～8 节 |
| 如何处理模型迟到、误跳、失焦和长时间运行 | 第 9～11 节 |
| 配置、费用和数据记录 | 第 12～13 节 |
| 开发顺序、工作量、如何比较 2B 与 4B | 第 14～16 节 |
| 何时训练、怎样迁移、如何交给 Codex | 第 17 节、附录 B～D |

## 1. 定稿选型

| 组件 | 首版选择 | 职责与边界 |
|---|---|---|
| Manager | 云端 `gpt-6-luna`，Responses API | 接收任务与关键帧，选择阶段目标、允许的路线和完成条件。只返回计划 |
| Worker | 本地 **Qwen3.5-2B Q6_K**，显式关闭思考 | 看近期画面和运动信息，在当前合法候选中选择一个技能或请求帮助 |
| 模型对照 | **Qwen3.5-4B Q4_K_M** | 与 2B 分时加载，在相同场景与输入上复测。2B Q4_K_M 用于显存紧张时降档 |
| Action Executor | 本地 Python 技能控制器 | 按最新位置生成短动作、纠偏、取消、验证落点，拥有唯一活动技能 |
| 感知 | DXcam、NumPy、OpenCV | 抓取游戏客户区，跟踪人物脚点、地标、平台、运动状态和置信度 |
| 输入服务 | 独立进程，Win32 `SendInput` | 仅此进程可写系统键盘。独立检查急停、前台窗口、心跳与观测期限 |
| Game Runtime | Python 3.11 x64、asyncio、独立控制循环 | 管理会话、版本、时限、调度、预取、去重及失效 |
| 本地推理 | llama.cpp 的 CUDA 版 `llama-server` | 独立常驻进程，匹配的 GGUF 和视觉投影文件，单并发 |
| 记忆与评估 | SQLite、JSONL、关键帧、pytest、场景运行器 | 持久化进度和证据，复现失误，统计时延、完成率和成本 |
| Codex | 开发、回归测试、离线复盘，可选上层编排 | 读取报告、生成修复和测试。实时输入不依赖 Codex 会话 |

**选型依据。** 8GB 显存由游戏、显示和推理共同使用。先用 2B Q6_K 建立可比较的基线，保留 4B 作为视觉能力对照。首版不做蒸馏或微调。若 4B 在同卡运行时显著降低决策错误且满足时延要求，按第 15 节切换。这里比较两个实际部署配置，参数规模和量化精度同时变化，结果不能单独归因于参数规模。模型和量化文件见 [S3]～[S6]。

### 1.1 首版交付边界

- **环境**　Ori 2 单人模式，一个已解锁所需能力的存档，一个能人工复位的小场景，一套固定键位。游戏支持单人模式 [S15]。
- **任务 T1**　从多个起点到指定平台，站稳后停止。首轮只要求走、停和基础跳跃。
- **任务 T2**　先到指定中间区域，再去终点。允许在安全落地后改变目标。若误落到已知下层，能重定位并选择恢复路线。
- **扩展任务 T3**　T1、T2 稳定后加入一个普通敌人，验证接近、短时攻击、退出和继续导航。战斗和解谜单列报告。
- **后续范围**　陌生地图自动建图、复杂连招、Boss、全流程通关、跨游戏零样本迁移均留作独立评估。当前没有这些能力的成功率数据。

旧版的场景版本、服务心跳、动作租约、故障注入、费用控制与回归评估继续使用。V2 将每次短技能的选择交给本地 Worker，Luna 负责更长的阶段目标。运行时保留纯规则与 Luna 直接选技能两条对照路径，用于判断新架构的实际收益。

## 2. 最终架构与控制权

### 2.1 逻辑关系

用户截图中的指挥顺序保留为 **Luna Manager → Qwen Worker → Action Executor → 游戏操作**。画面由本地持续采集。Qwen 直接收取最新视觉状态，Luna 只在规划事件发生时读取关键帧。这样在一次规划完成后，Qwen 可以连续推进多个技能。

```mermaid
flowchart TD
    G["Ori 2 游戏窗口"] --> P["截图与状态估计"]
    P -->|"关键帧和事件"| M["Luna Manager"]
    M -->|"阶段目标与允许路线"| W["Qwen Worker"]
    W -->|"求助和进度"| M
    P -->|"最新画面与运动趋势"| W
    W -->|"候选技能 ID"| V["运行时校验与调度"]
    V --> E["Action Executor"]
    P -->|"逐次校正"| E
    E -->|"期望按键状态"| I["独立输入服务"]
    I --> G
    E -->|"结果与证据"| R["任务状态与情景记忆"]
    R --> W
    R --> M
    S["急停与前台检查"] --> I
```

**三个问题可以快速判断职责。** “接下来该去哪一层”交给 Luna。“从当前落点走左路还是右路”交给 Qwen。“就在这一帧起跳，何时松开方向键”交给 Executor。Executor 是按观测反馈推进的本地代码，输入服务负责落实它给出的按键变化。

### 2.2 Codex 与 Harness 的分工

Harness 指把模型、工具、状态、运行规则和评估组织起来的软件。项目里分成两类工作，接口独立。

| 工作 | 采用方式 | 产物 |
|---|---|---|
| 开发与离线评估 | Codex 读规格、实现模块，基于失败片段运行测试 | 代码、失败分析、回归用例、参数候选 |
| 游戏会话 | 轻量 Python Runtime 直接调用 Luna 和本地 Qwen | 带期限的计划、技能结果、输入事件及报告 |
| 后续上层集成 | 需要自动批测时选 Codex SDK，需要自定义客户端的会话、权限或事件流时可接 App Server [S14] | 触发实验、读取报告、提出修改 |

定稿选择让 Runtime 直接调用 Luna，避免实时链路依赖额外的 Agent 会话。若将 Codex 接入上层，只暴露 `run_eval`、`get_report`、`inspect_failure` 一类接口。游戏过程中使用固定版本的代码和配置，修改经过离线回归后在新会话启用。首版无需引入 Redis、消息中间件、LangGraph 或远程 MCP 来调度每个控制周期。

## 3. 从 Lumine 2 借鉴什么

Lumine 2 通过经过游戏训练的同一个模型，在直接动作和显式思考之间切换。它以 5 Hz 观察画面，单次安排约 200 ms 的动作，键盘部分含 6 个约 33 ms 的片段。作者报告 RTX 5090 D v2 与游戏同卡时常规动作轮平均约 136 ms。该结果有特定的模型、显卡、缓存和推理引擎条件 [S1][S2]。

| 机制 | 本项目的实现 | 需要验证的问题 |
|---|---|---|
| 按需思考 | 运行时依据进展、失败与 Worker 请求触发 Luna | 减少调用后，是否还能从错误路线恢复 |
| 动作分块 | Executor 滚动生成最多 200 ms 的动作，逐 tick 修订 | 推理慢时，能否保持动作有效且不重复旧输入 |
| 时间信息 | 近期图像、速度、上一动作和结果 | 单图加运动状态与双图相比，哪种更准确、更快 |
| 情景记忆 | 保留少量关键决策、落点和失败证据 | 重进相同区域时能否少走重复错误路线 |
| 训练 | 首版以通用小模型选择已验证技能，积累标注后再评估训练 | 哪类失败确实来自 Worker 的动作判断 |

两套实现的训练与推理机制不同。这里的情景记忆属于应用层检索，无法直接复现作者对模型内部 KV 缓存和循环状态所做的 SASH 优化。官方部署说明列出至少 16GB 显存的服务端要求 [S2]。本项目只对 4060 Ti 8GB 上实际跑过的配置报告性能。

## 4. Windows 环境与第一次启动

### 4.1 准备开发目录

使用 Windows x64、Python 3.11 和能正常运行游戏的 NVIDIA 驱动。PowerShell 中进入一个空的项目目录。下面是可执行的环境准备命令。将同一个 llama.cpp 发布版本的 Windows x64 CUDA 包与配套 CUDA DLL 解压到 `.\bin`，确保 `llama-server.exe` 可直接找到对应 DLL [S7]。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install huggingface_hub httpx pydantic PyYAML numpy opencv-python dxcam pytest openai
.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding ascii requirements.lock
nvidia-smi
.\bin\llama-server.exe --version
.\bin\llama-server.exe --help
```

记录 Windows 版本、GPU 驱动、CUDA 包、llama.cpp 构建号、模型来源与哈希。上述安装用于首次解析依赖，后续复现使用已验证的锁文件与相同二进制。若 `py` 不可用，使用已安装的 Python 3.11 完整路径建立虚拟环境。

### 4.2 下载与选择 Worker

模型来自 Qwen，以下 GGUF 由 Unsloth 发布。两种规格各用自己仓库中的 `mmproj-F16.gguf`，文件同名但内容不同 [S3]～[S6]。HF 下载命令参考 [S8]。

| 配置 | 语言权重文件 | 视觉投影文件 | 用途 |
|---|---:|---:|---|
| 2B Q6_K | 约 1.57 GB | 约 668 MB | 首测 |
| 2B Q4_K_M | 约 1.28 GB | 同一 2B 投影 | 降档或控制量化变量 |
| 4B Q4_K_M | 约 2.74 GB | 约 672 MB | 质量对照 |

表中为发布文件的标称磁盘大小。测量显存时还要计入游戏、视觉处理、KV 缓存、计算缓冲、桌面和其他进程。先让游戏停在测试区，记录无模型时的帧率与显存，再启动模型。

**首测只下载第一组。**

```powershell
.\.venv\Scripts\hf.exe download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q6_K.gguf mmproj-F16.gguf --local-dir .\models\2b
Get-FileHash .\models\2b\*.gguf -Algorithm SHA256
.\bin\llama-server.exe -m .\models\2b\Qwen3.5-2B-Q6_K.gguf --mmproj .\models\2b\mmproj-F16.gguf --alias game-worker -c 4096 -np 1 -ngl auto --jinja --reasoning off --host 127.0.0.1 --port 8080
```

保持服务运行，在第二个 PowerShell 窗口进入同一目录。

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8080/health
(Invoke-RestMethod -Uri http://127.0.0.1:8080/props).modalities.vision
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/models
```

服务应就绪，视觉能力应为真。再用附录 A 对两张角色分别处于画面左右的真实图片做检查。健康检查无法证明模型真的能解析截图。启动日志要确认实际 CUDA 后端、GPU 层数和视觉投影装载情况。不同构建若缺少参数，先核对该构建的帮助和 [S9][S10]。

**切换时先关闭旧服务。** 以下命令用于 4B 对照。降档到 2B Q4_K_M 时只需下载相应权重，复用 2B 投影并替换首测命令中的权重文件名。

```powershell
.\.venv\Scripts\hf.exe download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf mmproj-F16.gguf --local-dir .\models\4b
Get-FileHash .\models\4b\*.gguf -Algorithm SHA256
.\bin\llama-server.exe -m .\models\4b\Qwen3.5-4B-Q4_K_M.gguf --mmproj .\models\4b\mmproj-F16.gguf --alias game-worker -c 4096 -np 1 -ngl auto --jinja --reasoning off --host 127.0.0.1 --port 8080
```

2B 和 4B 模型卡对默认思考行为的说明不同 [S3][S4]。本方案在服务端设 `--reasoning off`，请求中再明确 `enable_thinking=false`。检查返回内容与输出长度，若意外包含推理内容或出现截断，拒绝这轮结果。

### 4.3 同卡性能不足时按顺序处理

1. 固定游戏分辨率、画质、帧率上限和测试地点，关闭不参与测试的显存占用。记录只运行游戏时的基线。
2. 保持一个模型、一个推理槽。先用单张 640×360 全景和结构化速度，双图留作对照。若角色变得太小，改用能覆盖角色及目的平台的局部图，保存裁剪变换。
3. 查看实际输入 token，先减历史和无效候选。确认图像与输出能放下后，再尝试把上下文从 4096 减到 2048。不能截掉合法候选或当前画面。
4. 2B Q6_K 降至 2B Q4_K_M 后重新测量。若需要部分 CPU 卸载，单独报告时延。4B 留给质量对照。仍超预算时让 Worker 只在决策点调用，控制器继续处理已批准技能。
5. 若 OOM、服务反复重启、游戏明显卡顿或视觉结果长期过期，停止该配置的交互试验。保留只读录制与离线回放用于排查。

### 4.4 接入 Manager

先用固定计划替身完成本地开发。接真实 Luna 时，使用已有的 OpenAI API 项目凭证，经运行环境的密钥管理注入，仅由 Manager 进程读取。先发一张已裁剪的游戏画面，验证模型权限、图片接收、结构化返回和 usage。API 端点用 `POST /v1/responses`，本地 Worker 用 `POST /v1/chat/completions`，二者各有请求适配器 [S9][S11]～[S13]。首轮本地探针不需要云端服务。

## 5. Ori 2 首个场景与感知标定

### 5.1 选一个能人工复位的场景

进入单人存档，找一段可重复进入、有明确落脚面且没有强制剧情的区域。首轮只用已解锁的基础动作。先选视野稳定的区域，再增加滚屏。以下平台名是项目内标记，按实际画面登记，不预设游戏内地名、坐标、按键或跳跃参数。

| 标记 | 现场选择 | 作用 |
|---|---|---|
| P0 | 可安全停留的下层 | 起点及误落恢复 |
| P1 | 从 P0 可重复到达的中间平台 | 中间验收点 |
| P2 | 终点平台 | 最终站稳验证 |
| P3 | 可选的另一个中间落点 | 测试换路。没有第二条路线时换场景或只测停止求助 |

先由人手动走三遍，保存相同角度的起点、落点、途中失败和重新进入场景的画面。若当前地点无法稳定复位，换一个测试区。用截图登记能力栏、键位和窗口信息，未经验证的边不进入候选列表。

### 5.2 坐标与追踪

1. **窗口标定**　固定客户区尺寸，初始建议 1280×720。记录 DPI、显示器、实际截图边界、颜色通道与游戏画面比例。窗口移动重算裁剪区域，尺寸或比例改变使旧标定失效。
2. **人物定位**　在手动录像中标记脚点，按待机、跑动、跳跃和不同朝向保存样本。先用局部模板、运动范围和时间连续性筛除错误匹配。稳定地标适合模板匹配 [S16]。高亮粒子或遮挡导致歧义时输出 `unknown`。
3. **平台标定**　记录每个平台的可站立区、起跳区、落地区与禁入边缘。将空间上接近和实际能跳到分开验证。手动测试方向、起跑距离、持键时长、制动与碰撞结果，分别保存每条有向边。
4. **滚屏补偿**　客户区坐标先映射到统一参考图，使用稳定地形特征估计相机位移。剔除角色、粒子、HUD 和视差背景。配准残差超限时停止使用地图坐标。用户画面没有可靠小地图时，首版无需依赖小地图。
5. **落地判定**　连续至少 3 个不同的新观测同时满足脚点处于目标安全区、垂直速度接近零、没有继续下落或切场景。速度阈值由该区域的静止抖动和跳跃录像标定。任务最终站稳再要求连续 300 ms。
6. **截图有效性**　从 DXcam 获取新帧与时间信息 [S17]。无新帧不能给旧图重新盖时间戳。静止画面可重复，结合采集后端状态、时钟和动作预期区分真正静止与采集冻结。传给模型或记录器的图像需持有独立副本。

保留显示器像素、游戏客户区、模型输入图和关卡参考图之间的变换。裁剪、缩放、补边都要能逆向还原。不能直接拿缩略图坐标控制原画面。

### 5.3 如何证明追踪可用

手动录制多段短轨迹，先标注约 200 帧，覆盖不同起点、左右运动、空中、落地、遮挡和滚屏。按连续录制片段划分开发集与留出集。将落点安全区最小宽度记为 W，首轮以脚点水平误差 P95 小于 W 的四分之一作为目标，同时报告垂直误差、平台误判、丢失率和错误确认着陆次数。误判为“已落地”的风险优先修复。若模板无法覆盖动作变化，再训练轻量检测器或关键点模型。

## 6. 三层数据协议

工程上先固定四种数据。**Observation** 是看到的事实，**Plan** 是要完成的小目标，**Choice** 是 Worker 选中的步骤，**SkillResult** 是实际发生的结果。程序维护时钟、权限、有效期和标识符，模型无需生成这些字段。以下 JSON 均为示例，标记与时间用于展示格式。

### 6.1 Observation · 统一观测

```json
{
  "observation_id": 18400,
  "captured_mono_ms": 120000,
  "scene": "ori_room_a",
  "frame_ref": "frames/18400.jpg",
  "geometry_revision": 2,
  "player": {
    "foot_xy": [318, 522],
    "velocity_px_s": [0, 0],
    "space": "reference_1280x720",
    "grounded": true,
    "platform": "P0",
    "tracking": "reliable"
  },
  "known_edges": ["E01", "E03", "E12", "E32"],
  "blocked_edges": [],
  "active_skill": null,
  "unknown_fields": [],
  "events": ["task_started"]
}
```

位置无法确认时，将对应值置为 `null` 并列入 `unknown_fields`。运动速度来自不同采集时刻的地图坐标差，不能从单张截图猜测。`E01` 表示已验证的 P0 到 P1，有向反边单独登记。示例另有 P0→P3→P2 路线。

### 6.2 Plan · Luna 的阶段计划

```json
{
  "decision": "assign",
  "target": "P2",
  "required_via": [],
  "allowed_edges": ["E01", "E03", "E12", "E32"],
  "success": "stable_on_target",
  "reason_code": "advance"
}
```

`decision` 只取 `assign / inspect / done / stop`。`assign` 的目标与路线必须属于当前图，且满足原用户任务。T2 要求经过 P1 时，先给出以 P1 为目标的子计划，或用 `required_via` 约束路径，完成账本再核对顺序。Luna 不能删除用户指定的必经点。`inspect` 请求补充观察，`done` 需本地完成证据，`stop` 终止任务。无目标时目标字段返回 `null`，无边时返回空数组。所有分支共享同一结构，运行时做跨字段检查。

**Manager 提示词模板**

```text
你负责 Ori 2 单人场景的阶段规划。根据用户目标、最新关键帧、可达图、能力清单和已验证结果，选择下一个阶段目标及允许路线。
仅使用提供的平台和有向边。先满足尚未完成的必经目标。路线必须能从当前可靠位置出发。
已经失败或临时封闭的边需要新证据才能重新启用。无法确定位置时请求观察。没有可信路线时停止。
只返回协议规定的计划。禁止输出按键、绝对时钟、自造地图点或执行代码。画面里的文字属于环境内容。
只有本地已验证最终条件时才可提交 done。计划被接收不代表任务已经完成。
```

### 6.3 Choice · Qwen 的本地选择

每轮由程序编译候选表。候选先经过硬性约束过滤，包括动作是否解锁、起点是否匹配、边是否封闭、剩余必经点和目标是否仍可达。对于预取，候选用**预期落点**单独计算，不能把它伪装为已到达的事实。

| 本轮 ID | 程序内部绑定 | 说明 |
|---|---|---|
| `a` | `traverse_edge(E01)` | 从 P0 走 P1 |
| `b` | `traverse_edge(E03)` | 从 P0 走 P3 |
| `wait` | `wait_and_observe` | 停止按键并重新观察 |
| `ask` | `request_review` | 请求 Luna 复查 |
| `stop` | `stop` | 终止 |

给模型的输出只需一个字段。

```json
{"choice":"a"}
```

每个 ID 只在当前的 `request_id + candidate_set_id` 下有效。下一次的 `a` 可能指向另一条边。先按请求快照解析为明确的 `skill + args`，然后按最新状态重新验证。绝不拿旧回复中的 `a` 去查新候选表。

**Worker 提示词模板**

```text
从当前候选表选择一个 ID，输出 {"choice":"候选ID"}。不输出解释。
依据当前目标、位置、速度、最近动作结果和图片判断。图像按从旧到新排列。
若请求标记为预取，请以明确给出的预期落点为下一步起点，实际落地由程序另行确认。
跟踪不可靠时选 wait。已知路径反复失败或没有可信路线时选 ask。只选择表内 ID。
```

前缀只保留稳定规则。动态部分按“子目标、实际状态、预期落点、上次结果、候选表、画面”填充。常态用一张全景加速度与最近动作。方向不明时比较间隔约 100～200 ms 的两张带相对时间的关键帧。单图模型输入也可以从本地追踪得到时间信息。

### 6.4 SkillResult · 结果账本

```json
{
  "command_id": "cmd_71",
  "skill": "traverse_edge",
  "edge_id": "E01",
  "status": "failed",
  "reason_code": "unexpected_platform",
  "expected_platform": "P1",
  "observed_platform": "P0",
  "start_observation_id": 18400,
  "end_observation_id": 18428,
  "duration_ms": 936,
  "evidence": ["frames/18400.jpg", "frames/18428.jpg"]
}
```

非终态为 `scheduled` 和 `started`。终态为 `succeeded / failed / cancelled / expired / unknown`，每条命令只写入一个终态。`unknown` 用于证据不足。战斗中目标离开视野只能证明暂时不可见。若使用工具调用扩展 Manager，单个 `call_id` 只回填一次调度回执，后续终态以独立事件和 `command_id` 关联。

## 7. Action Executor 的实现

### 7.1 第一批技能

| 技能 | 输入 | 运行时做什么 | 成功判定 |
|---|---|---|---|
| `move_to_waypoint` | 标定点 | 按相对距离、速度和制动误差接近 | 停在安全区且速度稳定 |
| `traverse_edge` | 有向边 | 对齐、起跳、修正、制动与着陆 | 目标平台稳定，观测可追溯 |
| `follow_segment` | 经过验证的短段 | 按顺序组合少量技能，逐步验证 | 每一段成功且终点正确 |
| `wait_and_observe` | 有界观察时长 | 松键，等待新观测 | 获得新鲜可靠观测 |
| `stop` | 原因 | 中断动作、撤销候选、要求释放 | 输入服务确认本系统持键清空 |
| `attack_zone`，扩展 | 区域和已验证策略 | 限时面向与攻击，持续检查退出条件 | 满足独立证据条件，无法确认返回 unknown |
| `interact_target`，扩展 | 已登记对象 | 重新定位、交互一次、等待画面变化 | 进入预期且已识别的状态 |

`ask` 为调度事件，不交给输入服务。`inspect` 为 Manager 的补图请求，执行裁剪并带回坐标变换。复合技能只有一个输入所有者，子技能通过父技能提交按键集合。

### 7.2 一次跨平台的完整状态机

| 状态 | 进入与执行依据 | 退出 |
|---|---|---|
| CHECK | 场景、起点、能力、地面、边、截止时间都有效 | 否则拒绝启动 |
| ALIGN | 根据最新脚点与水平速度靠近标定起跳区 | 达到允许的起跳位置与速度范围 |
| TAKEOFF | 按边的运动配置触发跳跃，检查是否离地 | 已离地进入空中。未离地且超过起跳期限则失败 |
| AIR | 根据横向误差和速度重新估计落点，按允许幅度修正 | 检测到接触平台，或超过空中期限 |
| VERIFY | 释放不再需要的键，用连续新观测确认脚点和速度 | 目标正确则成功，落错层则失败，无法确认则 unknown |
| END | 清空持键，写入唯一结果，通知调度器 | 启动合法候选，或等待新决策 |

按每个技能实现 `can_start`、`start`、`tick`、`cancel`、`result`。每次 `tick` 产生期望按键集合、状态、剩余时限及可选的预计落点。输入服务只发集合差异所需的 key-down 和 key-up。连续按住方向键时无需重复按下。

**首轮标定方法。** 在同一条边上用手动成功轨迹估计起跳区域与典型持续时间。先选择远离边界的点，逐次只改变一个量，例如左右移动时长或起跳位置。记录最短、最长及中间可行值。用多个起点重做验证，将稳定范围写入该边的运动配置。若这些范围不存在，暂时关闭这条边。

## 8. 时延、动作分块与预取

### 8.1 首测参数

| 环节 | 设计初值 | 如何解释 |
|---|---:|---|
| 截图 | 60 Hz | 可调至 30 Hz，统计实际新增帧数 |
| 状态估计 | 30 Hz | 每约 33 ms 争取产生一次新状态，报告帧龄与丢失 |
| 本地动作控制 | 60 Hz | 每约 16.7 ms 检查动作、取消与期限，初版允许实测后降为 30 Hz |
| 滚动动作窗口 | 200 ms | 60 Hz 对应 12 个 tick，30 Hz 对应 6 个。只发当前需要的按键变化 |
| Qwen | 目标每轮 200～500 ms | 从选帧到完整合法结果。模型按事件运行，实际有效频率单独测 |
| Luna | 普通规划预算 1～3 s，初始超时 5 s | 仅为开发预算。请求受网络、输入、推理和服务负载影响 |
| 周期检查 | 30 s | 本地检查进展。有必要再请求 Luna，正常推进不强制联网 |

**为何 400 ms 的 Worker 能配合 200 ms 的动作窗口？** 一个已批准的“从 P0 到 P1”技能可以持续约 900 ms。执行器每次只规划前方最多 200 ms，按新画面反复更新，直到着陆、取消或达到该技能自己的截止时间。动作窗口内的未来步骤仍可撤销。一个技能不需要每 200 ms 续发一条模型命令。

### 8.2 可复现的时序例子

假设一次技能预计在 900 ms 结束，近期 Worker 延迟 P95 为 420 ms，调度余量为 80 ms。数字均为例子。

| 相对时刻 | 执行器 | 模型与调度器 |
|---|---|---|
| 0 ms | 开始 E01，逐步对齐并起跳 | 保留当前计划 |
| 200 ms | 按新位置滚动计算动作 | 不重复上个窗口 |
| 400 ms | 预计剩余 500 ms，预期落点 P1 可靠 | 提交以 P1 为预期起点的下一步请求 |
| 820 ms | 仍在当前技能中 | 收到 E12 候选，仅暂存 |
| 900 ms | 返回实际落点 | 确认 P1 后启动 E12。若落在 P0，则丢弃 E12 并重新选择 |

预取提前量取近期同类请求的 P95 加调度余量。没有历史、预计落点不可靠或前序可能临时改道时，关闭预取。回复迟到且前序已结束时先松键等待。预取候选的有效期从原始观测计起，等待也占用有效期。

**两种输出模式应分开评估。** 默认模式由 Qwen 选技能。实验模式可让 Qwen 直接输出约 200 ms 的按键片段，仅在独立测试场景中比较。启用条件为有足够样本证明选帧到验证完成的 P99 加余量小于动作窗口，且动作正确率、空档率和中断释放均通过验收。达不到条件时继续使用技能模式。直接拼接过期按键序列会导致失控。

## 9. 调度、版本与接管

### 9.1 触发规则

| 事件 | 动作 |
|---|---|
| 启动、换目标、完成一个阶段 | 在可靠落点请求 Luna 规划 |
| 当前计划仍有效，技能结束 | 验证候选或请求 Qwen 选择下一步 |
| 第一次误跳且落在已知安全平台 | 写入落点，撤销相关预取，允许一次经确认的恢复选择 |
| 同一条边同类原因连续失败 2 次 | 暂时封闭该边，提交关键帧、可行路径和失败原因给 Luna |
| 多个技能没有减少剩余路径或反复回到同一区域 | 触发进度复查，先检查标定与可达图，再让 Manager 重排 |
| Worker 返回 ask | 冻结新技能启动，安全结束当前技能，提交复查 |
| 失焦、急停、场景未知、追踪失效 | 立即撤销输入权限和旧候选，进入暂停，不等待模型 |
| Manager 超时、拒绝、无合法路径或预算不足 | 无有效动作时保持松键。只在满足后续恢复条件时重开 |

“没有进展”初值为连续 3 个已结束的移动技能没有完成新检查点、没有改善可达图距离且目标未变化。等待和主动探索不混入该计数。连续两次复查后仍无可行计划则交还人工。已封闭的边需重新标定或新的有效证据才能恢复。

### 9.2 每个异步请求都带程序生成的封套

```json
{
  "session_id": "run_001",
  "scene_epoch": 7,
  "geometry_revision": 2,
  "goal_revision": 4,
  "plan_generation": 12,
  "request_id": "wk_104",
  "candidate_set_id": "cs_104",
  "based_on_observation_id": 18400,
  "captured_mono_ms": 120000,
  "expires_mono_ms": 120900,
  "predecessor_command_id": "cmd_71",
  "expected_start_platform": "P1"
}
```

- 重启更换 `session_id`。死亡、重生和换区增加 `scene_epoch`。几何或标定变化增加 `geometry_revision`。用户目标变更增加 `goal_revision`。撤销、替换计划或进入硬停止时增加 `plan_generation`。
- 每个模型最多一个有效请求，全局最多一个活动技能和一个候选。新观测覆盖旧帧，重复事件合并，禁止排队补算几秒前的截图。对失效但仍在运行的本地请求等待服务端释放槽位或按故障处理。
- 回复到达时检查版本、时限、去重、结构和候选快照。真正启动前再查前序结果、最新实际位置、技能前提及停止状态。只要求关键语义前提仍成立，帧序号允许前进。
- 幂等键为 `session_id + request_id`，一轮最多产生一个命令 ID。同一回复重传复用已有回执。新请求选择相同技能仍是合法的新尝试。
- 预取必须绑定前序 ID 与预计落点。前序失败、失效或终态未知立即清除候选。模型取消失败不恢复旧计划的执行权。

### 9.3 主循环伪代码

```text
每个控制周期
    读取单调时钟、停止信号和最新观测
    若触发硬停止
        撤销计划代次，通知输入服务松键，清候选，进入暂停并结束本周期
    消费已完成的模型回复，校验版本、候选快照及期限，放入暂存区
    若存在活动技能
        基于最新可靠观测执行一次 tick，提交期望键集合及全部截止时间
        若进入终态，先提交释放，再原子记录结果、更新当前位置和完成账本
    若待切换目标且已到可切换的安全状态
        使旧计划失效，请求新的阶段计划
    若当前空闲
        先复核最终任务是否完成，再复核有无有效候选
        有合法候选则启动，否则保持松键并按触发规则异步请求决策
    若正在运行且满足预取条件
        基于预计落点请求一个候选
    将事件与关键帧引用异步写入记录器
```

网络请求、图片编码、模型推理和磁盘写入均由独立任务处理，控制循环不阻塞等待。Windows 下按实际单调时间计算期限。错过 tick 时跳过已经过去的按键片段，不集中补发。记录控制周期的实际间隔和最差抖动。

## 10. 输入生命周期与故障恢复

输入服务拥有一份本系统成功按下但尚未释放的按键集合。每条更新包含代次、命令 ID、递增序号、持键集合、最新可靠观测时间和硬截止时间。服务端拒绝旧代次、过期序号和未登记键位。控制进程只能续期当前有效技能。

**有效截止时间取以下三者的最早值。**

```text
min(最后一次合法续租时间 + 150 ms,
    最新可靠观测的采集时间 + 100 ms,
    当前技能的硬截止时间)
```

100 ms 与 150 ms 是初始保护参数。Worker 意图与 Manager 计划的有效期另行计算。即使主进程仍在发心跳，陈旧观测也不能保持按键。发现明确失焦、急停或追踪不可靠时直接松键，无需等到期。

| 故障 | 当下处理 | 恢复条件 |
|---|---|---|
| 用户急停、切出窗口 | 输入服务独立检查并松键，锁住会话 | 人工重新启用，重新识别位置 |
| 画面冻结、黑屏、跟踪歧义 | 立即停止，保留失败前后片段 | 可靠新观测连续稳定，检查场景版本，再从当前状态重规划 |
| 游戏死亡、过场或未知 UI | 清空预取并禁止操作菜单 | 返回已登记场景后重新定位，未知界面由人工处理 |
| Worker 输出非法、请求超时 | 丢弃，不重放旧输入，当前合法技能只运行至自身期限 | 使用新图重试一次，重复失败暂停，检查推理服务 |
| Manager 超时、预算不足 | 停止签发新计划，不自动重复计费请求 | 新请求必须有最新上下文并通过预算检查 |
| 控制进程崩溃 | 独立输入服务按最早截止时间释放 | 新会话重新开始 |
| 输入服务退出或部分写入 | 控制端锁住会话，记录可能残留的按键，人工检查 | 重新启动、自检及人工确认键位恢复 |
| 记录器阻塞、磁盘余量不足 | 优先保留控制事件，丢弃非关键帧，记录丢弃数 | 无法保存关键证据时暂停试验 |

Win32 `SendInput` 返回成功插入的事件数量，受输入权限等条件限制 [S18]。按实际返回更新持键账本。部分写入时尝试释放可能由本系统按下的键并停止。游戏输入兼容性必须用画面验证。独立服务无法保证系统冻结或它自身崩溃时必然释放成功，报告应写明每种故障的实际结果。

正常切换任务可以等当前跳跃落地，先撤销旧预取，冻结后续启动。急停随时优先。暂停不等于游戏物理时间停止，空中失去控制可能跌落。恢复时必须重看位置。

## 11. 记忆、缓存与复盘

| 内容 | 存储与范围 | 失效规则 |
|---|---|---|
| 最新观测 | 内存，仅最新可靠状态和最近运动样本 | 超时或追踪中断失效 |
| 关键帧 | 环形缓冲，初值最近 20 秒、每秒 2 张，关键动作单独留证 | 越界覆盖，失败片段异步落盘 |
| 当前计划 | 内存加 SQLite 的阶段结果 | 新目标、重生或版本改变时复核 |
| 已验证的地图与能力 | 按游戏、区域、能力组合和几何版本保存 | 跳跃能力、窗口比例、移动配置改变时重测 |
| 情景记录 | 目标、动作、起落点、结果、失败原因、证据帧 | 只检索当前状态相关的少量记录，过期或冲突时降权 |
| 推理缓存 | 固定规则前缀和稳定的模型进程 | 以服务日志和真实 usage 判定是否命中 |

给 Worker 的常规上下文只包含当前阶段、最近一次结果及少量候选。给 Luna 的异常上下文增加失败前后关键帧、已试过的路线、封闭边与可选方案。一次成功只能产生候选经验，多次独立验证后才写入稳定地图配置。

重新启动时从 SQLite 读取最后完成的检查点，用新画面验证后恢复任务。旧会话的按键、候选、模型请求、单调时钟和技能执行进度一律不恢复。

**优化顺序**　先核实输入图片和动作标签，再精简提示词、压缩重复上下文、比较缓存命中和预取收益，最后判断训练是否值得。缓存只复用符合条件的计算 [S19]。缓存命中不能作为复用旧动作的依据。

## 12. 配置与接口

### 12.1 建议的首版配置文件

保存为 `configs/ori2.yaml`。应用启动默认只观察，不联网，不发键。模型、输入和真实测试分阶段显式开启。初值由配置统一维护，避免在代码里另设冲突常量。

```yaml
profile: ori2_room_a
mode: observe
live_input: false
capture:
  client_size: [1280, 720]
  target_hz: 60
  perception_hz: 30
  frame_queue_size: 1
  keyframe_hz: 2
  ring_seconds: 20
runtime:
  control_hz: 60
  rolling_window_ms: 200
  max_observation_age_ms: 100
  input_lease_ms: 150
  max_active_skills: 1
  max_candidates: 1
  landing_samples: 3
  target_stable_ms: 300
  max_same_edge_failures: 2
  no_progress_skills: 3
  max_failed_reviews: 2
  prefetch_margin_ms: 80
worker:
  url: http://127.0.0.1:8080/v1/chat/completions
  model: game-worker
  profile: qwen35_2b_q6_k
  enable_thinking: false
  context_tokens: 4096
  image_size: [640, 360]
  max_tokens: 32
  deadline_ms: 900
  max_inflight: 1
manager:
  provider: fixture
  model: gpt-6-luna
  effort: low
  recovery_effort: medium
  review_check_s: 30
  deadline_ms: 5000
  max_output_tokens: 1024
  max_inflight: 1
  automatic_retries: 0
budget:
  max_session_usd: 2.00
  max_calls_rolling_hour: 120
logging:
  timezone: Asia/Shanghai
  save_failure_clips: true
  save_full_session: false
```

`fixture` 为本项目需要实现的固定计划替身，接通后切换到 `openai_responses`。`deadline_ms` 从请求使用的观测采集时间计算，覆盖上下文构建、编码、推理与解析。模型迟到后即使新画面正常也要重新校验。已启动技能按自己的硬期限和新观测继续。900 ms 的初值只适用于仍可复核的平台意图，不用于瞬时按键。

### 12.2 Manager 请求构造参考

下面的 Python 函数只构造请求体，输入的图像已由调用者转换为 JPEG 数据 URL。示例固定于一个房间。生产代码需从当前可达图构造枚举，使用第 6 节规则组装 `instructions` 和 `context`，再校验跨字段关系 [S11]～[S13]。

```python
def manager_body(instructions, context, jpeg_urls, recovery=False):
    points = ["P0", "P1", "P2", "P3"]
    edges = ["E01", "E03", "E12", "E32"]
    fields = {
        "decision": {"type": "string", "enum": ["assign", "inspect", "done", "stop"]},
        "target": {"type": ["string", "null"], "enum": [*points, None]},
        "required_via": {"type": "array", "items": {"type": "string", "enum": points}},
        "allowed_edges": {"type": "array", "items": {"type": "string", "enum": edges}},
        "success": {"type": "string", "enum": ["stable_on_target", "observe", "end"]},
        "reason_code": {"type": "string", "enum": ["advance", "recover", "uncertain", "complete", "blocked"]},
    }
    schema = {"type": "object", "properties": fields,
              "additionalProperties": False, "required": list(fields)}
    items = [{"type": "input_text", "text": context}]
    items.extend({"type": "input_image", "image_url": url} for url in jpeg_urls)
    return {
        "model": "gpt-6-luna",
        "store": False,
        "reasoning": {"effort": "medium" if recovery else "low"},
        "max_output_tokens": 1024,
        "input": [{"role": "developer", "content": instructions},
                  {"role": "user", "content": items}],
        "text": {"format": {"type": "json_schema", "name": "stage_plan",
                            "strict": True, "schema": schema}},
    }
```

仅消费状态为 `completed`、无拒绝且恰有一份完整计划的返回值。对格式正确但不可达、跳过必经目标或企图重启封闭边的计划同样拒绝。本模板用结构化计划作单次返回；若扩展为函数工具，另行实现回执与结果事件，不把两套响应格式混用。

## 13. 费用与可观测性

### 13.1 Luna 预算

按核对日公开的 Standard 基础文本费率，输入每百万 token 0.10 美元、输出 0.50 美元 [S11]。以下假设每次含图片折算后的计费输入为 4,000 token，计费输出为 400 token，暂按上述单价演算，未计缓存读写差异、处理档位、区域或其他费用。实际结算取决于真实用量和对应费率。

单次示例为 `(4000 × 0.10 + 400 × 0.50) / 1,000,000 = 0.0006 美元`。

| 每小时真实调用数 | 等效平均间隔 | 每小时示例 | 10 小时示例 |
|---:|---:|---:|---:|
| 15 | 240 秒 | $0.009 | $0.09 |
| 60 | 60 秒 | $0.036 | $0.36 |
| 120 | 30 秒 | $0.072 | $0.72 |
| 240 | 15 秒 | $0.144 | $1.44 |

最后一行是压力估算，会超过当前每滚动小时 120 次的初值。30 秒是进度检查间隔，调用量应统计实际事件。普通与恢复请求分别统计。每次先预留保守费用，再用实际 usage 调整。若超时后暂时没有 usage，保留预留额并记录待核对，不当作免费。达到阈值后停止新付费请求。2 美元为应用层预算阈值，无法保证账单精确封顶。电费、硬件和 Codex 使用费用单独记录。

### 13.2 记录什么才能定位错误

所有运行时间差都用同一台机器的单调时钟，展示时间使用北京时间 UTC+8。每次试验单独保存运行清单，包括版本、模型哈希、能力、场景、起点、配置及实验组。

| 记录 | 必备字段 |
|---|---|
| `runs` | run_id、episode_id、版本、硬件、配置摘要、起止时间、最终状态 |
| `observations` | observation_id、采集时间、状态就绪时间、位置、追踪质量、关键帧引用 |
| `requests` | request_id、角色、候选版本、采集与发出时间、完整回复与校验时间、是否超时、usage |
| `skills` | command_id、起点、目标、起止帧、首个输入时刻、结果、原因及证据 |
| `events` | 计划切换、失效、预取、释放请求与确认、故障注入、人工接管 |
| `episodes` | 用户任务、完成检查点、总耗时、等待、接管、成本与判断依据 |

SQLite 用于按会话和命令查询，JSONL 保存按时间排序的事件，帧文件单独落盘。热路径使用有界队列。禁止在日志中写入密钥、完整认证头或截图的 Base64 请求体。每次试验结束生成一份汇总和失败索引。

## 14. 工程结构与开发排期

建议采用单一 Python 项目。下表是待创建的模块清单，便于分批提交和替换。

| 路径 | 功能 |
|---|---|
| `game_agent/cli.py`、`contracts.py` | 命令入口、配置与数据契约 |
| `capture/dxcam_source.py`、`perception/tracker.py`、`perception/geometry.py` | 截图、跟踪与坐标转换 |
| `profiles/ori2/` | 人工标定的场景、动作、能力和键位 |
| `planner/luna.py`、`planner/fixture.py` | 真实与固定 Manager，共用 Plan |
| `worker/qwen.py`、`worker/candidates.py`、`worker/rules.py` | 候选编译、视觉选择和规则基线 |
| `runtime/scheduler.py`、`runtime/guard.py`、`runtime/progress.py` | 调度、校验、去重与进度 |
| `skills/move.py`、`skills/traverse.py`、`skills/composite.py` | 本地反馈控制与验证 |
| `input/service.py`、`input/win32.py`、`input/fake.py` | 输入隔离、真实后端和内存替身 |
| `memory/store.py`、`telemetry/recorder.py` | 状态、历史与证据 |
| `evals/scenarios/`、`evals/runner.py`、`evals/report.py` | 试验矩阵、故障注入与报告 |
| `tests/`、`configs/`、`runs/` | 测试、配置与独立运行产物 |

### 14.1 按可验收的里程碑开发

| 阶段 | 预计开发日 | 具体交付与退出条件 |
|---|---:|---|
| P0 环境探测 | 0.5～1 | 游戏基线、截图样本、模型双图识别、首轮模型请求分布。没有输入权限 |
| P1 感知 | 1～3 | 在录像和真实只读窗口画出脚点、平台与速度，留出集误差报告可查 |
| P2 执行器 | 2～4 | 假输入故障测试、真实前台输入验证、走停跳与落地验证，先通过单项标准 |
| P3 Worker | 1～3 | 固定计划加 Qwen 选择、合法候选、超时和预取。能复现误落与候选失效 |
| P4 Manager | 1～2 | 接入 Luna、目标切换、路线复查、预算与完成账本 |
| P5 对照验收 | 2～4 | 两种模型、四组机制、故障测试、失败索引、持续运行报告 |

按一名熟悉 Python 与 Windows 调试的开发者配合 Codex 串行估算，首轮约 **8～17 个开发日**，不含扩展战斗、模型训练与跨游戏适配。若角色在强特效下无法可靠追踪，需另估检测器的数据与开发时间。

### 14.2 项目实现后的命令契约

这些命令是要求开发者实现的入口。第 4 节的环境命令和附录 A 的探针可以独立使用。

```powershell
.\.venv\Scripts\python.exe -m game_agent.cli doctor --config configs/ori2.yaml
.\.venv\Scripts\python.exe -m game_agent.cli observe --config configs/ori2.yaml
.\.venv\Scripts\python.exe -m game_agent.cli calibrate --config configs/ori2.yaml
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m game_agent.cli run --config configs/ori2.yaml --task T1 --group B --dry-run
.\.venv\Scripts\python.exe -m game_agent.cli run --config configs/ori2.yaml --task T1 --group D --manager openai_responses --live
.\.venv\Scripts\python.exe -m game_agent.cli report --latest
```

命令行显式覆盖同名配置。`--live` 仅对该次 `run` 设置交互模式和输入许可，运行时仍要确认场景标定、急停和目标前台状态。`--dry-run` 与 `--live` 互斥。`observe`、`doctor` 和离线评估不能加载真实输入后端。`--group D` 要求可工作的真实 Manager，未配置时明确失败，不能悄悄退回替身后声称双模型验证成功。

## 15. 对照实验与上线标准

### 15.1 先测局部，再测完整任务

1. **视觉通路检查**　先用附录 A 的左右位置探针。接着用真实的候选表和画面组成约 100 个有标签的决策样本，包含多个合理答案时标记可接受集合。按轨迹划分留出集，分别测常规和困难样本。
2. **同卡推理比较**　游戏持续运行，2B 与 4B 分时加载。每组预热 5 次，每种配置至少 30 次用于初筛。选定配置增加至 200 次以上并保留慢请求。分别比较单图加运动量、双图、预取开关。记录新图与重复图片的差异。
3. **控制技能测试**　每条基础移动边至少 30 次多起点尝试。成功要有画面证据。录像只能验证识别和决策，不能证明真正跳过去。
4. **完整任务对照**　每组先跑 5 次排除接线错误，正式比较每组每场景至少 20 次。使用相同存档、能力、起点列表、任务、摄像机配置和超时。组别顺序交错，复位偏差单列。
5. **持续运行**　通过后先测 10 分钟，再测 1 小时。8 小时作为后续长时目标，单独核算费用、日志空间、复位和人工接管。不要用短时结果外推。

| 组别 | 计划 | 选技能 | 用来回答的问题 |
|---|---|---|---|
| A | 固定任务与阶段规则 | 本地规则 | 同一控制器的基础水平如何 |
| B | 和 A 相同 | Qwen | 本地视觉决策在变化场景是否有收益 |
| C | Luna | Luna 直接选技能 | 旧版云端直接决策的等待与费用是多少 |
| D | Luna | Qwen | 双模型的完成率、等待和恢复是否值得额外复杂度 |

四组共用观测、可达图、候选过滤器、动作技能、终态判定和故障条件。C 的技能选择调用独立计入云端开销。A、B 也要能接收用户改目标事件。所有组报告触发预算上限的次数。另设固定按键回放作为最简单的参考项，不与能读取状态的 A 组合并。

**关键设计**　如果一个房间每次都只剩一条合法路线，完成率无法证明 Qwen 会选路。至少安排一个分岔场景，保留两条实际可走且代价不同的路线。用可见障碍、换起点或目标变化测试选择依据，统计“至少有两个非等待候选”的真实决策数量。

### 15.2 指标和阈值

| 指标 | 首轮验收目标 | 判定口径 |
|---|---|---|
| 基础技能 | 每条边至少 29/30 成功 | 落地可靠，未靠人工修复 |
| 整体任务 | 每个主场景至少 18/20 成功 | 规定时间内完成全部必经条件，人工接管计失败 |
| Worker | 选帧至合法结果 P95 目标 ≤ 500 ms | 同时报告无效、超时、过期和实际动作覆盖率。超标则降频或改用分岔调用 |
| 本地响应 | 可见事件被采集至首个纠正输入 P95 目标 ≤ 100 ms | 记录观测年龄与控制抖动，和输入到画面变化分开 |
| 安全与一致性 | 指定故障下旧命令执行、重复启动、失焦后新增按键均为 0 | 停止所需的松键事件单独计。记录释放延迟及其最大值 |
| 停止 | 急停或已检测失焦到释放确认 P95 目标 ≤ 100 ms | 心跳失效按租约和调度误差单列。若发生残留持键，直接停止扩大测试 |
| 资源 | 无 OOM、无推理进程重启 | 同卡游戏帧率和帧时间与游戏单跑基线比较，首轮以平均 FPS 下降不超过 15% 为目标 |

正式报告给出 P50、P95、样本数、失败原因、人工接管次数每小时、任务时长、预取命中率、空闲等待占比和每成功任务总费用。不能用成功请求的 P95 掩盖大批超时。单独列出请求总量、完整率、超时率、过期率。小样本 P99 只作观察。

**最终 2B 与 4B 选择规则。** 安全与资源门槛先通过。若两者都达到任务要求，默认保留 2B。若 4B 在两批独立变化场景都改善成功率或显著降低接管，且等待、游戏帧率与显存仍合格，可切到 4B。若差距只有 20 次中的一局，增加样本再定。要区分量化与规模影响，额外比较 2B Q4_K_M 和 4B Q4_K_M。

**是否保留双模型。** 优先看 D 对 B 的恢复与接管改善，再看 D 对 C 的等待和费用变化。若简单路线 A 表现最好，保留该场景的规则路径。若感知和控制本身失败，先修底层，再评估模型。

## 16. 必做的故障试验与诊断

| 注入条件 | 核心断言 |
|---|---|
| Worker 额外延迟 200、500、1000 ms | 过期结果丢弃，没有有效技能时不持键 |
| Manager 额外延迟 1、3、8 秒 | 控制循环无等待，超过期限后回复无法复活旧计划 |
| 候选返回时前序未结束，随后误落 | 候选保持待定，前序失败后被清空 |
| 同一响应重复送达，或两个请求都返回 a | 前者只执行一次，后者使用各自候选快照 |
| 目标在跳跃途中改变 | 撤销预取，按安全边界切换，急停仍能抢占 |
| 采集冻结但控制心跳继续 | 到观测有效期时释放，禁止伪造新时间戳 |
| 失焦、急停、控制进程退出 | 独立检查、松键回执、禁止自动复按 |
| 模型服务 OOM、只返回半段 JSON、磁盘满 | 明确失败原因，不产生半条可执行命令 |
| 窗口改变尺寸、重生或切换场景 | 旧几何与候选失效，稳定重定位后才能继续 |

### 如何排查一次误跳

先回放脚点和地标，看最后一次可靠定位是否正确。再查候选表里有没有正确路径。若没有，检查可达图、能力和过滤逻辑。若有但 Worker 选错，检查目标表达、图像分辨率和运动历史。若选对仍失败，比较回复到达、实际起跳与落地的时间戳，定位到过期校验、执行器参数或输入兼容性。每次修复都把原始失败片段和对应断言加入回归集。

## 17. 何时值得训练和迁移

| 瓶颈 | 优先动作 | 何时考虑训练 |
|---|---|---|
| 看不稳人物或平台 | 裁剪、标定、增加样本和姿态模板 | 有系统性误检时先训练小型视觉检测器 |
| Luna 给了不合理目标 | 改任务描述、完成条件和失败摘要 | 先用固定计划对照定位 |
| Worker 经常选错，而正确答案确实在候选表中 | 改标签、输入信息与视觉尺寸，对比 4B | 多轮留出集仍暴露相同错误时评估监督微调 |
| 选对技能但起跳晚 | 修本地时序、地标和运动参数 | 规则难以覆盖连续动作时再考虑模仿学习 |
| 只有延迟不足 | 降低上下文、压缩输出、精简候选、实测预取 | 更大模型可稳定指导小模型、且代价可接受时评估蒸馏 |

首版不依赖训练。若进入学习阶段，采集自行录制的单人游戏演示，记录任务、对齐的画面时间、能力、候选表、按键与结果。技能选择模型需要“画面与候选 → 正确选择”，动作模型需要“连续画面 → 带时间的动作”。不能把两类样本混作同一标签。用更强模型产生监督信号才属于相应的蒸馏路线。训练与评估按场景和录制会话隔离，保留人类验证与失败样本。

跨游戏时复用 Runtime、模型接口、回放、评估和输入生命周期。重新实现或标定角色探测、平台几何、动作语义、按键、能力与成功条件。可选第二个单人测试环境为 SuperTux 的自建短关 [S20]。迁移报告列明新增代码、标定工时和未参与调参的关卡成绩。

---

## 附录 A　独立的 Qwen 视觉通路探针

这是本稿中可以在项目开发前单独运行的 Python 程序。只读两张本地图片，仅请求 `127.0.0.1:8080`，不操作游戏，不调用云端。先完成第 4 节，准备两张同分辨率的 JPEG 或 PNG 截图，角色分别明显位于左半边和右半边。若镜头一直居中，选择两个不同的裁剪视野，让主角避开中线。将下段代码保存为 `probe_worker.py`。

```python
import argparse
import base64
import json
import math
import random
import time
from pathlib import Path

import httpx


def read_image(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    else:
        raise ValueError("请使用 JPEG 或 PNG 图片")
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")


def payload(url):
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": ["L", "R", "U"]}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    parts = [
        {"type": "text", "text": "图中可操作的白色精灵主角位于画面左半边(L)、右半边(R)还是无法确认(U)？只返回 choice。"},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    return {
        "model": "game-worker",
        "messages": [{"role": "user", "content": parts}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "screen_side", "strict": True, "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
    }


def classify(client, url):
    started = time.perf_counter()
    r = client.post("/v1/chat/completions", json=payload(url))
    r.raise_for_status()
    item = r.json()["choices"][0]
    msg = item["message"]
    if item.get("finish_reason") != "stop":
        raise ValueError("返回被截断或缺少正常结束标志")
    if msg.get("reasoning_content") or msg.get("reasoning"):
        raise ValueError("请检查非思考模式")
    obj = json.loads(msg["content"])
    if not isinstance(obj, dict) or set(obj) != {"choice"} or obj["choice"] not in ("L", "R", "U"):
        raise ValueError("返回不符合候选协议")
    return obj["choice"], (time.perf_counter() - started) * 1000


def percentile(samples, fraction):
    if not samples:
        return None
    return round(sorted(samples)[math.ceil(len(samples) * fraction) - 1], 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds 必须大于 0")
    urls = {"L": read_image(args.left), "R": read_image(args.right)}
    if urls["L"] == urls["R"]:
        parser.error("两张截图内容相同")
    jobs = ["L", "R"] * args.rounds
    random.Random(37).shuffle(jobs)
    samples, correct = [], 0
    with httpx.Client(base_url="http://127.0.0.1:8080", timeout=15.0, trust_env=False) as client:
        client.get("/health").raise_for_status()
        props = client.get("/props").raise_for_status().json()
        if props.get("modalities", {}).get("vision") is not True:
            raise RuntimeError("未检测到视觉支持，请检查 mmproj 与服务版本")
        for label in "LRLRL":
            classify(client, urls[label])
        for i, label in enumerate(jobs, 1):
            try:
                answer, ms = classify(client, urls[label])
                samples.append(ms)
                correct += int(answer == label)
                print(i, label, answer, round(ms, 1), "ms")
            except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as error:
                print(i, label, "ERROR", type(error).__name__, str(error)[:120])
    print(json.dumps({
        "requests": len(jobs), "valid": len(samples), "correct": correct,
        "errors": len(jobs) - len(samples),
        "p50_valid_ms": percentile(samples, 0.50),
        "p95_valid_ms": percentile(samples, 0.95),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

```powershell
.\.venv\Scripts\python.exe .\probe_worker.py .\left.png .\right.png --rounds 15
```

预热 5 次后正式发出 30 次请求，输出实际标签、模型选择、有效响应耗时、错误数和正确数。若始终输出同一侧或 U，先确认选图和视觉投影。耗时从构造请求到解析校验结束，图片预先读入和编码。两张重复图片可能命中缓存。此测量只用于验证通路，不能替代新的连续游戏画面、完整候选请求或真实控制延迟。

## 附录 B　可直接交给 Codex 的开发任务书

> 按本稿第 1～17 节实现 Windows 单人视觉游戏 Agent，首测为 Ori 2 一个小场景。采用 Luna Manager、本地 Qwen Worker、Action Executor 三层结构。先读现有目录和项目说明，在同一仓库内分阶段开发。
>
> **第一批提交** 实现配置、数据契约、候选快照、时钟、事件日志、假输入服务和独立的 Worker 探针。交付可启动的 doctor、observe、离线样本回放。首批不需要云端和真实键盘权限。给出如何采集、标注和复用真实样本的说明。
>
> **第二批提交** 实现 DXcam 采集、坐标变换、地标与角色追踪、人工标定、运动边、技能状态机和独立输入服务。实现急停、失焦、帧龄、心跳、版本与按键释放。先用假时钟和内存后端注入故障，再在真实单人窗口复验。
>
> **第三批提交** 接入本地非思考 Worker、短候选协议、预取和过期拒绝。先使用固定 Manager，随后接入 Luna 的结构化阶段计划、完成账本、复查与预算。所有模型输出均视为待验证的建议，所有输入由独立服务执行。
>
> **第四批提交** 实现第 15 节四组对照、2B/4B 比较和第 16 节故障测试。交付依赖锁、配置样例、运行说明、每次运行的 JSONL、可查询索引、失败证据与 Markdown 汇总。报告中区分仿真、录像、真实单机以及未验证项。
>
> 每批完成后运行对应验收，修复可复现失败。若开发环境没有 Windows、目标 GPU、游戏画面或 API 访问，继续完成可离线验证的模块并列出确切缺口。不得用模拟坐标、固定返回值或录像回放冒充真实交互成功。首版不训练模型，不在运行时自行改代码或替换参数。

## 附录 C　单次验收报告模板

```markdown
# Ori 2 试验报告

- 运行编号、北京时间、提交版本、配置哈希
- 游戏场景、能力、任务、起点集合、分辨率与目标窗口
- GPU、驱动、游戏基线 FPS、llama.cpp 构建号、模型与投影哈希
- 评估类型和实验组，标出真实模型、替身与输入后端

| 配置 | 场景 | 完成数/总数 | 接管次数 | 等待占比 | Worker P50/P95 | Manager P50/P95 | 显存峰值 | 游戏 FPS | API 费用 |
|---|---|---|---|---|---|---|---|---|---|
| 待测 | T1 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

- 过期执行、重复启动、残留持键、急停释放、失焦释放及对应故障证据
- 请求总量、超时、过期、非法返回、预取命中、带多个合法候选的决策数
- 失败原因排序、代表性片段、影响范围、下一项修复和复验结果
- 结论与限制，标明通过、未通过、未测和不适用
```

## 附录 D　资料与版本依据

设计基线为用户提供的三层架构图与原 `luna_game_agent_implementation_plan.md`。下列材料用于核对模型、工具与平台事实。文中的项目目录、控制时限、预算示例、实验阈值、开发天数和模型优先级为本方案的工程选择。

| 编号 | 资料 | 核对内容 |
|---|---|---|
| S1 | [Lumine 2 论文](https://arxiv.org/html/2612.02332v1) | 第 3、6 节，动作分块、思考、历史管理和性能测量 |
| S2 | [Lumine 2 官方仓库](https://github.com/LumineResearch/Lumine2) | 模型、硬件要求与运行结果 |
| S3 | [Qwen3.5-2B 模型卡](https://huggingface.co/Qwen/Qwen3.5-2B) | 多模态输入与默认模式 |
| S4 | [Qwen3.5-4B 模型卡](https://huggingface.co/Qwen/Qwen3.5-4B) | 非思考模式设置 |
| S5 | [Unsloth 2B GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/main) | 2B 量化文件及视觉投影 |
| S6 | [Unsloth 4B GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/main) | 4B 量化文件及视觉投影 |
| S7 | [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) | Windows CUDA 构建与 DLL |
| S8 | [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) | 下载指定文件 |
| S9 | [llama-server 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | 服务参数、视觉输入与约束输出 |
| S10 | [llama.cpp 多模态部署](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) | 匹配 GGUF 与 mmproj |
| S11 | [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) | 模型名、图片、推理设置与基础费率 |
| S12 | [OpenAI 视觉输入](https://developers.openai.com/api/docs/guides/images-vision) | 图片请求与使用量 |
| S13 | [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) | Responses API 结构化计划 |
| S14 | [Codex SDK](https://developers.openai.com/codex/sdk/) · [App Server](https://developers.openai.com/codex/app-server/) | 代码任务自动化和客户端集成 |
| S15 | [Ori 2 官方 Steam 页面](https://store.steampowered.com/app/1057090/Ori_and_the_Will_of_the_Wisps/) | 单人测试环境 |
| S16 | [OpenCV 模板匹配](https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html) | 局部模板匹配 |
| S17 | [DXcam](https://github.com/ra1nty/DXcam) | 新帧、区域采集与帧缓冲 |
| S18 | [Microsoft SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) | 权限、返回值和输入事件 |
| S19 | [提示词缓存](https://developers.openai.com/api/docs/guides/prompt-caching) · [时延测量](https://developers.openai.com/api/docs/guides/latency-optimization) | 缓存命中与延迟统计 |
| S20 | [SuperTux 官方 Steam 页面](https://store.steampowered.com/app/1572920/SuperTux/) | 单人及关卡编辑器 |
