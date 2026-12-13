# Windows 本机验收与复现（不训练）

环境：Windows 11 x64 build 26300、Python 3.11.9、NVIDIA RTX 4060 Ti（8188 MiB、驱动 617.14、计算能力 8.9）。下表为初次检查，采用默认 `observe`、fixture Manager、FakeInput，未发送真实输入或调用付费接口。后续独立桌面键鼠测试单列。

| 检查 | 已取得的证据 | 不代表 |
|---|---|---|
| Windows DXGI Desktop Duplication | 320×240 采集取得两帧不同的实际单调时钟时间戳；重复轮询没有更新时间戳；不保存或上传桌面像素 | 已标定游戏窗口、WGC 可用或在线闭环 |
| 本机 CUDA 视觉推理 | 单图 640×360，Qwen3.5-2B Q4_K_M + F16 视觉组件，合成左右目标 9/9；最新复测首请求 397.83 ms，8 次热态 p50 319.30 ms、p95 360.73 ms（最近秩），8/8 在 900 ms 内；服务日志确认 25/25 层和视觉后端用 CUDA | 真实任务精度、长期 p95、游戏反馈或 LoRA 显存 |
| 数据、回放和 Guard | 合成视频 → 帧索引 → 回放 → 识别测试警告并停机；用模拟 Win32 替身测试部分释放、失焦和过期。三组素材的合成导入、审核、冻结也已跑通 | 已完成真实数据集审核或真实输入释放 |

本机证据位于 [DXGI 元数据报告](../reports/windows-capture-20261212-152058/capture-check.json)、[视觉自检报告](../reports/windows-local-worker-20261212-152222/worker-smoke.json)、[CUDA 加载日志](../reports/windows-local-worker-20261212-152222/llama-server.log) 与 [Windows 回归结果](../reports/windows-acceptance-20261212/tests.xml)（207 项通过；`pip check` 无依赖冲突）。报告、模型、工具不进 Git；换机复验会生成自己的报告。

## 复现

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip check
& $py -m pytest -q --basetemp reports\pytest-tmp
& $py -m game_agent_harness doctor
& $py -m game_agent_harness capture-check --region 0 0 320 240 --timeout 5
& $py scripts\local_worker_smoke.py --output-dir "reports\my-local-smoke-$(Get-Date -Format yyyyMMdd-HHmmss)" --runtime-replay
```

采集所在 Windows 会话必须拥有可见桌面；静止桌面可能没有两帧独立更新，可手动在捕获范围内做普通界面更新后重试。自检脚本创建临时合成 PNG，只发送至自己启动的环回服务，并在退出时关闭服务；不会读取桌面。`doctor` 的 `cuda_available` 在训练依赖探测段属于 PyTorch，运行环境没有安装 torch，因此不等于 llama.cpp 无法用 CUDA。

已验证工件 [llama.cpp b12977 / CUDA 12.4 Windows](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)（提交 `1579b0254`）与 [固定 GGUF 修订](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae)：

| 工件 | SHA-256 |
|---|---|
| llama.cpp CUDA 12.4 Windows x64 ZIP | `0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591` |
| CUDA Windows x64 runtime ZIP | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |
| Qwen3.5-2B-Q4_K_M.gguf | `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223` |
| mmproj-F16.gguf | `7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7` |

## 独立桌面键鼠自检

从 [工作台](../start.cmd) 打开「窗口任务 → 独立键鼠自检」。默认只预检。勾选本次启用真实键鼠并确认后，脚本会在专用测试窗口真实移动指针、发送左右方向键并单击指定测试区域。只检查启动环境时，在项目根目录执行第一条命令。第二条命令显式启用测试窗口的真实输入。

```powershell
py.exe -3.13 -I -S -B -X utf8 scripts\input_host.py --preflight
py.exe -3.13 -I -S -B -X utf8 scripts\input_host.py --live-input
```

桌面入口独立使用本机普通用户版 Python 3.13 及 [锁定依赖](../requirements-input-win-py313.lock)，不加载模型或访问网络。主工程仍使用 Python 3.11。新电脑已有 64 位 Python 3.13 和 Tk 时，首次安装单独运行以下命令。

```powershell
py.exe -3.13 -I -m pip install --only-binary=:all: --target bin/input-py313 -r requirements-input-win-py313.lock
```

[输入进程](../game_agent_harness/task_input.py)只存活于本次会话，使用父子进程私有管道。预检只启动探测进程并核对依赖，不打开输入后端。实际会话会再次核对输入进程的 PID 和完整性级别。默认只接受 0x2000。仅在明确许可的单人环境中，调用方显式传入 `allow_high=True` 才可接受已处于 0x3000 的进程。没有自动提权、修改文件安全标签或安装系统服务的步骤。自检不接受高完整性。直接使用主工程 CLI 时，子进程沿用启动主工程的解释器，低完整性环境会提前退出。桌面自检入口不会改变其他程序的启动方式。

启动自检只请求一次前台焦点。必要时在 45 秒内点一下窗口空白处并松开键鼠。窗口和焦点稳定后自动执行。按 F12、关闭、移动窗口、切走或打开系统菜单会停止测试。控制端断开时，仍存活的工作进程会撤销许可并提交松键。工作进程自身异常退出时无法确认释放。

在 `reports/desktop_input_*.json` 分别核对窗口事件、DXGI 指示灯、鼠标位置、松键账本和 `worker_close`，报告不存桌面图片。本机报告 `reports/desktop_input_571baa66263e.json` 显示 7 项均通过。光标从窗口外进入画布时，Tk 可能发送 Enter，画布内移动则能收到 Motion。两种情况都要求系统和窗口事件报告的落点完全匹配。测试结果仅覆盖专用窗口。

## MapleStory N 窗口验收记录

以下为迁移前的历史记录。2026-12-12 [工作台](../start.cmd)「窗口任务 → 冒险岛 N 任务」 改用 [桌面解释器](../scripts/maple_host.py) 和 `bin/input-py313` 依赖，默认只读。原离线回放配置不变。只读决策与实测使用同一套任务参数和本地视觉模型。前台窗口及小地图均识别成功，右方向键未产生可确认的移动，已停在第一步。测试结果见 [路线图](ROADMAP.md)。不得从系统接受事件推断游戏接受输入或判定失败原因。

## 网易云音乐键鼠复测

2026-12-12 本机项目目录下的解释器及虚拟环境继承了低完整性标签。即使从资源管理器启动，运行时仍为 0x1000。普通用户版 Python 3.13 和网易云音乐均为 0x2000。[微软的 SendInput 说明](https://learn.microsoft.com/zh-cn/windows/win32/api/winuser/nf-winuser-sendinput)列出了跨完整性级别限制。启动器不会更改权限或请求管理员身份。输入服务在沙盒自检和其他真实输入会话中均检查自身级别。通过预检后也需要检查目标反馈。

[工作台](../start.cmd)「窗口任务 → 网易云音乐检查」提供本机搜索测试，使用 Windows 的 `py.exe -3.13`，不更换主工程的 Python 3.11。默认进行只读预检。勾选本次启用真实键鼠并确认后，会在 1321×940 的浅色网易云窗口内尝试点击空白搜索框，输入“晴天”并回车。切走或按 F12 可停止。搜索框已有文字时请先清空。报告只记录投递和像素变化，需核对搜索结果。播放操作已另行实测，脚本不自动切歌。

独立依赖仅装在本机报告目录。若已清理该目录，可在项目根目录恢复。

```powershell
py.exe -3.13 -m pip install --only-binary=:all: --target reports/music_deps313 Pillow==13.0.0 numpy==2.5.5
```

## Windows 桌面观察台

1. 双击 [start.cmd](../start.cmd)，进入「工具箱 → 画面观察」。也可在项目目录运行 `& $py -m game_agent_harness.workbench`。此分区不会接管键鼠。
2. 观察台沿用首页选定的窗口。点「重新捕获」可刷新窗口和客户区。点「截取一帧」后请在倒计时结束前切回目标窗口，程序会核对前台和坐标。需要固定区域时点「手动坐标」。DXGI采集仍是桌面区域裁剪，不读取游戏进程或隐藏状态。
3. 预览区域正确、没有敏感内容时，点「分析当前帧」。模型由观察台按需启动，首次需等权重加载；关闭观察台时会停止它。也可点「分析录像…」，选择授权的本地 MP4/AVI/MKV，应用会在开头约 0、2、4、6、8 秒的位置抽样，自动分析最多五帧。结果可清空。这些都是画面分类，不是技能执行或正式带时间戳评估。

单帧和实时观察都只使用本地模型，支持 `--worker-url`。避开登录、聊天、账号和验证码画面。

## 通用实时只读决策链验收

`live-observe` 按所选可见窗口运行实时 DXGI 抓帧 → 本地测试计划 → 本地 Qwen 接收当前图片和候选 → Runtime/RiskGuard → FakeInput → 下一帧反馈。窗口和技能候选由参数及场景 YAML 提供，默认不会发送 OS 输入。当前 MapleStory N 通用候选仅用于链路验收，左右移动和跳跃尚未做游戏场景标定，FakeInput 也不代表角色实际执行。

Windows PowerShell 中启动实时观察链。未传 `--worker-url` 时，命令会按需启动仓库内的本地 Qwen 服务，并在命令结束后关闭服务。首次测试使用 fixture Manager，不需要 API Key：

```powershell
& $py -m game_agent_harness live-observe `
  --config configs/ori2.yaml `
  --game-overlay configs/maplestory_window_observe.yaml `
  --scene-config configs/scenes/maplestory_n_generic.yaml `
  --window-title "MapleStory" --ticks 30 --duration-s 60 `
  --log-file reports\maplestory-live-observe.jsonl
```

目标窗口必须保持前台。标题匹配多个窗口时，先用 `--select-window` 查看编号，再指定 `--window-hwnd`。移动、失焦或最小化后，实时观察会等待并重新建立采集，默认等待 30 秒。详见[工作台说明](WORKBENCH.md)。Qwen 推理阶段把帧新鲜度预算扩展至模型请求期限加 250 ms，输入租约仅覆盖同一 FakeInput 验收链；未来真实输入链仍需单独实现推理后新帧复核。

需要 Sol 和 Luna 时，请使用[窗口任务](MAPLE_LEVELING.md)，在根目录的本地 `.env` 中配置密钥。网页检索需要额外授权。实时观察入口只运行本机诊断。

通用框架复用 `live-observe`、`AgentRuntime`、`RiskGuard`、Qwen Worker 和输入服务。新增游戏需提供自己的候选/技能白名单、感知或人工标定、风险画面模板及结果验证规则。不能直接把 MapleStory N 的候选当成其他游戏的适配。

## 有授权素材后

```powershell
& $py -m game_agent_harness dataset extract-video --video demo.avi --output-dir data\raw --session-id demo01 --source-group-id original01 --fps 25
& $py -m game_agent_harness run --frame-index data\raw\frame_index.demo01.episode_001.json --ticks 30
```

视频回放用解码的 PTS 在虚拟时钟中保留间隔；这不证明与原始输入事件对齐。截图回放要求 `dataset ingest-images --capture-times-json` 的已知单调时间；没有映射的截图可登记，但名义间隔不能作为决策时刻。回放检查图像路径、尺寸与哈希；没有标定配置时只提供观察/送审候选。示例 Ori 2 场景不是实测标定，无实际模板时无法识别未注册的风险画面。使用经过审查的场景参数后，可加 `--scene-config`；整个 `run` 命令仍只使用 FakeInput。带主动候选的回放要保留足够密集的实测帧（例如约 25 fps）；帧间隔过长会让租约或技能期限到期并停机，而不是插造心跳。Worker 用真实墙钟拒绝超时结果；这不保证服务端计算立即终止。回放时钟不因请求耗时推进，因此离线回放不能证明真实采集到决策的端到端时延。

按 [人工审核手册](COLLECT_AND_TRAIN_GUIDE.md) 分别核对安全、决策时间、候选快照和答案，保留原始录制分组。冻结后单独记录 `manifest.json` 的 SHA-256。正式基线要求每个划分均有真实多候选样本。

要运行冻结集评估，可在独立终端前台开启只绑定回环的服务（不要发布到网络；完成后 `Ctrl+C` 关闭）：

```powershell
# 仅对当前终端清除可能覆盖服务器设置的 llama.cpp 环境变量。
Get-ChildItem Env:LLAMA_ARG_* | Remove-Item
& .\bin\llama-b12977-cuda124\llama-server.exe `
  -m .\models\qwen35-2b\Qwen3.5-2B-Q4_K_M.gguf `
  --mmproj .\models\qwen35-2b\mmproj-F16.gguf `
  --host 127.0.0.1 --port 8080 --alias game-worker --reasoning off `
  --no-agent --no-ui --no-ui-mcp-proxy --cors-origins localhost --no-cors-credentials `
  -ngl 99 -c 4096 -np 1
```

在项目终端把冻结时独立记录的 64 位 SHA-256 十六进制值赋给 `$RecordedManifestSha256`，再运行未训练模型的验证集基线：

```powershell
& $py -m game_agent_harness eval run-worker --curated-dir data\curated\v1 `
  --manifest-sha256 $RecordedManifestSha256 --split validation `
  --model-label qwen35_2b_q4_base --run-id base_v1 `
  --save-predictions reports\base_v1.jsonl --output reports\base_v1.md
```

默认评估所选分割，报告标记为本地模型离线诊断。复现 500 条专项基线时，在上面的命令中加上 `--require-experiment-500`。该选项要求提供清单哈希，核对 500 条样本及来源记录、训练集 380–420 条、验证集和测试集各 40–60 条，并检查三个分割各自至少有一条多候选样本。

报告、SFT 导出和训练输出必须放在冻结目录之外，不能改动已冻结的文件列表。没有授权素材、原始会话分组和人工标签前，不能生成可信基线。微调后的部署对照仍待验收。
