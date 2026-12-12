# Windows 本机验收与复现（不训练）

环境：Windows 11 x64 build 26300、Python 3.11.9、NVIDIA RTX 4060 Ti（8188 MiB、驱动 617.14、计算能力 8.9）。默认 `observe`、fixture Manager、FakeInput；没有发送实际游戏或桌面输入，没有调用付费接口。

| 检查 | 已取得的证据 | 不代表 |
|---|---|---|
| Windows DXGI Desktop Duplication | 320×240 采集取得两帧不同的实际单调时钟时间戳；重复轮询没有更新时间戳；不保存或上传桌面像素 | 已标定游戏窗口、WGC 可用或在线闭环 |
| 本机 CUDA 视觉推理 | 单图 640×360，Qwen3.5-2B Q4_K_M + F16 视觉组件，合成左右目标 9/9；最新复测首请求 397.83 ms，8 次热态 p50 319.30 ms、p95 360.73 ms（最近秩），8/8 在 900 ms 内；服务日志确认 25/25 层和视觉后端用 CUDA | 真实任务精度、长期 p95、游戏反馈或 LoRA 显存 |
| 数据、回放和 Guard | 合成视频 → 帧索引 → 回放 → 识别测试警告并停机；用模拟 Win32 替身测试部分释放、失焦和过期。三组素材的合成导入、审核、冻结也已跑通 | 已完成 500 条真实人工标签或真实输入释放 |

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

## Windows 桌面观察台

1. 双击 [启动观察台](../start-observer.cmd)，或在项目目录运行 `& $py -m game_agent_harness.observe_desktop`。不需要浏览器，也不会接管键鼠。
2. 观察台会列出带标题的可见窗口。选择目标窗口后会按窗口客户区填入主输出坐标，点「截取一帧」即可预览；窗口列表可刷新，坐标仍可手动调整。窗口移动后刷新列表再截图。无法枚举窗口时，可手动输入坐标。DXGI采集仍是桌面区域裁剪，不读取游戏进程或隐藏状态。
3. 预览区域正确、没有敏感内容时，点「分析当前帧」。模型由观察台按需启动，首次需等权重加载；关闭观察台时会停止它。也可点「分析录像…」，选择授权的本地 MP4/AVI/MKV，应用会在开头约 0、2、4、6、8 秒的位置抽样，自动分析最多五帧。结果可清空。这些都是画面分类，不是技能执行或正式带时间戳评估。

截图只保留在观察台内存中；点击分析才把当前帧发给仅绑定 `127.0.0.1` 的模型服务。默认无需单独启动服务；高级用户可显式指定 `--worker-url` 复用已运行的本机服务。不录屏、不做场景标定。观察台当前以《冒险岛》为画面分类目标，不接入在线游戏控制流程。不要截取登录、聊天、账号或验证码画面。桌面交互回归使用合成帧，实际《冒险岛》画面尚待验证。

## 通用实时只读决策链验收

`live-observe` 按所选可见窗口运行实时 DXGI 抓帧 → Manager 生成阶段计划 → 本地 Qwen 接收当前图片和候选 → Runtime/RiskGuard → FakeInput → 下一帧反馈。窗口和技能候选由参数及场景 YAML 提供，默认不会发送 OS 输入。当前 MapleStory N 通用候选仅用于链路验收，左右移动和跳跃尚未做游戏场景标定，FakeInput 也不代表角色实际执行。

Windows PowerShell 中先启动本地 Qwen 服务，再启动实时观察链。首次测试使用 fixture Manager，不需要 API Key：

```powershell
& $py -m game_agent_harness live-observe `
  --config configs/ori2.yaml `
  --game-overlay configs/maplestory_window_observe.yaml `
  --scene-config configs/scenes/maplestory_n_generic.yaml `
  --window-title "MapleStory" --ticks 30 --duration-s 60 `
  --log-file reports\maplestory-live-observe.jsonl
```

目标窗口必须保持前台。窗口列表从标题过滤，窗口客户区会自动用于 DXGI 截取。Qwen 推理阶段把帧新鲜度预算扩展至模型请求期限加 250 ms，输入租约仅覆盖同一 FakeInput 验收链；未来真实输入链仍需单独实现推理后新帧复核。

要用 OpenAI Responses API 规划端，在项目根目录创建本地 `.env` 并设置 `OPENAI_API_KEY`、`MANAGER_MODEL`，兼容代理可再设置 `OPENAI_BASE_URL`。通过 `--manager-provider openai --allow-cloud-manager` 显式启用。此规划端收到场景结构化状态和目标，不收到截图；截图只发送给本地 Qwen Worker。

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
  --require-experiment-500 --manifest-sha256 $RecordedManifestSha256 --split validation `
  --model-label qwen35_2b_q4_base --run-id base_v1 `
  --save-predictions reports\base_v1.jsonl --output reports\base_v1.md
```

正式门槛：500 条有来源与人工审核记录的样本；按原始来源等约束成组，训练集 380–420 条、验证集和测试集各 40–60 条，三个分割各自至少有一条多候选样本。无法同时满足时补采独立素材，不拆同源组。一般冒烟评估不要当作正式基线。报告、SFT 导出和训练输出必须放在冻结目录之外，不能改动已冻结的文件列表。没有授权素材、原始会话分组和人工标签前，不能生成可信基线。本次未运行模型训练、真实 OS 输入或云端 API，不能验收微调后的部署对照。
