# V3.0 开发路线与实际状态

本次进展：**V3.0 全量代码层模块、数据采集/CSV 审核/GPU LoRA 训练入口、实操手册与统一 CLI 已实现并通过 49 项 `pytest` 自动化验证**（涵盖配置校验、核心协议、`RiskGuard` 9 项故障矩阵、`FakeInput` 与 Win32 `SendInput` 适配器及输入层频次/速度安全熔断、`Runtime`、`LlamaCppWorkerClient`、`OpenAIManagerClient` 与预算限流、离线/Windows 纯视觉采集与通用 YAML 场景感知/OpenCV 模板匹配/风险检测、JSONL 脱敏日志与留证、`INPUT_VARIATION` 算法仿真、`skill_choice_v1` 视频抽帧/截图导入/CSV 审核/冻结/离线评估/GPU LoRA 训练脚本及 `python -m game_agent_harness` 统一 CLI）。Windows 实机抓屏、真实 `SendInput` 交互、GPU/Qwen 推理与 LoRA 训练实跑、真实 500 条游戏素材及云端 Manager 真实 API 压测仍明确标为**未测**。执行步骤见 [EXECUTION_WORKFLOW.md](EXECUTION_WORKFLOW.md)，实操步骤见 [COLLECT_AND_TRAIN_GUIDE.md](COLLECT_AND_TRAIN_GUIDE.md)，统一验收见 [REQUIREMENTS.md](REQUIREMENTS.md)。

## P0 — 协议、约束与硬件探测

- [x] 实现配置加载与跨字段校验；历史V2冲突项以V3为准。（`game_agent_harness/config.py`，`test_config.py` 通过）
- [x] 定义技能选择样本、候选快照、Guard代次、假输入及单调时钟协议。（`contracts.py`、`clock.py`、`input_service.py`）
- [ ] 记录准确GPU/驱动/精度能力，验证6GB或8GB候选模型。（未测：缺目标 GPU 环境）
- [ ] 运行现有Ori 2只读探针；实现通用任务样本评估前，不把该探针用于冒险岛验收。（未测：缺本地 llama.cpp 与截图）
- [ ] 检查纯视觉后端和依赖；禁止目标内存、注入/Hook、封包和反作弊规避路径。（配置层静态拦截与白名单已实现；Windows DXcam/WGC 实机采集未测）

退出：可读本地图像并取得有效模型输出；环境和协议可复现，默认无真实输入、无付费Manager。

## P1 — 500 条最小数据链路

- [ ] 实现离线视频/非注入画面素材导入、抽帧、来源和时间记录。
- [ ] 用播放器与标注表构建候选快照和人工审核选择；不开发Dataset Studio。
- [ ] 形成500条同一任务族的 `skill_choice_v1` 样本；包含多候选、等待、停止和恢复。
- [ ] 校验图像/标签、去重、按源会话分组近似400/50/50，冻结测试集及哈希。（工具链 `game_agent_harness/dataset.py` 已实现并在合成夹具通过测试；真实 500 条数据待采集）
- [ ] 导出可被官方视觉训练器加载的Dataset；验证图片确实解码进入模型输入。（`to_vision_sft_record` 与统一序列化器已实现；真实训练器加载待 P2 实机验证）

退出：真实500条及manifest/splits可复核；源会话不跨分割、无未来结果泄漏。YOLO/SAM2均不是退出条件。

## P2 — 基线、试训与一次 LoRA

- [ ] 固定输入模板，测同规格未训练模型的验证集基线。
- [ ] 独立训练环境，记录原始checkpoint/revision、processor和依赖。
- [ ] 在目标设备运行20–50个含反向/优化器更新的step，检查掩码、loss、显存、保存重载。
- [ ] 从干净base/新Adapter运行约400条训练集，用验证集选版本。
- [ ] 对冻结后的原模型/LoRA在独立测试集比较，报告有改善/无改善/证据不足。
- [ ] 若需部署，导出GGUF与匹配视觉组件，再同量化复验。

退出：一次真实训练和同条件对照可重现。0.8B降档须有0.8B基线；6GB未通过不能宣称可训练。无改善时保留原模型继续P3，不强制使用LoRA。

## P3 — 反馈运行与 RiskGuard

- [ ] 实现OS截图、标定、状态估计、短技能和唯一活动命令。
- [x] 假输入先验证急停、租约、失焦、帧龄、代次及部分释放失败。（`risk_guard.py`、`input_service.py`、`test_risk_guard_matrix.py` 9 项故障矩阵全通过）
- [x] 可见警告/验证/未知界面触发暂停；不自动处理验证或自动恢复。（`RiskGuard.evaluate_tick` 与 `manual_rearm` 已验证）
- [x] 实现候选选择与执行结果反馈；不同起点、目标、误落后重建路线。（`runtime.py` 离线闭环与失败边封闭已验证；实机视觉反馈待接 OS 采集）
- [x] Guard必须先关许可并请求释放，再取消/留证，不等待云端。（`RiskGuard.trigger_stop` 关键路径顺序与写盘/取消故障测试通过）
- [ ] 许可环境通过短任务实测；冒险岛离线配置不能启用真实输入。

退出：停止故障矩阵与受控任务有证据；不能以录像选择率代替真实任务成功率。首版预取关闭、随机策略关闭。

## P4 — 可插拔 Manager

- [ ] 在fixture不足的场景接真实provider/model，核查权限、图片和结构化输出。（`game_agent_harness/manager.py` 可插拔 OpenAI 客户端已实现并通过桩传输测试；真实云端 API 待配置 `.env` 后实测）
- [ ] 按模型支持情况设置reasoning；用同任务测延迟、有效率与费用。（按环境变量可选发送 `reasoning` 已实现；真实延迟与费用未测）
- [x] 处理计划更新、调用预算、超时与迟到结果；Guard拥有最终否决权。（`budget.py` FR-10 预算预留/超时不免费、`manager.py`、`test_manager_and_e2e.py` 通过）

退出：真实云端报告与fixture分开；选定模型有实际依据，不绑定某个系列名或旧费率。

## P5 — 可选增强与完整回归

- [ ] 只有明确瓶颈时引入YOLO/SAM2，记录人工标注节省或感知误差收益。
- [ ] 恢复V2的A/B/C/D同底层对照，云端组使用当前配置的Manager。
- [ ] 按需测试0.8B/2B、Q4/Q6、多图/单图或预取，一次只改变可解释变量。
- [ ] 离线或自建沙盒可加固定种子的起点/等价候选扰动；停止规则不随机。
- [x] 按 [输入算法补充](INPUT_VARIATION.md) 实现可选 FakeInput 曲线/时间变化实验；验证边界、事件配对、期限和停止优先，精确技能保持 locked。（`game_agent_harness/input_variation.py`、`test_input_variation.py` 通过）
- [ ] 通过短任务后测10分钟、1小时；失败样本回流到新训练版本，既有测试集仍隔离。

退出：保留哪些组件以收益和成本决定；不以拟人程度、未封号时长或架构相似度验收。

## 本次提交已经交付的材料

- V3.0主规格、500条规范、风险检测与逐步执行流程。
- 同步README、AGENTS、需求、路线、评估模板和配置契约。
- 原V2保留并标为历史版本；原只读探针继续存在。
- 后续补充鼠标轨迹与键盘间隔的公式、伪代码和实施流程；输入仿真代码仍未实现。
- 全量代码层、采集/训练工具与手册：`pyproject.toml`、`configs/scenes/ori2_room_a.yaml`、`docs/COLLECT_AND_TRAIN_GUIDE.md`、`game_agent_harness/{__main__,cli,clock,contracts,config,input_service,win32_input,risk_guard,runtime,budget,manager,worker,capture,perception,logging_store,input_variation,ingest,dataset,evals,training}.py` 及 `tests/test_*.py`（macOS 本地 Python 3.9.6 `.venv` 下 `pytest` 49/49 通过；Windows / Python 3.11 依赖锁定、GPU/Qwen 推理与 LoRA 实训、真实 500 条数据、真实云端 API 延迟/费用及实机交互仍未测）。

数据、训练、Runtime、Guard及硬件成绩仍待实现/实测，以上勾选项不能随文档合并而自动完成。开发排期按阶段实际障碍更新，不承诺固定14天或固定训练分钟数。
