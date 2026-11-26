# Checking the Geometry of Generated 3D Scenes

从已知几何生成图片，通过 GPT-6 Astra Responses API 重建场景，再检查输入匹配、未见视角和真实几何。支持单次重建和两轮渲染反馈。**`sanity/` 与 `demo` 始终是人工对照；真实模型结果以独立 trial 目录中的 API 调用记录、原始响应和完成状态为准。**

## 当前范围

- 基础实验 3 个确定性场景：无遮挡、部分遮挡、单视图深度歧义；另有 4 个专门检验反馈的复杂布局。
- 基本图元：轴对齐长方体、球、沿 Z 轴的圆柱；每场景 0–8 个对象。
- 已知正交相机；单视图为 front，多视图为 front / right / top；另有 6 个各组共享的测试视角。
- Blender Cycles **CPU**，256×256，8 samples，固定 seed=42，关闭降噪和自适应采样。
- 纯色自发光材质、透明背景，无地面、阴影、纹理。对外输入包在白色背景上合成。
- 几何计数、对象匹配、位置/尺寸、空间关系、整体轮廓与颜色区域 IoU。旧实验 V1 的颜色匹配保留；V2 完全按位置/尺寸匹配，颜色另评。
- 可独立运行的反馈命令，只读取公开观察包和当前候选。
- 本地 HTML 报告、PNG 对照图、逐视角指标和渲染日志。
- GPT-6 Astra 图像输入、严格 JSON Schema 输出、固定轮数迭代、原始 API 记录与独立模型实验报告。

第一版特意固定相机、光照和物体旋转，集中检查数量、相对位置、尺寸和深度；这些结果不能直接推广到真实照片或任意形状。

## 安装与复现

需要 Python 3.9+ 和 Blender 4.5 LTS。当前开发机为 Apple Silicon macOS；Blender 可放在项目内，无需全局安装。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/bootstrap_blender.py
.venv/bin/python -m scenario_checker doctor
.venv/bin/python -m pytest -q
```

安装脚本固定下载 Blender 4.5.15，并校验官方 SHA-256，复制到 `.tools/Blender.app`。其他系统请自行安装 Blender，然后设置 `BLENDER_BIN` 为可执行文件路径。`requirements.lock` 固定本次验证的 Python 包版本。

创建新试验并运行人工对照：

```bash
.venv/bin/python -m scenario_checker prepare --output runs/my-pilot
.venv/bin/python -m scenario_checker demo --dataset runs/my-pilot
```

然后打开 `runs/my-pilot/report.html`。目录必须是新目录，程序不会覆盖已有实验。`prepare` 渲染 27 张参考图；`demo` 渲染 7 个人工候选、共 63 张图。

## 数据目录与信息边界

```text
runs/my-pilot/
  protocol.json                  # 私有实验协议，包括测试相机
  ground_truth/                  # 私有真实几何
  reference/                     # 私有全部参考图与 .blend 文件
  observations/
    single/sample_001/           # 可交给模型：仅 front、相机参数、提示词
    multi/sample_001/            # 可交给模型：仅 front/right/top、参数、提示词
  sanity/                        # 人工对照的候选、渲染、指标
  overview.png
  ambiguity.png
  report.html
```

**只把某个 `observations/.../sample_.../` 目录的文件交给重建模型，不要把整个仓库作为重建模型的工作目录。** 当前 API 适配器逐项构造输入，仅发送公开参数和指定图片，`tools=[]`、`store=false`，不使用服务端会话历史。模型没有工作目录访问能力。手动调用 `evaluate` 默认标记 `model_experiment: false`；提供并校验完成的 API 调用记录及候选哈希后才标记为模型输出。

sample_001/002/003 分别对应 01_separated/02_occlusion/03_depth_ambiguity；对应关系仅在评测端使用。公开包不含场景类别、真实对象数量或真实对象参数。

反馈命令没有 `--dataset` 参数，只能使用公开包和当前候选：

```bash
.venv/bin/python -m scenario_checker feedback \
  --observation runs/my-pilot/observations/single/sample_003 \
  --candidate runs/my-pilot/sanity/candidates/depth_wide_before.json \
  --output runs/my-pilot/feedback-round-1
```

结果包含当前 JSON、输入视角的当前渲染和左右对照图，左为原始参考、右为当前候选。可以把上一轮反馈包作为下一轮的 observation；原始参考图会被保留，不会被替换成上一轮预测。每轮的候选与结果应保存到新目录。反馈包不包含几何真值指标或测试视角。

轨迹结束后再执行离线评价：

```bash
.venv/bin/python -m scenario_checker evaluate \
  --dataset runs/my-pilot \
  --scene 03_depth_ambiguity \
  --candidate runs/my-pilot/sanity/candidates/depth_thin_after.json \
  --condition single \
  --output runs/my-pilot/evaluations/example
```

这个示例评价的是人工候选。`evaluate --condition` 选择观察视角，不会自动调用模型，也不能证明执行过反馈。支持 single / multi / single_feedback / multi_feedback。不要根据测试结果挑选轮次或要求模型修改。

## GPT-6 Astra API 实验

模型固定默认为 `gpt-6-astra`，通过官方 Python SDK 的 Responses API 传入 PNG。默认 `reasoning.effort=medium`、`max_output_tokens=8192`；输出上限包含推理 token。不设置 temperature，不向 API 传递本地渲染 seed，也不把渲染可复现性等同于模型确定性。

把 `.env.example` 复制为 `.env`，只在本地填写 `OPENAI_API_KEY`。已有进程环境变量优先于 `.env`；`.env` 已被 Git 忽略。`--env-file` 可显式指定其他配置文件。程序不会显示或保存密钥到实验记录。

```bash
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m scenario_checker api-status

# 只生成首轮请求，不连接 API，不需要密钥。
.venv/bin/python -m scenario_checker trial \
  --dataset runs/my-pilot --scene 01_separated --condition single \
  --output runs/astra-dry-run --dry-run

# 一次真实重建，然后自动渲染、评测、生成报告。
.venv/bin/python -m scenario_checker trial \
  --dataset runs/my-pilot --scene 01_separated --condition single \
  --output runs/astra-single

# 两轮反馈：初始重建 + 两次修改，共三次 API 请求。
.venv/bin/python -m scenario_checker trial \
  --dataset runs/my-pilot --scene 01_separated --condition single_feedback \
  --output runs/astra-single-feedback
```

多视图条件分别使用 `--condition multi` 和 `--condition multi_feedback`。每个试验输出目录必须全新；一条轨迹失败不会静默重试、替换模型或把早期轮次当作最终结果。失败时先检查记录，再用新目录重跑。网络超时可能不能证明服务端没有处理请求，当前适配器不自动重发。

`api-status` 只检查本地配置是否存在，不声称密钥有效或模型权限已通过。只有真实 API 请求成功才能确认可用性。

真实试验输出：

```text
runs/astra-single/
  observation/                 # 仅公开输入
  trajectory/
    run.json                   # 固定轮数、推理参数、开始结束时间、完成状态
    round_00/
      request.json             # 发出的完整 JSON 请求，不含认证头
      response.json            # 原始 API 响应，失败/截断也尽可能保留
      call.json                # 模型标识、请求 ID、token 用量、时延、输入哈希
      candidate.json           # 只有响应完整且本地场景校验通过才生成
    feedback_01/               # 仅反馈条件下存在，原始参考图始终保留
    round_01/
    ...
  evaluation/round_00/          # 完整轨迹结束后才计算的逐轮评测
  results.json
  trial.json
  comparison.png
  report.html
```

API 反馈使用同一原始参考图、当前候选 JSON 和输入视角的当前渲染。每一轮是全新的无工具请求；不带之前的思维过程，也不追加任何测试得分。严格 JSON Schema 约束结构，本地校验进一步检查球体等图元尺寸。拒绝、截断、无效 JSON、非法几何或返回错误模型都会保留失败记录。

也可以单独运行重建层。该命令没有私有数据集参数：

```bash
.venv/bin/python -m scenario_checker reconstruct \
  --observation runs/my-pilot/observations/multi/sample_001 \
  --feedback-rounds 2 --output runs/astra-multi-trajectory
```

`trial` 会在所有修改轮次完成后统一执行评价，最终结果始终为预定最后一轮。单次、单场景结果是接入验证，不能据此推断四组方法的整体优劣。

比较同一场景、同一模型参数下的不同条件：

```bash
.venv/bin/python -m scenario_checker compare \
  runs/astra-single runs/astra-multi \
  runs/astra-single-feedback runs/astra-multi-feedback \
  --output runs/astra-comparison
```

比较器检查各轨迹已完成，且模型、推理强度、输出上限、真实场景和评测协议一致。它保留每组最终轮次和逐轮变化，不把反馈组的独立初始样本与无反馈组混为同一次生成。

### 已完成的接入验证（2026-11-10）

本地 `runs/astra_pilot_comparison/report.html` 汇总了 `01_separated` 的四组真实运行，每组一条轨迹，共 8 次调用。模型请求和返回标识均为 `gpt-6-astra`，推理强度 medium。

| 条件 | front 轮廓 IoU | 六个测试视角平均 IoU | 物体类型准确率 |
| --- | ---: | ---: | ---: |
| 单视图 | 1.000 | 0.784 | 0.667 |
| 多视图 | 1.000 | 1.000 | 1.000 |
| 单视图＋两轮反馈 | 1.000 | 0.784 | 0.667 |
| 多视图＋两轮反馈 | 1.000 | 1.000 | 1.000 |

单视图把蓝色圆柱解释为长方体，并把物体中心放在同一 Y 深度；当前正面输入不能排除这些解释。两轮单视图反馈没有改变该候选。多视图在这个样例恢复了真实类型、尺寸和位置。**这是一例接入验证，不是统计结论；后续三场景重复实验见下文。**

API 累计记录输入 9,374 tokens、输出 2,263 tokens（含推理）。逐次用量、时延、请求和原始响应均保存在 `runs/astra_smoke_*/trajectory/round_*/`；输出目录被 Git 忽略，需另外保管才能复核本次结果。

## 三场景重复实验（2026-11-10）

已完成 3 个场景 × 4 个条件 × 3 次重复，共 36 条轨迹、72 次 API 调用，无失败或中断。其中沿用无遮挡先导实验的 4 条轨迹，本轮新增 32 条轨迹、64 次调用。模型、提示词、推理强度、输出上限、相机及反馈轮数均保持一致。

完整报告位于 `runs/astra_repeated_study/report.html`。测试视角轮廓 IoU 的均值 ± 样本标准差如下：

| 场景 | 单视图 | 多视图 | 单视图＋反馈 | 多视图＋反馈 |
| --- | ---: | ---: | ---: | ---: |
| 无遮挡 | 0.784 ± 0.000 | 1.000 ± 0.000 | 0.784 ± 0.000 | 1.000 ± 0.000 |
| 遮挡 | 0.805 ± 0.077 | 1.000 ± 0.000 | 0.785 ± 0.085 | 1.000 ± 0.000 |
| 深度歧义 | 0.775 ± 0.000 | 1.000 ± 0.000 | 0.775 ± 0.000 | 1.000 ± 0.000 |

每个数字先在一条轨迹内部平均六个测试视角，再在同场景同条件的三次请求间计算统计量。场景样本量仍为 3；视角和重复运行不能充当新的独立场景。不同条件的重复编号不对应共同的模型随机种子。三个场景等权宏平均分别为 0.7879、1.0000、0.7813、1.0000；不作显著性检验或泛化结论。

所有最终结果的正面轮廓 IoU 都是 1.000，但 18 条单视图轨迹没有恢复真实几何。在当前简单、无阴影、正交设置下，缺少纵深信息允许合理替代重建。例如，深度歧义场景的单视图重建使用了正确的箱子尺寸，却把 Y 中心放在 0 而非真值 0.5；正面无法揭示这个差异。

36 个反馈修改步骤中，**0 步改变几何，2 步仅把橙色球改回黄色**。轮廓输入与测试得分在所有步骤都没有变化。遮挡场景中无反馈与反馈组的平均分不同，来自各组独立的初始重建，不能解释为反馈损害了几何。本轮没有出现“输入轮廓改善、测试轮廓下降”的模型修改；人工 demo 中的该现象仍然只是管线对照。

### 事后补充诊断：避免颜色误差污染几何解释

遮挡场景的多视图无反馈组在三次重复中均恢复了正确的图元类型、尺寸和位置，但把黄色球标为橙色。原有匹配以颜色为线索，因此会把该球算作缺失/额外对象，并降低类型和关系得分。**原始指标保留，不能把这些下降直接解释成几何错误。**

汇总新增 `geometry_exact_ignoring_color`：不计颜色和对象顺序，逐项精确比较图元类型、中心、尺寸、旋转。这是在发现上述混淆后添加的补充诊断，记录在 `summary.json` 中；它不是任意网格等价检测，也没有改变原始评测或模型请求。18 条多视图轨迹全部通过几何精确核对，其中 3 条存在上述颜色错误。场景变化统计也分别记录真正的几何变化和仅颜色变化。

### 批量运行与复核

下面的命令先保存平衡设计、复用来源、固定提示词与真值哈希，再按预先打乱的顺序执行新任务。创建新的 study 会发出新的 API 请求。

```bash
.venv/bin/python -m scenario_checker study \
  --dataset runs/pilot --output runs/new-repeated-study --repeats 3 \
  --reuse runs/astra_smoke_single runs/astra_smoke_multi \
          runs/astra_smoke_single_feedback runs/astra_smoke_multi_feedback \
  --plan-only

.venv/bin/python -m scenario_checker run-study \
  --study runs/new-repeated-study --workers 3

.venv/bin/python -m scenario_checker summarize-study \
  --study runs/new-repeated-study
```

`run-study` 仅执行尚未开始的任务，保留已完成、失败和可能已经计费的中断记录，不自动替换或重发。既有轨迹必须符合相同模型参数、提示词、真值、相机协议与固定轮数才能复用。

- `study.json`：执行前保存的计划、随机执行顺序、复用来源与状态。
- `summary.json`、`group_summary.csv`、`trials.csv`：完整统计及逐次结果。
- `feedback_steps.csv`：每一步的轮廓变化、颜色变化和几何变化。
- `held_out_results.png/.svg`、`feedback_changes.png/.svg`：可直接用于报告的图表。
- `gallery_*.png`：预先指定的第一次重复，展示各条件；没有按分数挑选案例。
- `audit.json`：本次对 72 个唯一响应 ID、请求哈希、允许输入视角和响应/候选一致性的核对结果。

本轮新增输入 73,566 tokens、输出 14,546 tokens；含先导实验合计输入 82,940、输出 16,809 tokens。需同时保管本 study 目录和被复用的 `astra_smoke_*` 目录，才能完整复核所有原始请求。

## 几何 V2 离线复算（2026-11-10）

`runs/astra_geometry_v2/report.html` 对原来 36 条轨迹、72 个候选重新评分，没有调用模型或重新渲染。旧 trial、图像指标和 V1 报告保持不变；这是发现颜色混淆后的事后评价修正。

V2 在所有物体之间寻找固定匹配数的全局最小代价对应：**中心欧氏距离 + 0.5 × 完整尺寸欧氏距离**。代价不使用颜色或类型。之后独立计算类型、中心、尺寸和空间关系；颜色准确率放在 `appearance` 中。最多 8 个物体，穷举对应可以得到全局最优。等代价对应单独标记，按几何字典序和原始下标打破平局；在这样的歧义下类型、关系或颜色评分也可能不唯一。

匹配数固定为两边物体数的较小值，因此 V2 的 `missing_count` / `extra_count` **只表示数量不足或多余，不能解释为语义物体检测错误**。V2 不再输出名义上的物体召回率/精确率，而记录 `reference_assignment_coverage` / `candidate_assignment_coverage`。位置/尺寸是匹配条件下的误差，仍须结合数量差阅读。

最明显的修正是遮挡场景多视图无反馈组：类型准确率从 0.667 修正为 1.000，关系准确率从 0.333 修正为 1.000；匹配后的颜色准确率为 0.667。这三个重建的几何确实正确，颜色仍然错误。新评分没有改变单视图歧义与测试轮廓的原结论。

```bash
.venv/bin/python -m scenario_checker rescore-study \
  --study runs/astra_repeated_study --output runs/new-geometry-v2
```

为兼容旧实验，通用 `evaluate` / `trial` 保持 V1 默认。手动评价新版指标时给 `evaluate` 加 `--geometry-version v2`；下面的反馈挑战固定使用 V2。

## 固定协议的反馈挑战

数据集 `runs/feedback_challenge_dataset` 包含 4 个新布局：阶梯堆叠、桥架、分层遮挡、不同纵深的底座布局，每个 6–7 个图元，包含重复颜色和非整数尺寸。观察相机改成斜视 front / right 加俯视 top，单视图仍只收到 front；各模式共享 6 个固定测试相机。图像仍为 256×256、Cycles CPU、8 samples，无光照阴影。场景复杂度与相机方向同时改变，因此不能单独归因于其中一个因素。

`runs/astra_feedback_challenge/plan.json` 在第一次新请求前冻结场景/参考图/运行源码哈希、模型设置、执行顺序和以下规则：

- 4 个场景 × 单/多视图 × 2 次独立初始请求，共 16 条轨迹，最多 48 次调用。
- 只使用公开输入图与初始候选在同相机的渲染，计算平均轮廓 IoU；**小于 0.98 才进入反馈**。因为公开图是白底 RGB，筛选双方统一用 `min(RGB) < 245` 定义前景。正式离线评价继续使用 alpha≥128，两种数字可能略有差异。
- 符合条件的轨迹固定修改两轮；反馈仅含原图、当前 JSON 和当前渲染，不发送数值评分。不符合条件的初始结果也全部保留。
- 比较同一轨迹的第 0 轮与第 2 轮，最终轮次固定，不按测试表现挑选候选。真实几何和测试视角仅在整个轨迹结束后评价。
- `Δ observed_iou > 0.005` 且 `Δ held_out_iou < -0.005` 定义一次输入改善、未见视角变差的现象；同时报告逐步和初始→最终变化。
- 这描述的是整个额外请求加渲染反馈流程的变化；缺少“只重复请求而不提供当前渲染”的消融，不能单独确认渲染图本身的因果贡献。

```bash
.venv/bin/python -m scenario_checker prepare-challenge --output runs/new-challenge-dataset
.venv/bin/python -m scenario_checker plan-challenge \
  --dataset runs/new-challenge-dataset --output runs/new-feedback-challenge --repeats 2
.venv/bin/python -m scenario_checker run-challenge --study runs/new-feedback-challenge --workers 3
.venv/bin/python -m scenario_checker summarize-challenge --study runs/new-feedback-challenge
```

`run-challenge` 不覆盖、自动重试或重放已经开始的尝试；在重新启动前验证冻结的数据与运行源码。报告保留全部轨迹图、配对变化图、CSV、候选/请求/响应与逐次审计。四个设计布局才是场景样本，重复请求和测试视角不能充当新场景。

### 挑战实验实际结果（2026-11-10）

最终报告为 `runs/astra_feedback_challenge_recovery/report.html`，完整完成 16 条轨迹。6 条单视图轨迹进入固定两轮反馈，另外 2 条单视图及全部 8 条多视图初始重建没有达到预定反馈阈值，保留初始结果。

| 指标：6 条符合条件的单视图轨迹 | 初始均值 | 两轮后均值 |
| --- | ---: | ---: |
| 输入轮廓 IoU | 0.9717 | 0.9836 |
| 六测试视角轮廓 IoU | 0.8634 | 0.8695 |
| 匹配中心误差 / m | 0.1744 | 0.1715 |
| 匹配尺寸 MAE / m | 0.0611 | 0.0556 |

12 个反馈步骤中 10 步改变几何。按初始→最终比较，5 条轨迹输入提高、1 条略降，6 条测试轮廓均小幅提高；其中 4 条在输入和测试上都超过预定的 0.005 改善阈值。没有观察到超过阈值的“输入轮廓提高、测试轮廓下降”，逐步与整条轨迹口径均为 0。这是本批结果，不能据此断言此现象不会发生。

反馈的改进幅度有限。分层遮挡第 1 次单视图运行，输入 IoU 从 0.9554 提高到 0.9824，但测试 IoU 仅从 0.7798 提高到 0.7855，中心误差仍约 0.19 m。桥架的两次单视图运行仍有 1 / 7 个物体类型错误。所有 16 个最终候选物体数量正确，全部多视图候选类型正确；这些性质比被遮挡的纵深位置更稳定。

覆盖全部 4 场景、每格 2 次初始请求时，单视图初始测试 IoU 平均为 0.8764，多视图为 0.9861。多视图组没有进入反馈，因此本批不能评价多视图反馈效果。这个单/多视图比较与上表的 6 条符合条件的单视图子集是不同统计口径。

首批 `runs/astra_feedback_challenge` 完成 6 条轨迹，另外 10 条因 `APIConnectionError` 中断。随后无鉴权连接检查与有鉴权模型查询成功，才声明独立补跑批次：完整复制 6 条成功轨迹，仅重启 10 条传输失败的轨迹，科学设置不变，不按分数替换候选。原始失败及 1 个中断轨迹的初始候选完整保留。补跑修订在最终 `plan.json` 的 `recovery` 字段。

两批合计 **39 次重建网络请求尝试**：29 个完整成功响应、10 次连接失败，未超过 48 次上限。最终 16 条轨迹使用 28 个成功响应，另 1 个属于首批中断轨迹。已返回记录合计输入 32,939 tokens、输出 44,607 tokens；连接失败没有返回用量，无法确认这些尝试的服务端计费。最终审计核对了 28 个唯一响应、公开输入、原图不变、候选哈希和 V2 几何评分。冻结的运行源码另存于各批次 `source_snapshot/`。

如遇同类传输失败，可在审查失败记录及连接恢复后显式创建新批次；此函数只接受连接错误作为补跑依据，保留原目录，硬性限制两批合计 48 次请求，再遇连接错误就停止发送：

```python
from scenario_checker.challenge_recovery import recover_challenge
recover_challenge("runs/original-challenge", "runs/explicit-recovery", workers=2)
```

## 三个改进方向的配对消融（2026-11-11）

新实验目录为 `runs/astra_paired_ablation`。沿用上一批 **全部 16 个初始候选**，不使用其反馈后结果，不再按输入 IoU 筛选。每个起点分成 4 个分支，每个分支固定修订 2 轮，共 64 条分支、128 次计划调用：

| 分支 | 原始观察图 | 当前 JSON | 当前渲染 | 公开像素差异图 | 一个新增真实观察视角 |
| --- | --- | --- | --- | --- | --- |
| `repeat_only` | 有 | 有 | 无 | 无 | 无 |
| `render_feedback` | 有 | 有 | 有 | 无 | 无 |
| `difference_feedback` | 有 | 有 | 有 | 有 | 无 |
| `extra_view` | 有 | 有 | 有，含新机位 | 无 | 有 |

四个分支的起始 JSON 字节完全相同，使用同一修订提示词、模型、推理强度和输出上限。新提示词统一要求在可见证据支持时重新考虑类型、位置和尺寸；与旧批次反馈提示词存在变化，因此主要比较本批内部的配对分支。每组调用轮数相同，实际输入图像数量、token 用量不相同。

新机位为 `extra`：位置 `[-8,-2.5,3.0]`，观察目标 `[0,0,1.45]`，正交尺度 `6.5`。它与全部既有相机不同，原六个测试视角及参考图片完全保留。单视图起点的新视角分支收到 2 个真实视角，多视图起点的新视角分支收到 4 个；其他分支仍收到原来的 1 / 3 个视角。这个新机位对所有场景固定，并未针对每个被遮挡物体优化可见性。

差异图只从白底原图与当前渲染计算，不使用真值几何、隐藏分割或测试图：前景为 `min(RGB)<245`，最大 RGB 通道差超过 8 才标记；红色为参考前景缺失，蓝色为候选额外前景，紫色为两边都是前景但像素颜色不一致，白色为未标记。图例明确这些诊断色不代表场景材质。只有差异图分支收到这张图及图例。

预定比较为普通反馈减仅重复修订、差异图减普通反馈、新视角减普通反馈。所有分支完成后才开始真实几何与测试视角评价，最终轮次固定为第 2 轮。比较中 `common_input_iou` 始终按起点原来的观察视角计算；`observed_iou` 才包含该分支真正看到的所有视角。新增视角 IoU 单独记录，不能与六个独立测试视角混合。

几何继续使用 V2 对应，报告数量、类型、中心、尺寸和空间关系，并将中心误差分解为沿原 front 相机视线的分量及垂直该视线的分量。先对同一起点求分支差值，在每个场景内平均 2 个起点，再对 4 个场景等权平均；同时保留逐起点原始值和原高输入拟合子组。重复、分支、视角不是独立场景，不作显著性或总体泛化声明。这些布局已在前期分析中查看过，因此本次属于预先固定方案的探索性后续对照。

```bash
.venv/bin/python -m scenario_checker.ablation prepare \
  --source-study runs/astra_feedback_challenge_recovery --output runs/new-paired-ablation
.venv/bin/python -m scenario_checker.ablation run --study runs/new-paired-ablation --workers 4

# 完成全部重建后，才允许执行真实几何和留出视角评价。
.venv/bin/python -m scenario_checker.ablation evaluate --study runs/new-paired-ablation
.venv/bin/python -m scenario_checker.ablation report --study runs/new-paired-ablation
```

SDK 不自动重试；连接错误会暂停新请求，保留已经完成的轮次与失败记录。检查连接恢复后可显式执行 `run --study ... --workers 4 --retry-transport`，只在新 attempt 目录补发完全相同的输入包，不重放成功响应。每轮最多 2 次尝试，全批最多 144 次请求尝试；拒绝、非法输出或模型不匹配不会因结果不理想而重抽样。运行前冻结数据/代码哈希，并保存源码快照。报告会包含完整请求审计、全部 16 个起点的四分支图、逐分支 CSV、配对差异、逐步变化以及可导出的 PNG/SVG 图表。

### 配对消融实测结果

已完整完成 64 条分支、128 次成功修订，共 131 次请求尝试（保留 3 次连接失败），未超过预定 144 次上限。成功返回记录共输入 211,108 tokens、输出 140,736 tokens；失败请求未返回用量，不能据此确认其服务端计费。16 份初始候选均来自上一批，未重新调用。全部模型分支完成后，统一评价了 16 个起点和 128 个修订候选，每个候选渲染 10 个视角，测试指标只使用固定的六个留出视角。

完整结果位于 `runs/astra_paired_ablation/report.html`。下面每格先平均场景内的两份起点，再平均四个场景；中心误差单位为米：

| 分支 | 单视图起点：测试 IoU ↑ | 单视图：中心误差 ↓ | 多视图起点：测试 IoU ↑ | 多视图：中心误差 ↓ |
| --- | ---: | ---: | ---: | ---: |
| 共同初始结果 | 0.8764 | 0.1595 | 0.9861 | 0.0135 |
| 仅重复修订 | 0.8790 | 0.1578 | 0.9893 | 0.0117 |
| 普通渲染反馈 | 0.8821 | 0.1571 | 0.9915 | 0.0078 |
| 渲染＋差异图 | 0.8819 | 0.1592 | 0.9929 | 0.0067 |
| 渲染＋新增视角 | 0.9638 | 0.0403 | 0.9929 | 0.0074 |

主要发现：

- **新真实观察对单视图起点的帮助最大。** 相比普通反馈，测试 IoU 平均增加 0.0817，中心误差下降约 74.4%，沿原相机视线方向的平均误差从 0.1473 m 降至 0.0320 m。8 / 8 个同起点配对的测试 IoU 均提高超过 0.005，四个场景均值也同向改善。这支持“缺少纵深观测是本批主要瓶颈”的解释。
- **普通渲染反馈相对仅重复修订有小幅收益。** 单视图测试 IoU 配对均值增加 0.0031，多视图增加 0.0021。仅重复修订本身也会改变输出，因此不能把普通反馈相对初始结果的全部变化都归因于渲染图。
- **差异图没有显示跨模式一致的额外收益。** 相比普通反馈，单视图测试 IoU 均值变化为 −0.0002，中心误差增加约 0.0021 m；多视图测试 IoU 增加 0.0014，中心误差减少约 0.0011 m。这些测试 IoU 配对差异在每个起点上均未超过 ±0.005，不能声称差异图普遍更好。
- **高输入拟合不代表无需进一步观察或修订。** 原高拟合多视图起点经过普通反馈，中心误差均值由 0.0135 m 降至 0.0078 m。深度布局单视图第 2 个起点原测试 IoU 为 0.8553；普通反馈后为 0.8558，新真实视角后为 0.9883，中心误差由 0.1905 m 降至 0.0262 m。不过高拟合单视图子组只有一个布局、两个起点，只作案例解释。
- **新增视角没有消除所有结构歧义。** 桥架两次单视图起点中的绿色圆柱在四种分支中都仍被解释为方块；新机位没有保证该对象完整显露。所有 64 个最终候选物体数量正确，多视图起点的最终类型全部正确。
- 初始到最终有 56 / 64 条分支改变了几何；本批仍未出现超过预定阈值的“共同输入 IoU 提高、测试 IoU 下降”，逐步和整条轨迹口径均为 0。不将这一未观察到的现象解释为不可能发生。

`audit.json` 核对了 128 个唯一成功响应、共享初始 JSON、逐轮前序候选、公开输入边界、原参考图不变及差异图的像素来源；`baseline_consistency.json` 确认新管线对 16 个起点的 V2 几何评分与旧记录完全一致，原视角图像分数误差不超过 1e-12。`analysis_manifest.json` 与源码快照保留私有评价开始前的评测/统计实现；`branches.csv`、`paired_differences.csv`、`feedback_steps.csv` 保留完整数值。图表为 `geometry_comparison.png/.svg` 和 `paired_contrasts.png/.svg`，可直接用于课程报告。

这些是四个已查看过的设计场景上的探索性结果。新视角组实际增加了参考图及对应当前渲染，差异图组增加了诊断图及图例；比较控制了修订调用次数和输出上限，但未控制实际输入 token 总量。当前结果不构成跨场景总体显著性声明。

## 场景格式

```json
{
  "schema_version": 1,
  "objects": [
    {
      "type": "box",
      "color": "red",
      "position": [0, 0.5, 1],
      "size": [2, 2, 2],
      "yaw_deg": 0
    }
  ]
}
```

`position` 是中心坐标，`size` 是局部 XYZ 完整尺寸；球使用直径，圆柱使用 XY 直径和 Z 高度。单位为米，世界坐标 Z 向上。基础实验的 X 对应正面向右、Y 对应正面纵深；挑战实验的 front 是斜视相机名称，需按公开相机坐标理解投影。`yaw_deg` 必须为 0。颜色来自公开调色板，只有旧 V1 把颜色用于物体对应。

候选是数据，不执行模型提供的 Python。相机、背景和渲染器由评测端统一控制，候选不能通过修改相机或放入图片贴片匹配输入。

## 如何理解指标

- `primary_input_iou`：front 轮廓 IoU，各组都有相同基准。
- `observed_iou`：该条件全部输入视角的平均 IoU。单视图和多视图包含不同视角，不能只用这个指标直接比较优劣。
- `held_out_iou`：六个固定测试视角的平均轮廓 IoU，所有条件使用同一集合。
- `held_out_color_iou`：各测试视角可见颜色区域 IoU 的平均；能发现整体外轮廓相同但内部对象错误的情况。
- `count_absolute_error` 与 `missing_count` / `extra_count`：总数误差与匹配后的缺失、额外物体数。
- `matched_center_error_m` / `matched_size_mae_m`：仅对匹配对象计算；必须结合匹配数量和物体数误差阅读，不能把漏物体后的低误差当成好结果。
- `relation_accuracy`：所有真实对象对在 X/Y/Z 三轴上的相对中心关系。差值不超过 0.05 m 视为相等；缺失对象对应关系计错。单物体场景没有关系，值为 null。
- V1 在每种颜色内部按总中心距离最小匹配；V2 按上文的中心/尺寸代价匹配，不使用颜色。类型准确率在对应确定后计算；等代价匹配的局限见 V2 说明。

正式评价的 IoU 根据 PNG alpha≥128 得到前景。反馈挑战的资格筛选只能使用白底公开图，所以单独采用已冻结的 RGB 前景规则；不会把筛选分数混作正式评价分数。颜色区域按最接近的调色板颜色分类；它是受控纯色场景的指标，不是通用实例分割。

## 人工对照与歧义

`demo` 验证以下性质：相同场景得满分、漏物体能被识别、前后位置交换降低关系分数、两个深度不同的箱子在正面完全匹配但侧面不同，以及一次人工修改能够使输入变好而测试视角变差。

深度例子：真值尺寸为 [2,2,2]；宽候选为 [2.4,2,2]；薄候选为 [2,0.6,2]，同时移动中心以保持前表面位置。薄候选偏离真值，但在当前单视图、无阴影设置下是合理替代，不能据此认定它违反了输入证据。加入真实侧视图后，差异才可由观测揭示。

人工对照仅证明管线可以检测上述现象；模型行为应以真实 API 轨迹和逐步评分为依据。

## 后续实验

1. 扩展至 12–20 个预先生成的不同布局，增加遮挡、尺寸和空间关系的多样性；固定新的研究协议再运行。
2. 若要区分额外推理与渲染图反馈的贡献，增加同等调用次数、不给当前渲染图的消融组。
3. 保持逐轮候选和失败记录，按场景配对统计，并区分观测矛盾与合理替代重建。

参考：[课程起始案例](https://developers.openai.com/blog/architectural-visualization-with-astra)、[Blender 4.5 LTS](https://www.blender.org/releases/4-5/)、[Blender 官方下载目录](https://download.blender.org/release/Blender4.5/)。

API 接入依据：[GPT-6 Astra 官方模型说明](https://developers.openai.com/api/docs/models/gpt-6-astra)、[图像输入](https://developers.openai.com/api/docs/guides/images-vision)、[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs)。
