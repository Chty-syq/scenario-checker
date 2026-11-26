# Checking the Geometry of Generated 3D Scenes

让 GPT-6 Astra 根据图片生成由方块、球和圆柱组成的 3D 场景，再用 Blender 检查：**输入图片看起来一致，是否意味着几何也正确？**

[论文 PDF](output/pdf/scenario_geometry_report.pdf) · [LaTeX / Overleaf 源码](output/scenario_geometry_cvpr_source.zip)

## 实验展示

![四个主实验场景](docs/figures/scenes.png)

主实验包含阶梯、桥梁、分层遮挡和纵深布局。单视图输入 1 张图，多视图输入 3 张图；每种设置重复 2 次，共 16 个初始结果。每个结果分别进入四种修改方式，各修改 2 轮。另有 6 个测试视角始终不提供给模型。

![分层遮挡场景的重建对比](docs/figures/qualitative.png)

从左到右：真实场景、初始重建、仅重复修改、渲染反馈、渲染加差异图、渲染加额外视角。上排是输入视角，下排是未提供给模型的测试视角。这个例子中，额外视角明显改善了被遮挡物体的位置。

下表先平均每个场景内的两次重复，再对四个场景等权平均。IoU 是六个测试视角的平均轮廓重合度，越高越好；中心误差是匹配物体中心的平均距离，越低越好。

| 修改方式 | 单视图 IoU ↑ | 单视图中心误差 / m ↓ | 多视图 IoU ↑ | 多视图中心误差 / m ↓ |
| --- | ---: | ---: | ---: | ---: |
| 初始结果 | 0.8764 | 0.1595 | 0.9861 | 0.0135 |
| 仅重复修改 | 0.8790 | 0.1578 | 0.9893 | 0.0117 |
| 渲染反馈 | 0.8821 | 0.1571 | 0.9915 | 0.0078 |
| 渲染 + 差异图 | 0.8819 | 0.1592 | 0.9929 | 0.0067 |
| 渲染 + 额外视角 | 0.9638 | 0.0403 | 0.9929 | 0.0074 |

本实验中，额外视角对单视图重建帮助最大，差异图收益不一致。所有 64 个最终结果的物体数量正确，但仍有圆柱被重建成方块。结论仅适用于这四个合成布局；“额外视角”也是目标场景的渲染图。

## 环境准备

需要 Python 3.9+、Blender 4.5.15。实验在 Apple Silicon macOS 上运行，使用 CPU 渲染，无需 GPU。

```bash
git clone https://github.com/Chty-syq/scenario-checker.git
cd scenario-checker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Apple Silicon Mac 可自动安装 Blender：

```bash
python scripts/bootstrap_blender.py
```

其他平台自行安装 Blender，并将 `BLENDER_BIN` 环境变量设为其可执行文件路径。然后检查环境：

```bash
python -m scenario_checker doctor
```

以下命令均在仓库根目录、激活虚拟环境后执行。新实验必须使用新的输出目录。

## 快速启动：本地演示

无需 API 密钥，生成三个基础场景并运行人工对照：

```bash
python -m scenario_checker prepare --output runs/demo
python -m scenario_checker demo --dataset runs/demo
```

用浏览器打开 `runs/demo/report.html`。演示检查漏物体、位置交换和单视图深度歧义，**其中的候选是人工构造的，不是模型实验结果**。

## 调用模型

首次使用时，将 `.env.example` 复制为 `.env`，填写 `OPENAI_API_KEY`；已有 `.env` 可直接沿用。密钥需要有 `gpt-6-astra` 的调用权限。

```bash
python -m scenario_checker api-status
python -m scenario_checker trial \
  --dataset runs/demo --scene 01_separated --condition single_feedback \
  --output runs/api-trial
```

`api-status` 只检查本地配置。`trial` 执行初始重建和两轮反馈，共 3 次收费 API 调用，结果在 `runs/api-trial/report.html`。改用 `--condition multi_feedback` 可输入三个视角，需换一个输出目录。

这个快速示例默认保留旧版 V1 几何评分；论文使用下面的 V2 评价流程，避免颜色错误影响物体匹配。

## 复现实验

以下步骤会重新调用 API，结果可能与论文不同。固定设置为 `gpt-6-astra`、medium、输出上限 8192 tokens；渲染为 256×256、8 samples、seed 42。渲染种子不能固定模型输出。

### A. 三个基础场景

单视图、多视图，各自有无反馈，重复 3 次：共 36 条轨迹、72 次 API 调用。最后用 V2 重新计算几何指标，不增加模型调用。

```bash
python -m scenario_checker prepare --output runs/repro-basic
python -m scenario_checker study \
  --dataset runs/repro-basic --output runs/repro-study --repeats 3 --workers 2
python -m scenario_checker summarize-study --study runs/repro-study
python -m scenario_checker rescore-study \
  --study runs/repro-study --output runs/repro-v2
```

查看 `runs/repro-v2/report.html`。论文中的一个基础样例输入 RGB 误差为 0，中心仍偏移 0.5 m，说明单视图完全匹配也不能唯一确定纵深。

### B. 四个复杂场景

生成主实验布局，按单视图、多视图各重复 2 次，得到 16 个初始结果。输入轮廓匹配不足时追加两轮反馈，因此本阶段需要 16–48 次 API 调用。

```bash
python -m scenario_checker prepare-challenge --output runs/repro-scenes
python -m scenario_checker plan-challenge \
  --dataset runs/repro-scenes --output runs/repro-starts --repeats 2
python -m scenario_checker run-challenge --study runs/repro-starts --workers 2
python -m scenario_checker summarize-challenge --study runs/repro-starts
```

查看 `runs/repro-starts/report.html`。全部 16 条轨迹完成后才能进入 C；只做主实验可直接从 B 开始。

### C. 四种修改方式的配对对照

复用 B 的全部初始结果，分别运行仅重复修改、渲染反馈、差异图和额外视角。共 64 条分支、128 次新的 API 调用；完成后统一评价测试视角和 V2 几何指标。

```bash
python -m scenario_checker.ablation prepare \
  --source-study runs/repro-starts --output runs/repro-paired
python -m scenario_checker.ablation run --study runs/repro-paired --workers 2
python -m scenario_checker.ablation evaluate --study runs/repro-paired
python -m scenario_checker.ablation report --study runs/repro-paired
```

打开 `runs/repro-paired/report.html` 查看对比图；`summary.json` 是汇总结果，`branches.csv` 是各分支数据，`paired_differences.csv` 是同一起点的配对差值。

连接失败会保留记录并停止安排新请求。先检查失败原因，不要删除记录重抽结果。C 阶段仅在连接恢复后可继续：

```bash
python -m scenario_checker.ablation run --study runs/repro-paired --workers 2 --retry-transport
```

已成功的调用不会重放。实验期间不要修改运行源码；协议会检查冻结的文件哈希。

## 原始记录与论文

- 仓库提供代码、展示图、论文、LaTeX 源码包及核查摘要。
- **完整原始实验记录未上传**：`runs/` 被 Git 忽略，包括候选、API 原始响应、渲染图、运行源码快照和逐视角指标。仅克隆仓库无法直接复算论文中的原始结果。
- 如果已有完整本地记录，可重新汇总主实验，不调用 API：

```bash
python -m scenario_checker.ablation report --study runs/astra_paired_ablation
```

该命令需要原实验记录及协议中保存的数据路径；它汇总已有指标，不重新渲染。基础实验 V2 复算可对原记录运行 `rescore-study`，并指定新的输出目录。

论文源码包可直接上传 Overleaf，选择 `main.tex` 编译。表格和图片已包含，编译论文不需要 `runs/`；按原始记录重新生成图表则需要它。构建说明见压缩包内的 `PAPER_README.txt`。本地 `author-kit/` 不纳入 Git。

更多命令：`python -m scenario_checker --help`、`python -m scenario_checker.ablation --help`。
