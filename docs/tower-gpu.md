# Tower 抓取反馈的 GPU 训练

在项目根目录或训练包解压后的目录运行。输入是 `models/policies/tower-near-base.npz`、`models/vision/tower-grasp-dual.pt` 和 SO-101 机械臂资源。程序会按训练配置校验两份权重的 SHA-256。训练样本由仿真生成。

## 环境与启动

使用 Python 3.11、支持 CUDA 的 PyTorch 和能渲染 SAPIEN 双相机的 Vulkan 驱动。已有 CUDA PyTorch 的平台环境可以直接安装项目与仿真依赖。仓库锁定的开发环境使用 PyTorch 2.9.1。

```sh
python -m pip install -e ".[sim]"
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
python -m embodied_project.training.reinforcement.tower_feedback outputs/tower/gpu-smoke --smoke --device cuda --workers 2
```

冒烟检查覆盖双相机读取、配对仿真、GPU 特征编码与反向传播、权重重载和三种条件的整局对照。正式运行使用独立的种子和目录。

```sh
python -m embodied_project.training.reinforcement.tower_feedback outputs/tower/gpu --device cuda --workers 4
```

SAPIEN 用 CPU 进程推进接触物理，用 Vulkan 渲染。冻结的视觉编码器和两个动作价值网络在所选加速器上计算。并行数可按可用 CPU 核心和渲染资源调整。请求的 CUDA 不可用时程序会在采集前报错。

## 训练规模与中断恢复

全区标准、全区强相机扰动、近底座强相机扰动各采 512 个训练布局、128 个验证布局，每个布局最多运行九条轨迹。训练和验证合计最多 17,280 局。最后每个条件再对 512 个未见布局分别运行现有策略和候选，共 3,072 局。

运行中断后可用原命令和目录继续。已完成的采集和整局评测按布局原子保存。模型拟合完成后校验数据与权重指纹，拟合过程中断则从固定训练种子重新拟合。

如需把已采好的数据运到另一台 GPU，复制采集目录中的 `plan.json`、`train/` 和 `validation/`。两台机器使用同一份训练配置。以下命令分别在采集机和训练机运行。

```sh
python -m embodied_project.training.reinforcement.tower_feedback outputs/tower/samples --stage collect --workers 4
python -m embodied_project.training.reinforcement.tower_feedback outputs/tower/gpu --samples outputs/tower/samples --device cuda --workers 4
```

## 读取结果

| 路径，相对运行目录 | 内容 |
| --- | --- |
| `plan.json` | 种子区间、决策时刻、动作库、输入权重、训练设置 |
| `training.json` | 设备、有效配对、可救回布局、各轮训练和验证误差、验证集净收益、所选轮次与干预阈值 |
| `feedback.pt` | 两个动作价值网络、决策阈值和对应视觉、基础策略的指纹 |
| `../../evaluation/tower-<运行名>-{base,feedback}/` | 两份标准工作台报告。每局的状态、步数和结束原因写入 `episodes.jsonl`，同次执行的关节和物块位姿写入 `trajectories/` |
| `evaluation.json` | 三种条件的夹持、举稳、腾空、接稳次数，救回、损失、干预数、配对区间和发布标准核对结果 |

单独重跑独立评测使用同一目录与配置。

```sh
python -m embodied_project.training.reinforcement.tower_feedback outputs/tower/gpu --stage evaluate --workers 4
```

训练的独立评测阶段直接调用课程通用评测器及位姿记录器。每完成一局，工作台就能打开该局的前视、右腕、三维场景和关节曲线。中断后用同一命令续跑，已保存结果和轨迹的回合会复用。跨机查看时，将 `outputs/tower/<运行名>/` 及 `outputs/evaluation/` 下对应的两个报告目录原样同步到本机即可。

```sh
python -m embodied_project.workbench --run outputs/evaluation/tower-gpu-20261208-feedback
```

在[评测复盘](http://127.0.0.1:8765/#results/e~tower-gpu-20261208-feedback)中点击“相机回放”可查看单局，“配对比较”可同步播放两份策略。2026-12-08 的历史平台运行留存了逐局指标，位于 `evaluation/*.json` 和 `evaluation.json`。本机用同一批种子、权重和相机条件完整重跑，两份工作台报告的结局与位姿均来自本机同一次执行，配对统计另存为 `recorded-evaluation.json`。
