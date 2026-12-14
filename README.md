# SO-101 桌面操作

本仓库包含课程规定的 Lift、Stack、Sort 和自定义第四项 Tower 的发布策略、复现代码和八份仿真终评。四项共用发布索引、评测器和回放入口。学习方法、各任务选用的模型和评测结果见[最终方案](docs/final-solution.md)。

自定义任务 Tower 要求右臂夹住绿块，将预叠的红绿塔举起，再颠起并接住红块。工作台策略、配对评测与抓取反馈训练见 [Tower 方案](docs/tower-policy.md) 和 [GPU 训练说明](docs/tower-gpu.md)。

## 本机运行

从仓库根目录执行。环境使用 Python 3.11、Git LFS 和 uv。SAPIEN 相机渲染需要支持 Vulkan 的图形驱动。

```shell
git lfs pull
uv sync --frozen --python 3.11 --all-extras
uv run --no-sync python -m embodied_project.deployment verify
uv run --no-sync python -m embodied_project.workbench --open
```

[工作台课程页](http://127.0.0.1:8765/#course)展示四项正常条件终评，每项 50 局。每张卡片可打开逐局报告及成功、失败案例的前视和腕视回放。评测复盘另有各任务同一批布局的强观测扰动报告。

[Tower 独立评测](http://127.0.0.1:8765/#results/e~tower-gpu-20261208-feedback)在同一工作台展示已发布基线和反馈候选的逐种子对照、分条件成功率和本机双视角回放。

课程页从终评索引选取已发布的正常报告。评测复盘和轨迹库共用每次运行的配置、权重指纹和逐局观测记录。复测从原报告发起，进度在新报告内更新。训练与独立评测的命令见[复现说明](docs/final-solution.md#从发布权重复现结果)；实机上机步骤见[真机最简操作手册](course/robot_console/QUICKSTART.md)与[控制台对接说明](docs/realworld-console.md)。

## 目录

| 目录 | 内容 |
| --- | --- |
| `course/`、`assets/` | 课程原始要求、官方参考与标定示例、SO-101 模型和网格 |
| `datasets/` | EAI 真实示范，以及最终前视训练使用的带标签仿真样本 |
| `models/` | 发布策略、视觉模型、训练输入权重与文件指纹 |
| `configs/` | 关节标定、阶段控制参数、视觉绑定、训练配方和两套终评配置 |
| `src/embodied_project/` | 仿真、感知、控制、训练、课程部署、评测和工作台 |
| `outputs/evaluation/` | 四项任务的八份终评、400 条终评轨迹，以及 Tower 基线与反馈候选的独立对照报告 |
| `outputs/tower/release/` | Tower 扩展任务的逐局对照评测、示范覆盖与选用策略的训练记录 |
| `outputs/tower/gpu-20261208/` | Tower 反馈候选权重、配对训练数据、训练曲线及平台独立评测收据 |
| `tests/`、`docs/` | 契约与回归测试、最终方案 |
