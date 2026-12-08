# Tower 举塔颠接

Tower 是 SO-101 课程项目的自定义扩展。红块开局已叠在绿块上。右臂须用两指夹住绿块，把整塔举到离桌至少 3 cm 并稳住 20 个控制步，再将红块颠离绿块至少 8 mm，让它落回绿块并再稳住 20 步。抓举时允许的水平位移为 2 cm，夹爪碰到红块会导致失败。控制频率为 20 Hz，腾空和回落由 240 Hz 物理仿真判定。[环境判据](../src/embodied_project/sim/envs/tower.py)

## 工作台当前使用的策略

工作台的 `tower_rl` 默认加载 [tower-near-base.npz](../models/policies/tower-near-base.npz)。它只在开局读取正面 RGB，用桌面胶带校正相机偏移，从红块估计预叠塔的位置，再结合右臂初始关节角生成九段动作。行为克隆提供关节轨迹修正。抓取距离、夹紧量、抬升姿态和上颠幅度等参数由完整回合成败筛选，近底座区域另有一组局部选择。动作开始后，这版策略按计划执行，夹爪发生偏移时缺少视觉反馈。[推理代码](../src/embodied_project/policy/tower.py) · [九段动作](../src/embodied_project/controllers/tower_waypoints.py)

| 权重 | 用途 | SHA-256 |
| --- | --- | --- |
| [tower-near-base.npz](../models/policies/tower-near-base.npz) | 工作台默认、下一轮训练的对照 | `e92dc4e8d0f127c1cabf810c19f6b9204a0730e7922fbf0676617abace196286` |
| [tower.npz](../models/policies/tower.npz) | 重建局部策略的父权重 | `245c8c9c7193739fb3f44719fd2e40526063b0334788670e3fcd913741ed330a` |

## 配对测试与失败位置

工作台终评使用发布策略，在完整中央格对固定的 50 个种子分别运行正常相机和强观测扰动，两份报告逐种子共用物理初态。正常条件为 41/50，全强观测扰动为 44/50。每局都保留前视与腕视回放。[课程实验](http://127.0.0.1:8765/#course) · [正常终评](http://127.0.0.1:8765/#results/e~course-release-92a5b60cee279e20-tower-normal) · [强观测终评](http://127.0.0.1:8765/#results/e~course-release-92a5b60cee279e20-tower-strong)

### 策略选择时的独立对照

每组使用相同的 512 个种子（7,000,000 至 7,000,511）逐局比较两份冻结权重。全区指中央格内均匀采样，近底座指在靠近右臂底座的四分之一格内重新采样。强扰动改变相机安装和成像，三组共用相同的方块尺寸、初始朝向及物理参数。相机输入为 640 × 480。[原始基线逐局记录](../outputs/tower/release/test/base.json) · [当前策略逐局记录](../outputs/tower/release/test/selected.json)

| 测试条件 | 原始基线 | 当前策略 | 成功率变化 | 失败转成功 / 成功转失败 |
| --- | ---: | ---: | ---: | ---: |
| 全区，标准相机 | 368/512（71.9%） | 375/512（73.2%） | +1.4 个百分点 | 9 / 2 |
| 全区，强相机扰动 | 369/512（72.1%） | 378/512（73.8%） | +1.8 个百分点 | 10 / 1 |
| 近底座，强相机扰动 | 149/512（29.1%） | 190/512（37.1%） | +8.0 个百分点 | 46 / 5 |

近底座成功率的配对提升为 8.0 个百分点，按布局重采样 10,000 次得到的 95% 区间为 +5.5 至 +10.7 个百分点。当前策略有 **281 次举稳 → 207 次有效腾空 → 190 次接稳**。322 次失败中，231 次发生在举稳前，74 次发生在举稳到腾空之间，17 次发生在有效腾空后。原始基线三阶段是 310 → 180 → 149。新策略改善了颠起和接回，但举稳反而少了 29 次。近底座完整失败记录中，140 局只标记为塔散开，78 局只标记为水平位移过大，65 局只标记为碰红块。优先应检查接近几何、闭爪位置和初抬时的稳定性。[两版逐局结果](../outputs/tower/release/test/)

## 反馈候选的独立评测

RTX 4090 正式运行使用 512 个留出种子（8,300,000 至 8,300,511）。每个种子在三个条件下分别从开局执行已发布基线和反馈候选，共 3,072 局。指标取最终接稳，区间按同条件、同种子的成功差重采样。正式结果使用平台原始结局。[工作台评测与回放](http://127.0.0.1:8765/#results/e~tower-gpu-20261208-feedback) · [原始评测收据](../outputs/tower/gpu-20261208/evaluation.json)

| 条件 | 已发布基线 | 反馈候选 | 救回 / 退化 | 成功率差及 95% 区间（百分点） |
| --- | ---: | ---: | ---: | ---: |
| 全区标准 | 397/512 | 404/512 | 20 / 13 | +1.37 [−0.78, +3.52] |
| 全区强相机扰动 | 383/512 | 394/512 | 24 / 13 | +2.15 [−0.20, +4.49] |
| 近底座强相机扰动 | 185/512 | 188/512 | 14 / 11 | +0.59 [−1.37, +2.54] |

候选合计多接稳 21 局。近底座组的区间跨零，工作台默认继续使用已发布策略。GPU 运行的权重、训练曲线和采样覆盖均随正式运行保存。[候选权重](../outputs/tower/gpu-20261208/feedback.pt) · [训练指标](../outputs/tower/gpu-20261208/metrics.md)

## 双视角观察模型

反馈候选读取前视和右腕图像、右臂关节和参考动作。观察模型使用示范与强相机扰动仿真的接触、夹取点偏差标签训练，按布局种子划分训练和验证。发布的双视角观察权重和输入数据的 SHA-256 记录在训练收据中。[观察权重](../models/vision/tower-grasp-dual.pt) · [监督训练收据](../outputs/tower/release/observer-fit.json)

从现有示范和原生仿真重新生成监督数据、训练观察模型可使用以下命令。默认从已经筛选的基础策略采强扰动数据。

```sh
python -m embodied_project.training.vision.collect_tower_grasp outputs/tower/bc-data-v1 outputs/tower/observer-data/demo-contact.npz
python -m embodied_project.training.vision.collect_tower_native outputs/tower/observer-data/native-contact.npz
python -m embodied_project.training.vision.fit_tower_grasp outputs/tower/rebuild/observer --models dual --device cuda --data outputs/tower/observer-data/demo-contact.npz outputs/tower/observer-data/native-contact.npz
```

## 当前反馈训练

九段策略执行到闭爪结束（控制步 123）和初抬 0.4 秒（步 131）时，反馈模型各有一次决定是否纠偏的机会。每次读取最近 0.3 秒的四帧前视、右腕 RGB、实测右臂关节角、参考命令与开局估计位置。双视角模型输出视觉特征、夹持判断与夹取点偏差。两个小型时序输入网络分别估计各动作相对等待的终局成功率差。每局最多介入一次。[策略实现](../src/embodied_project/policy/tower_feedback.py)

原动作始终是候选。四个纠偏动作分别把当前夹爪目标收紧或放松 0.05 rad、把初抬目标沿机械臂径向移动 ±3 mm。修正量在六个控制步内渐入。初抬结束时保留最后的关节偏置，后续上颠与接回沿用原策略的相对动作。

每个训练布局先运行已发布策略，再重放相同的前段指令，在两个决策点分别实际执行四种动作。用仿真真值核对方块与关节的位姿、速度、接触和阶段。任何已到达分支不能匹配时，整局退出学习样本，并单独计数。独立评测从开局执行冻结策略，提前失败也计入成功率。唯一的学习回报是最后接稳为 1、失败为 0。[训练采样](../src/embodied_project/training/reinforcement/tower_feedback/sampling.py) · [标准评测与记录](../src/embodied_project/evaluation/tower_suite.py)

先在一半训练种子上学习初抬后的动作价值，再在另一半种子上学习闭爪后的动作价值。闭爪时选择等待的回报，取冻结的初抬策略在该布局实际选中分支的结局。按独立验证布局的逐局净收益、退化次数和干预次数选择轮次与阈值。最终评测从开局实际运行两份策略，三类场景都按相同种子配对。[训练实现](../src/embodied_project/training/reinforcement/tower_feedback/fit.py)

正式配方按每个场景 512 个训练种子、128 个验证种子和 512 个独立评测种子运行。近底座成功率提升的 95% 配对区间下界须大于零，全区标准和强扰动两组下界均须高于 −2 个百分点。合格结果写入评测记录，工作台切换权重由独立发布决定。[GPU 启动、恢复和输出](tower-gpu.md) · [正式配置](../configs/training/tower-feedback.json)

## 相关工作与任务难度

### 红块为什么构成独立的操作目标

夹爪直接控制绿块，只能通过两块之间的接触给红块施力。绿块先承托红块，红块随后向上脱离支撑，最后须在绿块上重新接触并停稳。Lynch 与 Mason 用单关节机构研究了这类非抓持操作，包括通过接触力让物体进入自由飞行和完成抛接。Woodruff 与 Lynch 进一步按接触的建立、保持和断开来描述方块操作。对 Tower，最能说明难度的是这些物理状态的转换，以及早期夹持偏差如何传到最后的接回。九段关节指令只描述执行顺序。[Lynch & Mason，IJRR 1999](https://doi.org/10.1177/027836499901800105) · [Woodruff & Lynch，ICRA 2017](https://www.robotics.northwestern.edu/research/publications/planning-and-control-for-dynamic-nonprehensile-and-hybrid-manipulation-tasks.html)

动作和学习方法最接近的先例是 Kormushev 等人的翻饼实验。机械臂从人类示范初始化动作，通过整次尝试的回报改进轨迹，使饼在空中翻转 180° 后落回锅中。Tower 要求先夹稳一个可滑脱的 3 cm 方块，用它作接收面，目标是单次竖直颠接。Reist 与 D’Andrea 的 Blind Juggler 通过球拍曲率和撞击时的加速度，实现了开环稳定颠球。它说明预先规划的动作也能完成动态任务，同时明确了这种稳定性所依赖的物理条件。Tower 的发布策略用开局前视估计塔的位置，空中阶段执行预先生成的轨迹，其证据限于所测方块和接触条件。[Kormushev 等，IROS 2010](https://calinon.ch/papers/Kormushev-IROS2010.pdf) · [Reist & D’Andrea，T-RO 2012](https://blindjuggler.ethz.ch/wp-content/uploads/2024/09/tro2012.pdf)

TossingBot 从图像与解析抛体模型估计释放速度，再学习速度残差，以适应不同物体和落点。Tower 中可归因的学习成分是对逆运动学参考轨迹的模仿修正，以及按开局位置和整局回报选择抓取、初抬和上颠参数。DexCatch 则专门在不同手姿、物体和留出物体上评估接取策略。Tower 已有的泛化证据覆盖留出位置和相机扰动。方块尺寸、形状和接触材质固定，跨物体泛化仍是独立的实验问题。[Zeng 等，RSS 2019](https://tossingbot.cs.princeton.edu/paper.pdf) · [Lan 等，CoRL 论文集 2025](https://proceedings.mlr.press/v270/lan25a.html)

### 已发布回放能证明什么

下表按相同的 50 个物理初态统计两份终评。间隙取红块最低点到绿块最高点的垂直距离。前三项计数包含原失败回合在内的全部 50 次尝试。后两行在原有成功回合上增加最小峰值间隙条件，分母仍为 50。这是对保存结果的敏感性分析，正式判据为 8 mm。[正常条件逐局记录](../outputs/evaluation/course-release-92a5b60cee279e20-tower-normal/episodes.jsonl) · [强观测扰动逐局记录](../outputs/evaluation/course-release-92a5b60cee279e20-tower-strong/episodes.jsonl)

| 事件或回合结果 | 正常相机 | 强观测扰动 |
| --- | ---: | ---: |
| 曾将整塔举稳 | 49/50 | 48/50 |
| 曾达到有效腾空 | 45/50 | 48/50 |
| 有效腾空并接稳 20 个控制步，正式判据 | 41/50 | 44/50 |
| 原成功回合中，峰值间隙至少 12 mm | 29/50 | 30/50 |
| 原成功回合中，峰值间隙至少 15 mm | 5/50 | 4/50 |

正常条件的 41 个成功回合中，最大间隙中位数为 **13.3 mm**，无接触时长中位数为 **129 ms**，整局用时中位数为 **12.1 秒**。同一批回合里，红块中心相对上颠前的上升量中位数为 **53.1 mm**。这两个高度回答不同问题。前者衡量红绿块之间分开多远，后者还包含两块一起向上的运动。上升量由 20 Hz 位姿计算，取第 204–208 帧红块中心高度的中位数作为参考，取第 208–219 帧的最高点。间隙与无接触时长取 240 Hz 仿真内记录的指标。[颠接判定代码](../src/embodied_project/sim/envs/tower.py)

![代表性回放中的红绿块表面高度，以及成功率对最小腾空间隙的敏感性](figures/tower-flight-evidence.png)

左图为课程卡片上的正常成功案例，种子 270900095。圆点和方点是 20 Hz 回放采样，蓝色区域表示红块最低点高于绿块最高点。右图每个条件均为 50 局。[打开双视角回放](http://127.0.0.1:8765/#trajectory/sim~course-release-92a5b60cee279e20-tower-normal~tower--baseline--x0-y0-s270900095?report=e~course-release-92a5b60cee279e20-tower-normal)

### 对照课程评分

公告 §4.4 将自定义任务与方法的 6 分分为任务复杂度 3 分、方法贡献最多 2 分、成功率最多 0.5 分、分析最多 0.5 分。相关文献综述另列 2 分。复杂度列举了长时序、双臂协同、复杂或关节物体、指令跟随、显著障碍，也允许论证其他维度。Tower 的单臂、固定提示、刚性方块和开放桌面都很明确。可据实主张的复杂度是连续完成多阶段任务，以及夹持支撑物时控制另一物体的起飞、碰撞和接稳。正常条件 82% 超过成功率最高档的 50% 门槛。其余分项仍要分别说明贡献、效率和泛化，最终由教师评定。[课程评分表，第 4 页](../course/project_announcement.pdf)

### 同一布局下，学习改善了哪一步

三个控制器共用发布权重中的前视定位、相机校正、标称九段动作、逆运动学、关节限位与 20 Hz 控制时钟。几何组使用随塔位置调整的名义轨迹，包括在开发布局标定的固定抓取偏移。模仿组在这条轨迹上叠加专家示范的关节残差。发布组额外按开局位置和训练回报选择夹紧量、初抬姿态和上颠幅度等动作参数。三组在相同的 50 个种子上各测两种相机条件。几何与模仿组新录制 200 局，发布组复用已校验的相同协议 100 局。逐种子核对了初态指纹、场景区域、相机安装矩阵与成像扰动。[评测入口](../src/embodied_project/evaluation/tower_ablation.py) · [配对统计](../outputs/tower/release/ablation.json)

| 相机条件 | 控制器与逐局报告 | 夹住绿块 | 举稳 | 有效腾空 | 最终接稳 |
| --- | --- | ---: | ---: | ---: | ---: |
| 正常 | [纯几何](http://127.0.0.1:8765/#results/e~tower-ablation-92a5b60cee279e20-geometry-normal) | 49 | 44 | 40 | 33/50（66%） |
| 正常 | [加入模仿修正](http://127.0.0.1:8765/#results/e~tower-ablation-92a5b60cee279e20-imitation-normal) | 49 | 45 | 40 | 35/50（70%） |
| 正常 | [再加动作选择，发布版](http://127.0.0.1:8765/#results/e~course-release-92a5b60cee279e20-tower-normal) | 49 | 49 | 45 | 41/50（82%） |
| 强扰动 | [纯几何](http://127.0.0.1:8765/#results/e~tower-ablation-92a5b60cee279e20-geometry-strong) | 49 | 44 | 39 | 29/50（58%） |
| 强扰动 | [加入模仿修正](http://127.0.0.1:8765/#results/e~tower-ablation-92a5b60cee279e20-imitation-strong) | 49 | 44 | 38 | 34/50（68%） |
| 强扰动 | [再加动作选择，发布版](http://127.0.0.1:8765/#results/e~course-release-92a5b60cee279e20-tower-strong) | 49 | 48 | 48 | 44/50（88%） |

![相同布局上三个控制器从夹持、举稳、腾空到接稳的达成局数](figures/tower-control-ablation.png)

每种条件中三组都曾在 49 局夹住绿块。强扰动下，模仿组和发布组分别有 38、48 局达到有效腾空，最终分别接稳 34、44 局。按种子比较，发布版相对模仿组救回 11 局、退化 1 局，净增 **20 个百分点**。正常条件下同一比较救回 9 局、退化 3 局，净增 **12 个百分点**。只加模仿修正的净收益分别为正常 +4、强扰动 +10 个百分点，两组区间均跨零。区间按种子对整局成功差有放回重采样 10,000 次，取 2.5% 和 97.5% 分位数。[强扰动救回案例，同步回放](http://127.0.0.1:8765/#trajectory/sim~course-release-92a5b60cee279e20-tower-strong~tower--strong_observation--x0-y0-s270900056/sim~tower-ablation-92a5b60cee279e20-imitation-strong~tower--strong_observation--x0-y0-s270900056?report=e~tower-ablation-92a5b60cee279e20-imitation-strong) · [强扰动退化案例，同步回放](http://127.0.0.1:8765/#trajectory/sim~course-release-92a5b60cee279e20-tower-strong~tower--strong_observation--x0-y0-s270900077/sim~tower-ablation-92a5b60cee279e20-imitation-strong~tower--strong_observation--x0-y0-s270900077?report=e~tower-ablation-92a5b60cee279e20-imitation-strong)

| 同种子成功率差及 95% 配对区间 | 正常相机（百分点） | 强观测扰动（百分点） |
| --- | ---: | ---: |
| 模仿组减几何组 | +4 [−10, +18] | +10 [−4, +24] |
| 发布组减模仿组 | +12 [0, +26] | +20 [+8, +32] |
| 发布组减几何组 | +16 [0, +32] | +30 [+14, +46] |

**执行成本。** 以两组成功回合各自的中位数计，几何组约 12.3 秒，模仿组与发布组约 12.1 秒。另在本机 Intel Core Ultra 5 338H 上将相同回放的首帧输入各控制器，预热后从图像和关节读数就绪计时，到关节目标返回为止。正常相机下，三组首步中位数依次为 6.94、7.80、7.33 ms。强扰动下分别为 7.53、7.85、8.32 ms，发布组第 95 百分位为 11.17 ms。后续 64 个目标从预先生成的计划读取，强扰动发布组每次调用的平均耗时按布局取中位数为 0.85 µs。仿真推进、渲染和设备通信在计时区间外。[逐布局计时](../outputs/tower/release/ablation-timing.json)

**泛化范围。** 这些结果支持动作选择改善了完整中央格内、给定相机条件下的表现。另一批本机留出布局中，发布策略在全区强扰动成功 383/512，在近底座四分之一格强扰动成功 182/512。较早的局部策略对照在另一批近底座布局上把接稳数从 149 提到 190/512。位置仍会显著影响成功率。目前的三组对照测得的是在模仿基础上增加动作选择的收益，单独启用动作选择的效果尚无对应测量。[本机留出布局结果](../outputs/tower/gpu-20261208/recorded-evaluation.json) · [局部策略对照](../outputs/tower/release/test/)

复核或补录轨迹、重新计时分别使用以下命令。每份对照报告直接支持前视、腕视与同种子配对回放。

```shell
python -m embodied_project.evaluation.tower_ablation --workers 3
python -m embodied_project.evaluation.tower_ablation --timing
```

## 复现入口

从仓库根目录可重新打包 GPU 训练输入。包内的 `docs/tower-gpu.md` 给出平台环境安装与启动命令。

```sh
tar -czf tower-feedback-gpu.tar.gz --exclude=__pycache__ --exclude='*.pyc' pyproject.toml uv.lock src/embodied_project assets/robots/so101 configs/plugins.yaml configs/calibration configs/training/tower-feedback.json models/policies/tower-near-base.npz models/vision/tower-grasp-dual.pt docs/tower-gpu.md
```

在项目根目录使用装好仿真依赖和 Vulkan 驱动的环境。以下第一条只校验已有的两组配对记录及其权重绑定。第二条执行六次原生仿真。完整重测每个条件 512 局，使用独立输出文件。对照基线时在相同参数后加 `--base models/policies/tower.npz`。

```shell
python -m pytest -q tests/test_tower_release.py
python -m embodied_project.evaluation.tower_policy outputs/tower/recheck/smoke.json --workers 1 --start 7000000 --layouts 2
python -m embodied_project.evaluation.tower_policy outputs/tower/recheck/selected.json --workers 3 --start 7000000 --layouts 512
```

从保留的原始基线重建近底座策略，输出目录会生成 `near-macro.npz` 和训练记录。重新搜索受仿真数值差异影响，复测发布成绩使用上表的固定权重。

```shell
python -m embodied_project.training.reinforcement.tower_macro_search outputs/tower/rebuild/near-macro --base models/policies/tower.npz --workers 4
```

从原始示范重建父策略时，已有数据可从 `outputs/tower/bc-data-v1` 读取。新机器可先用 `collect_tower` 按布局及象限重采，模拟器会同时保留成功和失败轨迹。以下为 PowerShell 命令。

```powershell
$run = 'outputs/tower/rebuild/parent'
python -m embodied_project.training.imitation.collect_tower --output outputs/tower/bc-data-v1 --train 120 --validation 30 --workers 4
python -m embodied_project.training.imitation.verify_tower outputs/tower/bc-data-v1
python -m embodied_project.training.imitation.fit_tower outputs/tower/bc-data-v1 $run
python -m embodied_project.training.reinforcement.tower $run --workers 4
python -m embodied_project.training.reinforcement.refine_tower $run --workers 4
python -m embodied_project.training.reinforcement.tower_curriculum $run --workers 4
python -m embodied_project.training.imitation.fit_tower_camera $run
python -m embodied_project.evaluation.tower $run --workers 4
```

最后一条命令将相机校正与父策略合并为 `$run/release.npz`，并复测行为克隆与父策略。把这份文件传给近底座搜索的 `--base` 即可从重建的父策略继续。
