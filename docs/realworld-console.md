# SO-101 真机控制台对接与测试说明

仓库已对接课程真机控制台 [robot_console.py](../course/robot_console/scripts/robot_console.py)，可直接提交 [course/robot_console/dummy_eval.py](../course/robot_console/dummy_eval.py) 运行 Lift、Stack 和 Sort 三项实机评测任务。底层桥接实现位于 [console.py](../src/embodied_project/deployment/console.py)。

## 1. 本机离线联调与自检（无需连接硬件）

在仓库根目录下使用项目虚拟环境即可验证策略权重指纹、实拍画面视觉推理延迟，以及控制台三项任务的完整状态机：

```powershell
# 1) 三任务策略加载、预热延迟及双单位（归一化 / 角度）自检
.\.venv\Scripts\python.exe course/robot_console/dummy_eval.py --task all

# 2) 通过官方控制台的无头仿真模式（使用 datasets/eai 实拍视频 + 虚拟从臂）逐项核验
.\.venv\Scripts\python.exe course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py --headless --simulate --recordings datasets/eai --task lift --operation check
.\.venv\Scripts\python.exe course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py --headless --simulate --recordings datasets/eai --task stack --operation check
.\.venv\Scripts\python.exe course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py --headless --simulate --recordings datasets/eai --task sort --operation check

# 3) 运行真机桥接与控制台契约回归测试
.\.venv\Scripts\python.exe -m pytest -q tests/test_robot_console.py
```

桌面模式下也可直接打开控制台 GUI 预览三路实拍视频流与实时关节指令表：

```powershell
.\.venv\Scripts\python.exe course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py --simulate --recordings datasets/eai
```

## 2. 实验室 Linux 真机部署与运行

真机推理**不需要**安装 `sapien`、Vulkan 渲染驱动或 `gymnasium`。在实验室已配置 `lerobot[feetech]==0.7.0` 的 Python（3.10–3.12）环境中，只需确保具备 `numpy<2`、`pyyaml`、`opencv-python`（或 `opencv-python-headless`）、`Pillow`、`av`、`torch` 与 `torchvision`，并拉取仓库 `models/` 下的 Git LFS 权重即可。

```bash
# 拉取发布权重并校验 SHA256
git lfs pull
python -m embodied_project.deployment verify

# 启动桌面真机控制台（在界面中选择串口、相机端口与 Calibration ID，依次执行 Reset -> Check readiness -> Run policy）
python course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py

# 或使用命令行无头模式（以 Lift 为例；Sort 需同时传入 --left-port、--left-id、--left-camera）
python course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py \
  --headless --task lift --operation run \
  --front-camera /dev/video4 --right-camera /dev/video0 \
  --right-port /dev/ttyACM0 --right-id eai-robot-right-follower-arm
```

## 3. 标定与运行参数说明

控制台桥接层已针对现场真机差异做了自动适配，默认零配置即可工作，同时保留环境变量覆盖能力：

| 机制 / 环境变量 | 默认行为与现场用法 |
| --- | --- |
| 任务动态路由 | `policy_adapter.py` 初始化仅区分 `single_arm` 与 `dual_arm`；`DummyPolicy` 根据 `observation["prompt"]` 自动路由到 `lift`、`stack` 或 `sort` 发布策略，并在初始化阶段完成网络预热，避免首帧推理卡顿。 |
| 双单位制与编码器跨度自适应 | 同时兼容控制台默认的 `--normalized`（`[-100, 100]` + 夹爪 `%`）与 `--no-normalized`（角度 `°` + 夹爪 `%`）。在归一化模式下自动接入控制台 `set_normalized_scales` 传入的现场从臂编码器跨度，并按控制台限位裁剪避免越界告警。 |
| `EMBODIED_RIGHT_CALIBRATION`、`EMBODIED_LEFT_CALIBRATION` | 可选。若显式指定 LeRobot 标定 JSON，桥接层会按该文件换算对应臂全部 6 个关节；未显式指定时，若本机 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/` 存在实测标定（如 `so101_rf.json` / `so101_lf.json`），默认自动启用（右臂仅采用实测夹爪第 6 关节，左臂采用全 6 关节），可设 `EMBODIED_AUTO_LEROBOT_CAL=0` 关闭。 |
| `EMBODIED_GRIPPER_SQUEEZE_RAD`、`EMBODIED_LEFT_GRIPPER_SQUEEZE_RAD` | 闭合阶段（`< 0.45 rad`）平滑叠加的额外夹紧余量，默认右臂 `0.22 rad`、左臂 `0.30 rad`，不影响张开与松爪；设为 `0` 可关闭。 |
| `EMBODIED_STACK_USE_LIFT_GRASP`、`EMBODIED_STACK_Z_EXTRA_M` | 默认开启（`1`）。Stack 实机抓取复用 Lift 控制器，开局前 3 帧中位数定位绿块后按同坐标系 IK 顶放并锁定手腕必释放（默认顶面余量 `0.003 m`）；设为 `0` 可回退原始 Stack 精放策略。 |
| `EMBODIED_SORT_DIRECT` | 默认开启（`1`）。Sort 实机端关闭易在真实腕视上误判的 `pickup_guard`、`fast_handoff` 与 `guarded_stages`，按右臂→左臂顺序完整执行分拣；设为 `0` 可回退仿真门控。 |
| `EMBODIED_DEVICE` | 默认自动检测 `cuda`，无 GPU 时回退 `cpu`；可显式设为 `cpu` 或 `cuda`。 |
| `EMBODIED_PACE_30HZ` | 默认开启（`1`）。策略内部控制律按 `20 Hz` 设计，而控制台按 `30 Hz` 循环；开启后在快速推理步自动输出带中点插值的 2 帧短序列（`2:3` 节拍对齐至真实时间 `20 Hz`），若 CPU 视觉步耗时已达 `50 ms` 则单帧直出，不叠加额外延迟。 |
