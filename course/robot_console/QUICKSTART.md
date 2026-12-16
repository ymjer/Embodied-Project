# SO-101 真机最简操作手册

以下命令均在仓库根目录 `Embodied-Project/` 下执行，提交策略文件为同目录下的 `course/robot_console/dummy_eval.py`。

## 1. 首次准备（实验室 Linux）

无需安装 `sapien`。在已装好 `lerobot[feetech]==0.7.0`（及 Tkinter）的 Python 3.10–3.12 环境中执行：

```bash
git lfs pull
python -m pip install "numpy>=1.26,<2" pyyaml "opencv-python-headless>=4.8,<5" Pillow av torch torchvision
python course/robot_console/dummy_eval.py --task all
```

最后一条命令打印出 `[lift]`、`[stack]`、`[sort]` 的输出维度与耗时即表示权重和推理正常。

## 2. 真机上机 4 步（GUI 模式）

```bash
python course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py
```

1. **配端口**：在右侧 `Device ports` 选好相机（Lift/Stack 需 `Front` + `Right wrist`，Sort 另需 `Left wrist`）、从臂串口（可点 `Find left` / `Find right` 拔插识别）并填写本机保存的 `Calibration ID`，点击 **Apply ports**。
2. **选任务**：底部选择 `Lift`、`Stack` 或 `Sort`（保持顶部 `Normalized` 默认勾选即可）。
3. **复位与就绪检查**：点击 **Reset** 让机械臂回到起始位，再点击 **Check readiness**（状态变为 `Ready`）。
4. **运行与结束**：按任务要求摆好方块，点击 **Run policy**（自动限时 45 秒；按 `Esc` 或右上角红色按钮急停；测试结束**用手托住机械臂**后再点 **Release torque**）。

## 3. 无头命令行与离线自测

```bash
# 无真机时：用实拍录像 + 虚拟从臂打开控制台联调
python course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py --simulate --recordings datasets/eai

# 真机命令行直跑（以 Lift 为例；Sort 需补齐 --left-port、--left-id、--left-camera）
python course/robot_console/scripts/robot_console.py course/robot_console/dummy_eval.py \
  --headless --task lift --operation run \
  --front-camera /dev/video4 --right-camera /dev/video0 \
  --right-port /dev/ttyACM0 --right-id <右臂Calibration_ID>
```

## 4. 可选环境变量（一般无需设置）

- 指定现场重标定后的 LeRobot JSON：`EMBODIED_RIGHT_CALIBRATION=/path/to/right.json`、`EMBODIED_LEFT_CALIBRATION=/path/to/left.json`
- 强制推理设备：`EMBODIED_DEVICE=cuda`（默认自动优先 GPU，无 GPU 用 CPU）
