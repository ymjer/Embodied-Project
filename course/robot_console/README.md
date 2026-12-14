# SO-101 Robot Console

The desktop and headless console run a student-supplied Python policy for Lift,
Stack, and Sort. Supply your own policy file (dummy_eval.py) and its dependencies. One recorded Lift episode is included for simulation.

## Setup

Use Python 3.12 on Linux.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Desktop mode also needs Tkinter. For live followers and the **Find left** and
**Find right** buttons, use the lab's LeRobot environment or install the
Feetech extra for the tested LeRobot version.

```bash
.venv/bin/python -m pip install 'lerobot[feetech]==0.7.0'
```

## Live console

```bash
.venv/bin/python scripts/robot_console.py /path/to/dummy_eval.py 
```

Use **Device ports** to select the actual camera and serial paths and each
arm's saved calibration ID. Sort needs both calibrated followers. 
Headless mode accepts `--left-camera`,
`--front-camera`, `--right-camera`, `--left-port`, and `--left-id` as well.
Available operations are `reset`, `check`, `run`, and `release`. Run checks
readiness before moving. Esc in desktop mode or Ctrl+C in headless mode stops
new commands. Support the arms before releasing torque.

## Submission interface

Use the reference script `dummy_eval.py` as your starting file. The console loads it
through `scripts/policy_adapter.py`.

Export `DummyPolicyConfig` and `DummyPolicy`. The console constructs the config
with `policy_type="single_arm"` for Lift and Stack or `"dual_arm"` for Sort,
then calls `DummyPolicy(config=...)` and its optional `reset()`.

`get_action(observation)` or `get_actions(observation)` receives:

- `images` with RGB uint8 frames of shape `(480, 640, 3)`. Lift and Stack
  receive `front` and `wrist`. Sort receives `front`, `left_wrist`, and
  `right_wrist`.
- `state` with `right_arm` and, for Sort, `left_arm`. Each is a six-value
  vector. `arm` is an alias for the right arm.
- `prompt` with the selected task instruction.

Return one target vector or an array of sequential targets. Lift and Stack
use six values. Sort uses twelve in left-arm then right-arm order. Each arm
uses shoulder pan, shoulder lift, elbow flex, wrist flex, and wrist roll,
followed by gripper opening in percent.
By default, the five joints use normalized values (−100 to 100) for both inputs and targets. Uncheck **Normalized** or pass `--no-normalized` to use degrees.
