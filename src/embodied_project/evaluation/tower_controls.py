"""Matched Tower controls using the released camera calibration and nominal IK plan."""
import numpy as np

from embodied_project.artifacts import asset_path
from embodied_project.policy.registry import PolicySpec
from embodied_project.policy.tower import TowerPolicy
from embodied_project.policy.tower_plugin import configure


class NominalTowerPolicy(TowerPolicy):
    def __init__(self, checkpoint, *, imitation):
        super().__init__(checkpoint)
        self.imitation = imitation
        # Some experimental checkpoints also carry a return table for the toss phase.
        self.model.pop("launch_returns", None)

    def start(self, xy, initial):
        self.commands = self.plan(xy, initial, np.zeros(5), clone=self.imitation)


def build_geometry(context, options):
    return NominalTowerPolicy(asset_path(context.root, options["artifact"]), imitation=False)


def build_imitation(context, options):
    return NominalTowerPolicy(asset_path(context.root, options["artifact"]), imitation=True)


def control(name, label, build, training, model):
    return PolicySpec(name, label, build, ("tower",),
                      {"artifact": {"label": "共用定位与控制权重"}, "sha256": {"label": "权重 SHA-256"}},
                      resolve=configure, input_mode=lambda _: "camera", on_demand=True,
                      reporting={"training": training, "model": model})


geometry = control("tower_geometry", "举塔 · 纯几何控制", build_geometry,
                   "使用发布版的视觉标定与名义路点，动作由逆运动学生成。",
                   "根据前视定位和初始关节角，生成九段六关节目标。")
imitation = control("tower_imitation", "举塔 · 几何与模仿修正", build_imitation,
                    "使用同一套视觉标定与逆运动学，加入从专家示范拟合的关节轨迹残差。",
                    "在九段名义轨迹上叠加按塔位置选取的模仿修正。")
