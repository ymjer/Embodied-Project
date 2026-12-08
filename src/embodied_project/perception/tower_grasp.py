"""Learned Tower contact observations from RGB cameras and measured right-arm joints."""

import cv2
import numpy as np
import torch
from torch import nn

VIEWS = ("front", "right_wrist")
SIDE = 64
POSITION_SCALE_M = 0.025
FORMAT = "tower_grasp_observer_v1"


def rgb_input(image):
    return cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()


def grasped(metrics):
    return bool(metrics["base_held"] and metrics["tower_intact"] and not metrics["touching_red"])


def pose_target(geometry, q, green, red):
    """Green relative to the nominal pinch point in tool coordinates, plus red/green XY offset."""
    tool = geometry.arm.gripper(q)
    offset = tool[:3, :3].T @ (green - tool[:3, 3]) - geometry.cube_in_gripper
    return np.asarray([*offset, *(red[:2] - green[:2])], dtype=np.float32)


class GraspObserver(nn.Module):
    def __init__(self, views=VIEWS):
        super().__init__()
        self.views = tuple(views)
        self.encoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(3, 12, 5, 2, 2),
                nn.ReLU(),
                nn.Conv2d(12, 24, 5, 2, 2),
                nn.ReLU(),
                nn.Conv2d(24, 32, 3, 2, 1),
                nn.ReLU(),
                nn.AvgPool2d(2),
                nn.Flatten(),
                nn.Linear(32 * 4 * 4, 64),
                nn.ReLU(),
            )
            for _ in self.views
        )
        self.joints = nn.Sequential(nn.Linear(6, 48), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(48 + 64 * len(self.views), 96), nn.ReLU(), nn.Linear(96, 6))

    def encode(self, rgb, q):
        features = [self.joints(q)]
        for view, encoder in zip(self.views, self.encoders):
            features.append(encoder(rgb[view].float() / 255.0))
        return self.readout[1](self.readout[0](torch.cat(features, dim=1)))

    def forward(self, rgb, q):
        return self.readout[2](self.encode(rgb, q))

    @classmethod
    def load(cls, path, device="cpu"):
        saved = torch.load(path, weights_only=True, map_location=device)
        if saved["format"] != FORMAT:
            raise ValueError("Unknown Tower grasp observer")
        model = cls(saved["views"]).to(device)
        model.load_state_dict(saved["model"])
        return model.eval()
