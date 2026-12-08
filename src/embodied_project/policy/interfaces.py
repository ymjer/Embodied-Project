"""Shared contracts for the course joint-control strategies."""
# The published tabletop actor checkpoints encode these three channels in this order.
ENCODED_TASKS = ("lift", "stack", "sort")
DEVICE = {"label": "计算设备", "description": "自动选择可用的 CUDA 显卡或 CPU。",
          "type": "string", "default": "auto", "choices": ["auto", "cpu", "cuda"]}
