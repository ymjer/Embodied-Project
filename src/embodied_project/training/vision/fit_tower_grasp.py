"""Fit a Tower grasp observer and score withheld layouts against image ablations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.artifacts import digest
from embodied_project.perception.tower_grasp import (
    FORMAT,
    POSITION_SCALE_M,
    VIEWS,
    GraspObserver,
)
from embodied_project.workspace import write_json


def metrics(prediction, poses, held):
    contact = prediction[:, 5] >= 0
    tp = int(np.sum(contact & held))
    fp = int(np.sum(contact & ~held))
    fn = int(np.sum(~contact & held))
    tn = int(np.sum(~contact & ~held))
    error = 1000 * np.linalg.norm(prediction[:, :3] * POSITION_SCALE_M - poses[:, :3], axis=1)
    return {
        "frames": len(held),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "false_positive_rate": fp / max(1, tn + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "pinch_median_mm": float(np.median(error)),
        "pinch_p95_mm": float(np.percentile(error, 95)),
    }


def fit(data, views, device, epochs, batch_size, name, out, sources):
    torch.manual_seed(312)
    model = GraspObserver(views).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    xy = torch.from_numpy(data["pose"]).to(device) / POSITION_SCALE_M
    held = torch.from_numpy(data["held"].astype(np.float32)).to(device)
    q = torch.from_numpy(data["q"]).to(device)
    rgb = {v: torch.from_numpy(data[v]).to(device) for v in views}
    train = np.flatnonzero(data["train"])
    valid = np.flatnonzero(~data["train"])
    if not len(train) or not len(valid) or set(data["seed"][train]) & set(data["seed"][valid]):
        raise ValueError("Expected nonempty disjoint train and validation layouts")

    def forward(indices):
        idx = torch.as_tensor(indices, device=device)
        return model({v: pixels[idx] for v, pixels in rgb.items()}, q[idx])

    history = []
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(720 + epoch).permutation(train)
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            idx = torch.as_tensor(indices, device=device)
            prediction = forward(indices)
            loss = F.smooth_l1_loss(prediction[:, :5], xy[idx]) + F.binary_cross_entropy_with_logits(
                prediction[:, 5], held[idx]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            pred = np.concatenate(
                [forward(valid[i : i + batch_size]).cpu().numpy() for i in range(0, len(valid), batch_size)]
            )
        scores = {}
        for domain in np.unique(data["domain"][valid]):
            same = data["domain"][valid] == domain
            for label, mask in [
                ("all", same),
                ("near", same & data["near"][valid]),
                ("close", same & (data["phase"][valid] == 1)),
            ]:
                if np.any(mask):
                    report = metrics(pred[mask], data["pose"][valid][mask], data["held"][valid][mask])
                    report["layout_seeds"] = len(np.unique(data["seed"][valid][mask]))
                    scores[f"{domain}/{label}"] = report
        history.append({"epoch": epoch + 1, "metrics": scores})
        print(
            name,
            epoch + 1,
            {k: round(s["f1"], 3) for k, s in scores.items() if k.endswith("/all")},
            flush=True,
        )
    state = {
        "format": FORMAT,
        "views": list(views),
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
        "epochs": epochs,
        "inputs": sources,
    }
    torch.save(state, out / f"{name}.pt")
    hardware = getattr(torch, device.type).get_device_name(device) if device.type != "cpu" else "CPU"
    write_json(
        out / f"{name}.json",
        {
            "views": views,
            "train_frames": len(train),
            "train_layout_seeds": len(set(data["seed"][train])),
            "threshold": 0.5,
            "device": str(device),
            "hardware": hardware,
            "inputs": sources,
            "history": history,
            "final": history[-1]["metrics"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "xpu", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--models", nargs="+", choices=("joints", "front", "dual"), default=["joints", "front", "dual"]
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Expected positive training sizes")
    if args.device != "cpu" and not getattr(torch, args.device).is_available():
        parser.error(f"{args.device} is unavailable in this PyTorch environment")
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f"{name}.pt").exists() for name in args.models):
        parser.error("Use a fresh observer output path")
    torch.set_num_threads(1)
    shards = []
    for path in args.data:
        with np.load(path, allow_pickle=False) as archive:
            part = dict(archive)
        if "domain" not in part:
            part["domain"] = np.full(len(part["seed"]), "demo")
        shards.append(part)
    data = {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}
    sources = {p.name: digest(p) for p in args.data}
    for name in args.models:
        views = {"joints": (), "front": ("front",), "dual": VIEWS}[name]
        fit(data, views, torch.device(args.device), args.epochs, args.batch_size, name, args.output, sources)


if __name__ == "__main__":
    main()
