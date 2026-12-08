"""Fit terminal-return differences backwards through the two decision times."""

import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.artifacts import digest
from embodied_project.perception.tower_grasp import VIEWS, GraspObserver
from embodied_project.policy.tower_feedback import (
    FORMAT,
    PIXEL_SHAPE,
    STATE_SHAPE,
    ReturnHead,
    encode,
    select_option,
)
from embodied_project.evaluation.tower_policy import DOMAINS
from embodied_project.training.weights import _atomic_torch_save
from embodied_project.workspace import PROJECT_ROOT, write_json

MARGINS = (0.0, 0.05, 0.10, 0.20, 0.40, 1.0)


def sample_files(root, plan, split):
    first, count = plan[split]
    return [
        (seed, d, root / split / f"{seed}-{domain}.npz")
        for seed in range(first, first + count)
        for d, domain in enumerate(DOMAINS)
    ]


def dataset(files, plan, token, observer):
    cases, features = [], []
    for start in range(0, len(files), plan["batch_size"]):
        images, states = [], []
        for seed, d, path in files[start : start + plan["batch_size"]]:
            with np.load(path, allow_pickle=False) as z:
                if (str(z["plan"]), int(z["seed"]), int(z["domain"])) != (token, seed, d):
                    raise ValueError(f"Unexpected seed or sampling plan in {path}")
                reached, returns, base = z["reached"], z["returns"], int(z["base"])
                pixels, state = z["pixels"], z["state"]
                if (
                    pixels.shape != (2, *PIXEL_SHAPE)
                    or state.shape != (2, *STATE_SHAPE)
                    or reached.shape != (2,)
                    or returns.shape != (2, len(plan["options"]) + 1)
                    or (reached[1] and not reached[0])
                    or not np.isin(returns, [-1, 0, 1]).all()
                    or not np.all(returns[~reached] == -1)
                    or not np.all(returns[reached, 0] == base)
                ):
                    raise ValueError(f"Inconsistent terminal branches or camera windows in {path}")
                images.extend(pixels)
                states.extend(state)
                cases.append((seed, d, base, reached, returns, int(z["rollouts"]), int(z["steps"])))
        # Bound GPU memory regardless of the number of simulator layouts.
        for j in range(0, len(states), plan["batch_size"]):
            end = j + plan["batch_size"]
            features.append(encode(observer, np.stack(images[j:end]), np.stack(states[j:end])).cpu().numpy())
    names = ("seed", "domain", "base", "reached", "returns", "rollouts", "steps")
    data = {k: np.array(v) for k, v in zip(names, zip(*cases))}
    data["x"] = np.concatenate(features).reshape(len(files), 2, STATE_SHAPE[0], -1)
    data["valid"] = np.all((data["returns"] >= 0).all(axis=2) | ~data["reached"], axis=1)
    return data


def coverage(data):
    result = {}
    for i, name in enumerate(DOMAINS):
        group = data["domain"] == i
        valid = group & data["valid"]
        alternatives = data["returns"][:, :, 1:]
        rescued = (alternatives == 1).any(axis=(1, 2))
        harmed = (alternatives == 0).any(axis=(1, 2))
        result[name] = {
            "layouts": int(group.sum()),
            "replay_mismatches": int((group & ~valid).sum()),
            "rollouts": int(data["rollouts"][group].sum()),
            "steps": int(data["steps"][group].sum()),
            "reached": data["reached"][valid].sum(0).tolist(),
            "base": int(data["base"][valid].sum()),
            "rescuable": int(np.sum(valid & (data["base"] == 0) & rescued)),
            "harm_possible": int(np.sum(valid & (data["base"] == 1) & harmed)),
        }
    return result


def apply_choice(data, phase, scores, margin, waiting):
    """If the earlier choice is wait, use the frozen later policy's observed terminal outcome."""
    choice = np.where(data["reached"][:, phase] & data["valid"], select_option(scores, margin), 0)
    result = waiting.copy()
    changed = np.flatnonzero(choice)
    result[changed] = data["returns"][changed, phase, choice[changed]]
    return result, choice


def validation_counts(data, result, choices):
    counts = {}
    for i, name in enumerate(DOMAINS):
        mask = data["valid"] & (data["domain"] == i)
        base = data["base"][mask]
        diff = result[mask] - base
        counts[name] = {
            "layouts": len(base),
            "base": int(sum(base)),
            "success": int(sum(result[mask])),
            "gained": int(sum(diff > 0)),
            "lost": int(sum(diff < 0)),
            "interventions": int(sum(choices[mask])),
        }
    return counts


def choose_margin(data, phase, scores, waiting, later_acted):
    best = None
    for margin in MARGINS:
        result, choice = apply_choice(data, phase, scores, margin, waiting)
        counts = validation_counts(data, result, (choice != 0) | later_acted)
        gains = [v["gained"] - v["lost"] for v in counts.values()]
        if min(gains) < 0:
            continue
        rank = (sum(gains), -int(np.count_nonzero(choice)), margin)
        if best is None or rank > best[0]:
            best = rank, margin, counts
    if best is None:
        raise ValueError("The wait policy does not satisfy the validation comparison")
    return best[1:]


def terminal_targets(data, phase, waiting, indices):
    return (data["returns"][indices, phase, 1:] - waiting[indices, None]).astype(np.float32)


def fit_phase(phase, train, valid, split, waiting, val_waiting, later_acted, plan, device):
    indices = np.flatnonzero(split & train["valid"] & train["reached"][:, phase])
    holdout = np.flatnonzero(valid["valid"] & valid["reached"][:, phase])
    if not len(indices):
        raise ValueError(f"No verified decision states for phase {phase} in this training split")
    x = torch.as_tensor(train["x"][indices, phase], device=device)
    y = torch.as_tensor(terminal_targets(train, phase, waiting, indices), device=device)
    vx = torch.as_tensor(valid["x"][:, phase], device=device)
    target = terminal_targets(valid, phase, val_waiting, holdout)
    head = ReturnHead(x.shape[-1], y.shape[-1]).to(device)
    head.center.copy_(x.mean(dim=(0, 1)))
    head.scale.copy_(x.std(dim=(0, 1), unbiased=False).clamp_min(0.001))
    optimizer = torch.optim.AdamW(head.parameters(), lr=plan["learning_rate"])
    history = []
    best_rank = None
    rng = np.random.default_rng(plan["seed"] + phase)
    for epoch in range(plan["epochs"]):
        order = rng.permutation(len(x))
        total = 0.0
        for start in range(0, len(x), plan["batch_size"]):
            batch = torch.as_tensor(order[start : start + plan["batch_size"]], device=device)
            loss = F.mse_loss(head(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        with torch.no_grad():
            scores = head(vx).cpu().numpy()
        margin, counts = choose_margin(valid, phase, scores, val_waiting, later_acted)
        val_loss = float(np.square(scores[holdout] - target).mean()) if len(holdout) else None
        history.append(
            {
                "epoch": epoch + 1,
                "train_mse": total / len(x),
                "validation_mse": val_loss,
                "margin": margin,
                "validation": counts,
            }
        )
        rank = (
            sum(v["gained"] - v["lost"] for v in counts.values()),
            -sum(v["lost"] for v in counts.values()),
            -sum(v["interventions"] for v in counts.values()),
            -(val_loss or 0.0),
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_epoch, best_margin = epoch + 1, margin
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return (
        head.eval(),
        best_margin,
        {
            "train_layouts": len(x),
            "validation_layouts": len(holdout),
            "selected_epoch": best_epoch,
            "history": history,
        },
    )


def train(root, plan, token, device_name, source, source_id):
    receipt, checkpoint = root / "training.json", root / "feedback.pt"
    files = [sample_files(source, plan, part) for part in ("train", "validation")]
    data_ids = [
        hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for _, _, p in split)).hexdigest() for split in files
    ]
    if receipt.is_file():
        saved = json.loads(receipt.read_bytes())
        if (saved["plan"], saved["samples"], saved["checkpoint"]) != (token, data_ids, digest(checkpoint)):
            raise ValueError("Completed training has different samples or weights")
        return
    torch.manual_seed(plan["seed"])
    torch.set_num_threads(1)
    device = torch.device(device_name)
    observer = GraspObserver.load(PROJECT_ROOT / plan["observer"], device)
    if observer.views != VIEWS:
        raise ValueError("Feedback training requires a dual-view observer")
    train, valid = (dataset(split, plan, source_id, observer) for split in files)
    # The early head sees later decisions from a head that never fitted those seeds.
    seed_order = np.random.default_rng(plan["seed"]).permutation(np.unique(train["seed"]))
    late_fold = np.isin(train["seed"], seed_order[::2])
    waiting, val_waiting = train["base"].copy(), valid["base"].copy()
    later_acted = np.zeros(len(val_waiting), bool)
    heads, margins, scores = {}, {}, {}
    for phase, split in ((1, late_fold), (0, ~late_fold)):
        head, margin, scores[phase] = fit_phase(
            phase, train, valid, split, waiting, val_waiting, later_acted, plan, device
        )
        heads[phase] = {k: v.cpu() for k, v in head.state_dict().items()}
        margins[phase] = margin
        if phase == 1:
            with torch.no_grad():
                pred = head(torch.as_tensor(train["x"][:, phase], device=device)).cpu().numpy()
                vp = head(torch.as_tensor(valid["x"][:, phase], device=device)).cpu().numpy()
            waiting, _ = apply_choice(train, phase, pred, margin, waiting)
            val_waiting, choice = apply_choice(valid, phase, vp, margin, val_waiting)
            later_acted = choice != 0
    _atomic_torch_save(
        {
            "format": FORMAT,
            "base": plan["base_sha256"],
            "observer": plan["observer_sha256"],
            "features": train["x"].shape[-1],
            "options": len(plan["options"]),
            "corrections": plan["options"],
            "heads": [heads[0], heads[1]],
            "margins": [margins[0], margins[1]],
        },
        checkpoint,
    )
    hardware = getattr(torch, device.type).get_device_name(device) if device.type != "cpu" else "CPU"
    report = {
        "plan": token,
        "checkpoint": digest(checkpoint),
        "samples": data_ids,
        "sampling_plan": source_id,
        "hardware": hardware,
        "device": device_name,
        "torch_version": str(torch.__version__),
        "margins": [margins[0], margins[1]],
        "stages": scores,
        "coverage": {"train": coverage(train), "validation": coverage(valid)},
    }
    write_json(receipt, report)
    print(
        json.dumps({"hardware": hardware, "margins": report["margins"], "coverage": report["coverage"]}),
        flush=True,
    )
