"""Train the FNO surrogate.

Trains the single-step operator that every TRIPWIRE rollout and every trigger
is evaluated on. Supports training several models with different seeds, which
is what the ``ensemble_spread`` trigger needs.

Objective
---------
Relative L2 error, the standard loss in the neural-operator literature:

    L = mean_b ||pred_b - target_b||_2 / ||target_b||_2

Relative rather than absolute error matters because enstrophy varies
substantially between trajectories and across time within a trajectory; an
absolute MSE would let the model concentrate on high-energy states and quietly
neglect the quiescent ones, which are exactly the states where a rollout tends
to drift.

A deliberate non-goal
---------------------
We are not trying to maximise accuracy. The benchmark needs a surrogate that
fails *realistically* -- accurate enough that its one-step error is small and
its rollout is initially plausible, inaccurate enough that the rollout
eventually diverges within the evaluation horizon. A surrogate trained to the
point where it never fails would leave the detectors with nothing to detect.
Training therefore stops at a target one-step accuracy rather than running to
convergence.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .architectures import build_model
from .datagen import load_split
from .fno import Normalizer, count_parameters

__all__ = ["relative_l2", "make_pairs", "train_model", "load_model"]


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean per-sample relative L2 error."""
    batch = pred.shape[0]
    num = torch.linalg.norm(pred.reshape(batch, -1) - target.reshape(batch, -1), dim=1)
    den = torch.linalg.norm(target.reshape(batch, -1), dim=1).clamp_min(1e-12)
    return (num / den).mean()


def make_pairs(trajectories: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten trajectories into ``(input, target)`` consecutive-frame pairs.

    ``trajectories`` has shape ``(n_traj, n_frames, n, n)``; the result is
    ``(n_traj * (n_frames - 1), n, n)`` for each of inputs and targets.
    """
    inputs = trajectories[:, :-1]
    targets = trajectories[:, 1:]
    n_grid = trajectories.shape[-1]
    return (
        inputs.reshape(-1, n_grid, n_grid),
        targets.reshape(-1, n_grid, n_grid),
    )


def train_model(
    data_dir: Path,
    out_path: Path,
    arch: str = "fno",
    config: dict | None = None,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    target_val_error: float = 0.02,
    threads: int = 4,
    log_every: int = 1,
) -> dict:
    """Train one surrogate and save it to ``out_path``.

    Returns a history dict. Training stops early once validation relative L2
    falls below ``target_val_error`` (see module docstring for why).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)

    config = dict(config or {})
    data_dir = Path(data_dir)

    train_traj, _ = load_split("train", data_dir)
    val_traj, _ = load_split("val", data_dir)

    x_train, y_train = make_pairs(train_traj)
    x_val, y_val = make_pairs(val_traj)

    normalizer = Normalizer.fit(x_train)
    print(f"[train] {normalizer}")
    print(f"[train] train pairs {x_train.shape}, val pairs {x_val.shape}")

    x_train_t = torch.from_numpy(normalizer.encode(x_train)).float()
    y_train_t = torch.from_numpy(normalizer.encode(y_train)).float()
    x_val_t = torch.from_numpy(normalizer.encode(x_val)).float()
    y_val_t = torch.from_numpy(normalizer.encode(y_val)).float()

    model = build_model(arch, **config)
    n_params = count_parameters(model)
    resolved = dict(model.config.__dict__)
    print(f"[train] {arch} {resolved} -> {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_train = x_train_t.shape[0]
    history: dict = {
        "train_loss": [],
        "val_loss": [],
        "epoch_seconds": [],
        "arch": arch,
        "config": resolved,
        "seed": seed,
        "n_parameters": n_params,
        "normalizer": normalizer.state_dict(),
    }

    best_val = float("inf")
    best_state = None
    start = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train)
        running = 0.0
        n_batches = 0

        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_train_t[idx], y_train_t[idx]

            optimizer.zero_grad(set_to_none=True)
            loss = relative_l2(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += loss.item()
            n_batches += 1

        scheduler.step()
        train_loss = running / max(1, n_batches)

        # --- validation ---
        model.eval()
        val_running = 0.0
        val_batches = 0
        with torch.no_grad():
            for i in range(0, x_val_t.shape[0], batch_size):
                xb = x_val_t[i : i + batch_size]
                yb = y_val_t[i : i + batch_size]
                val_running += relative_l2(model(xb), yb).item()
                val_batches += 1
        val_loss = val_running / max(1, val_batches)

        epoch_time = time.perf_counter() - epoch_start
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_seconds"].append(epoch_time)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch % log_every == 0 or epoch == epochs - 1:
            print(
                f"[train] epoch {epoch + 1:3d}/{epochs}  "
                f"train {train_loss:.5f}  val {val_loss:.5f}  "
                f"({epoch_time:.1f}s)"
            )

        if val_loss < target_val_error:
            print(
                f"[train] reached target one-step error "
                f"{target_val_error:.3f}; stopping early at epoch {epoch + 1}"
            )
            break

    history["total_seconds"] = time.perf_counter() - start
    history["best_val_loss"] = best_val

    if best_state is not None:
        model.load_state_dict(best_state)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "arch": arch,
            "config": resolved,
            "normalizer": normalizer.state_dict(),
            "history": history,
        },
        out_path,
    )
    print(
        f"[train] saved {out_path} | best val relative L2 {best_val:.5f} | "
        f"{history['total_seconds']:.1f}s total"
    )
    return history


def load_model(path: Path) -> tuple[torch.nn.Module, Normalizer, dict]:
    """Load a trained surrogate, its normaliser and its training history.

    The architecture is read from the checkpoint, so nothing downstream has to
    know which one it is getting. Checkpoints written before architectures
    were introduced carry no ``arch`` key and are FNO by definition.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt.get("arch", "fno"), **ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    normalizer = Normalizer.from_state_dict(ckpt["normalizer"])
    return model, normalizer, ckpt.get("history", {})


if __name__ == "__main__":
    import argparse

    from .architectures import ARCHITECTURES

    parser = argparse.ArgumentParser(description="Train TRIPWIRE surrogate(s)")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=None,
                        help="Checkpoint directory. Defaults to "
                             "checkpoints/<arch>/ so architectures never "
                             "overwrite one another.")
    parser.add_argument("--arch", default="fno", choices=list(ARCHITECTURES))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--target-val-error", type=float, default=0.0006)
    parser.add_argument(
        "--ensemble", type=int, default=1,
        help="Number of models to train with different seeds "
             "(ensemble_spread needs more than one).",
    )
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="Architecture config overrides, e.g. --set width=24 modes=8",
    )
    args = parser.parse_args()

    overrides: dict = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            overrides[key] = int(value)
        except ValueError:
            try:
                overrides[key] = float(value)
            except ValueError:
                overrides[key] = value.lower() not in ("false", "0", "no")

    out_dir = args.out or Path("checkpoints") / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for member in range(args.ensemble):
        name = "surrogate.pt" if member == 0 else f"ensemble_{member}.pt"
        print(f"\n{'=' * 70}")
        print(f"[train] {args.arch}  model {member + 1}/{args.ensemble}: {name}")
        print(f"{'=' * 70}")
        hist = train_model(
            data_dir=args.data,
            out_path=out_dir / name,
            arch=args.arch,
            config=overrides,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=member,
            threads=args.threads,
            target_val_error=args.target_val_error,
        )
        summary[name] = {
            "arch": args.arch,
            "best_val_loss": hist["best_val_loss"],
            "epochs_run": len(hist["train_loss"]),
            "seconds": hist["total_seconds"],
            "n_parameters": hist["n_parameters"],
        }

    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[train] summary written to {out_dir / 'training_summary.json'}")
