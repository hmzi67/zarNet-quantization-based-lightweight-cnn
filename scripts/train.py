"""Train ZarNet from scratch on one prepared split (the main split or one leave-one-source-out fold).

Recipe (configs/zarnet.yaml): AdamW, linear warm-up then cosine decay, label smoothing, mixed precision on
CUDA, a sampler that balances classes and, within each class, sources. The checkpoint with the best
validation accuracy is kept; the test (or held-out source) set is scored each epoch for the training
curves only and is never used for selection.

Each run writes to <exp_dir>/runs/<tag>/zarnet_seed<seed>/:
  best_model.pth        weights of the best validation epoch, with the config and seed
  last.pth              full state after every epoch (resume after a crash by running the same command)
  history.csv / .json   per epoch: train, clean-train, validation and test loss and accuracy, learning rate
  curves.png / .pdf     accuracy and loss curves
  train_complete.json   written when training ends; train.log

    python scripts/train.py --exp_dir data/experiments/main --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from zarnet.data import CLASSES, ImageItems, class_source_weights, folder_items, get_transforms, load_sources
from zarnet.model import build_model

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_dir", required=True, help="a split folder written by scripts/prepare_data.py")
    ap.add_argument("--config", default=str(ROOT / "configs/zarnet.yaml"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="zarnet", help="run folder name under <exp_dir>/runs/")
    ap.add_argument("--epochs", type=int, help="override the config (smoke tests)")
    ap.add_argument("--splits_csv", type=Path, default=ROOT / "splits/wheat_v2.csv")
    ap.add_argument(
        "--no_test_curves",
        dest="test_curves",
        action="store_false",
        help="skip the per-epoch test-set curves (monitoring only; skipping changes the random stream, "
        "so runs are then not bit-identical to the paper's)",
    )
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import yaml
    from torch.utils.data import DataLoader, WeightedRandomSampler

    cfg = yaml.safe_load(open(a.config))
    tcfg = cfg["training"]
    epochs = a.epochs or tcfg["epochs"]
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp = Path(a.exp_dir)
    run = exp / "runs" / a.tag / f"zarnet_seed{a.seed}"
    best_path, last_path = run / "best_model.pth", run / "last.pth"
    if (run / "train_complete.json").is_file() and best_path.is_file():
        print(f"already trained: {run}", file=sys.stderr)
        print(best_path)
        return
    run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run / "train.log", mode="a")],
    )
    log = logging.getLogger("train")

    sources = load_sources(a.splits_csv)
    train_items = folder_items(exp / "train", sources)
    val_items = folder_items(exp / "valid", sources)
    test_dir = exp / "heldout" if (exp / "heldout").is_dir() else exp / "test"
    test_items = folder_items(test_dir, sources) if a.test_curves else []
    cell = Counter((CLASSES[it["y"]], it["source"]) for it in train_items)
    log.info(f"seed {a.seed} | {exp}")
    log.info(f"train {len(train_items)}, valid {len(val_items)}, {test_dir.name} {len(test_items)}")
    log.info("class x source cells: " + ", ".join(f"{c}/{s}={n}" for (c, s), n in sorted(cell.items())))

    bs, nw = tcfg["batch_size"], tcfg.get("num_workers", 4)
    eval_tf = get_transforms(cfg, "val")
    train_ds = ImageItems(train_items, get_transforms(cfg, "train"))
    # fixed training images scored with the evaluation transform each epoch ("clean" train curves)
    clean_items = random.Random(a.seed).sample(train_items, min(tcfg.get("clean_train_n", 1000), len(train_items)))
    clean_dl = DataLoader(
        ImageItems(clean_items, eval_tf),
        bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
        generator=torch.Generator().manual_seed(0),  # leaves the global random stream untouched
    )
    sampler_gen = None
    if tcfg.get("sampler", "class_source") == "class_source":
        sampler_gen = torch.Generator().manual_seed(a.seed)
        sampler = WeightedRandomSampler(
            class_source_weights(train_items, tcfg.get("min_cell", 30)),
            len(train_items),
            replacement=True,
            generator=sampler_gen,
        )
        train_dl = DataLoader(train_ds, bs, sampler=sampler, num_workers=nw, pin_memory=True, drop_last=True)
    else:
        train_dl = DataLoader(train_ds, bs, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)
    val_dl = DataLoader(ImageItems(val_items, eval_tf), bs, shuffle=False, num_workers=nw, pin_memory=True)
    test_dl = None
    if test_items:
        test_dl = DataLoader(ImageItems(test_items, eval_tf), bs, shuffle=False, num_workers=nw, pin_memory=True)

    model = build_model(cfg["model"]["num_classes"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["optimizer_params"]["weight_decay"]
    )
    warm = tcfg["scheduler_params"].get("warmup_epochs", 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / (epochs - warm))),
    )
    ce = nn.CrossEntropyLoss(label_smoothing=tcfg.get("label_smoothing", 0.0))
    use_amp = tcfg.get("mixed_precision", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    es_pat, es_delta = tcfg["early_stopping"]["patience"], tcfg["early_stopping"]["min_delta"]

    best_acc, best_loss, bad, start_ep = -1.0, float("inf"), 0, 0
    history = []
    if last_path.is_file():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        best_acc, best_loss, bad = ck["best_acc"], ck["best_loss"], ck["bad"]
        start_ep, history = ck["epoch"], ck["history"]
        restore_rng(ck["rng"], sampler_gen)
        log.info(f"resumed from {last_path} after epoch {start_ep} (best val acc {best_acc:.2f}%)")

    def evaluate_loader(dl):
        """(mean plain cross-entropy, accuracy %) on a loader."""
        model.eval()
        total, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                out = model(x)
                total += F.cross_entropy(out.float(), y, reduction="sum").item()
                correct += (out.argmax(1) == y).sum().item()
                n += len(y)
        return total / max(n, 1), 100 * correct / max(n, 1)

    stopped_early = False
    for ep in range(start_ep, epochs):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = ce(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item()
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)
        sched.step()

        cl, ca = evaluate_loader(clean_dl)
        vl, va = evaluate_loader(val_dl)
        te_l, te_a = evaluate_loader(test_dl) if test_dl is not None else (None, None)
        row = {
            "epoch": ep + 1,
            "lr": opt.param_groups[0]["lr"],
            "train_loss": tl / len(train_dl),  # augmented batches, train mode, with label smoothing
            "train_acc": 100 * tc / tn,
            "train_clean_loss": cl,  # fixed training images, evaluation transform, eval mode
            "train_clean_acc": ca,
            "val_loss": vl,
            "val_acc": va,
            "test_loss": te_l,
            "test_acc": te_a,
        }
        history.append(row)
        log.info(
            f"epoch {ep + 1}/{epochs} train loss {row['train_loss']:.4f} acc {row['train_acc']:.2f}% "
            f"clean {ca:.2f}% | val loss {vl:.4f} acc {va:.2f}%"
            + (f" | {test_dir.name} loss {te_l:.4f} acc {te_a:.2f}%" if te_l is not None else "")
        )
        if va > best_acc:
            best_acc = va
            atomic_save(
                {
                    "epoch": ep + 1,
                    "model_state_dict": model.state_dict(),
                    "val_acc": va,
                    "model_name": "zarnet",
                    "config": cfg,
                    "class_names": CLASSES,
                    "seed": a.seed,
                },
                best_path,
            )
            log.info(f"saved best (val acc {va:.2f}%)")
        if vl < best_loss - es_delta:
            best_loss, bad = vl, 0
        else:
            bad += 1
        atomic_save(
            {
                "epoch": ep + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_acc": best_acc,
                "best_loss": best_loss,
                "bad": bad,
                "history": history,
                "rng": capture_rng(sampler_gen),
                "seed": a.seed,
            },
            last_path,
        )
        write_history(run, history)
        if bad >= es_pat:
            log.info(f"early stopping at epoch {ep + 1}")
            stopped_early = True
            break

    write_history(run, history)
    plot_curves(run, history, f"ZarNet | {exp.name} | seed {a.seed}", test_dir.name)
    (run / "history.json").write_text(json.dumps({"best_val_acc": best_acc, "history": history}, indent=2))
    best_ep = max(history, key=lambda r: r["val_acc"])["epoch"] if history else None
    (run / "train_complete.json").write_text(
        json.dumps(
            {
                "epochs_run": len(history),
                "best_epoch": best_ep,
                "best_val_acc": best_acc,
                "stopped_early": stopped_early,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )
    log.info(f"training complete: best epoch {best_ep}, val acc {best_acc:.2f}%")
    print(best_path)


def atomic_save(obj, path: Path) -> None:
    """Save to a temporary file, then rename, so a crash never leaves a half-written checkpoint."""
    import torch

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def capture_rng(sampler_gen=None) -> dict:
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "sampler": sampler_gen.get_state() if sampler_gen is not None else None,
    }


def restore_rng(state: dict, sampler_gen=None) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if sampler_gen is not None and state.get("sampler") is not None:
        sampler_gen.set_state(state["sampler"].cpu())


def write_history(run: Path, history: list[dict]) -> None:
    if not history:
        return
    with open(run / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)


def plot_curves(run: Path, history: list[dict], title: str, test_name: str) -> None:
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in history]
    best = max(history, key=lambda r: r["val_acc"])["epoch"]
    has_test = history[0]["test_acc"] is not None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, ylabel in ((axes[0], "acc", "accuracy (%)"), (axes[1], "loss", "cross-entropy loss")):
        ax.plot(ep, [r[f"train_clean_{key}"] for r in history], label="train", color="#1f6fd1")
        ax.plot(ep, [r[f"val_{key}"] for r in history], label="validation", color="#2a9d4b")
        if has_test:
            ax.plot(ep, [r[f"test_{key}"] for r in history], label=test_name, color="#d9822b")
        ax.axvline(best, color="#888888", ls="--", lw=0.8)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title} (dashed line: selected epoch {best})", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(run / f"curves.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
