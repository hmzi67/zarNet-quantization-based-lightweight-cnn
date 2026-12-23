"""Evaluate a trained ZarNet checkpoint in FP32 and, with --int8, after static INT8 quantization.

Sets scored (fixed class order, so a set that lacks a class is still labelled correctly):
    main split:  valid, test
    LOSO fold:   valid (training sources), heldout (the held-out source), nwrd (NWRD tiles, never trained on)

Per set: accuracy, macro-F1 over the classes present, per-class recall, ECE (15 bins) before and after
temperature scaling (temperature fitted on valid), and selective prediction at --tau.
--int8 adds two ONNX Runtime variants scored on CPU: int8_pertensor and int8_perchannel (see
zarnet/quantize.py).

Writes next to the checkpoint: shift_eval.json, int8_static/*.onnx and reports/ (per-image predictions,
confusion matrices, classification reports).

    python scripts/evaluate.py --ckpt data/experiments/main/runs/zarnet/zarnet_seed42/best_model.pth \
        --exp_dir data/experiments/main --int8
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from zarnet.data import CLASSES, ImageItems, folder_items, get_transforms
from zarnet.metrics import fit_temperature, score, softmax
from zarnet.model import build_model
from zarnet.quantize import build_int8


def load_model(ckpt_path: Path):
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if list(ck.get("class_names", CLASSES)) != CLASSES:
        raise SystemExit(f"checkpoint classes {ck.get('class_names')} != {CLASSES}")
    model = build_model(len(CLASSES))
    model.load_state_dict(ck["model_state_dict"])
    return model.eval(), ck.get("seed"), ck["config"]


def torch_logits(model, items, tf, device, bs=64):
    import torch
    from torch.utils.data import DataLoader

    out = []
    model = model.to(device)
    with torch.no_grad():
        for x, _ in DataLoader(ImageItems(items, tf), batch_size=bs, shuffle=False, num_workers=4):
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)


def onnx_logits(sess, items, tf, bs=32):
    from torch.utils.data import DataLoader

    name = sess.get_inputs()[0].name
    out = [
        sess.run(None, {name: x.numpy()})[0]
        for x, _ in DataLoader(ImageItems(items, tf), batch_size=bs, shuffle=False, num_workers=4)
    ]
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)


def write_reports(out_dir: Path, logits_by_variant: dict, data: dict) -> None:
    """Per variant and set: per-image predictions, confusion matrix and classification report."""
    from sklearn.metrics import classification_report, confusion_matrix

    out_dir.mkdir(parents=True, exist_ok=True)
    for v, by_set in logits_by_variant.items():
        for s, lg in by_set.items():
            items = data[s]
            if not items:
                continue
            y = np.array([it["y"] for it in items])
            prob = softmax(lg)
            pred = prob.argmax(1)
            present = sorted(set(y.tolist()))
            stem = f"{v}_{s}"
            with open(out_dir / f"{stem}_predictions.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "true", "pred", "confidence", *[f"p_{c}" for c in CLASSES]])
                for it, pr, pp in zip(items, pred, prob, strict=True):
                    w.writerow(
                        [it["path"].name, CLASSES[it["y"]], CLASSES[pr], f"{pp.max():.4f}", *[f"{x:.4f}" for x in pp]]
                    )
            cm = confusion_matrix(y, pred, labels=list(range(len(CLASSES))))
            with open(out_dir / f"{stem}_confusion_matrix.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["true \\ predicted", *CLASSES])
                for i, c in enumerate(CLASSES):
                    w.writerow([c, *cm[i].tolist()])
            rep = classification_report(
                y, pred, labels=present, target_names=[CLASSES[i] for i in present], digits=4, zero_division=0
            )
            (out_dir / f"{stem}_classification_report.txt").write_text(
                f"{v} on {s}: n={len(y)}, accuracy={(pred == y).mean():.4f}\n\n{rep}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--tau", type=float, default=0.9, help="confidence threshold for selective prediction")
    ap.add_argument("--int8", action="store_true", help="also build and score static INT8 models (CPU)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    import torch

    exp, ckpt = Path(args.exp_dir), Path(args.ckpt)
    fold = json.loads((exp / "fold.json").read_text()) if (exp / "fold.json").exists() else {}
    sets = ["valid", "heldout", "nwrd"] if fold.get("protocol") == "loso" else ["valid", "test"]
    data = {s: folder_items(exp / s) for s in sets if (exp / s).is_dir()}
    model, seed, cfg = load_model(ckpt)
    tf = get_transforms(cfg, "test")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    variants = {"fp32": {s: torch_logits(model, it, tf, device) for s, it in data.items()}}
    info = {}
    if args.int8:
        qcfg = cfg.get("quantization", {})
        train_items = folder_items(exp / "train")
        for pc, v in ((False, "int8_pertensor"), (True, "int8_perchannel")):
            sess, ncal, mb = build_int8(
                model,
                train_items,
                tf,
                cfg["model"]["input_size"],
                ckpt.parent / "int8_static",
                per_channel=pc,
                per_class=qcfg.get("calibration_per_class", 60),
                seed=qcfg.get("calibration_seed", 0),
            )
            variants[v] = {s: onnx_logits(sess, it, tf) for s, it in data.items()}
            info[v] = {"calibration_images": ncal, "file_mb": mb}

    result = {"seed": seed, "fold": fold.get("fold", fold.get("protocol", exp.name)), "ckpt": str(ckpt),
              "tau": args.tau, "variants": {}}
    for v, logits in variants.items():
        temp = fit_temperature(logits["valid"], np.array([it["y"] for it in data["valid"]]))
        result["variants"][v] = {
            "info": info.get(v, {}),
            "sets": {s: score(lg, [it["y"] for it in data[s]], temp, args.tau) for s, lg in logits.items()},
        }
    out = ckpt.parent / "shift_eval.json"
    out.write_text(json.dumps(result, indent=2))
    write_reports(ckpt.parent / "reports", variants, data)
    for v, r in result["variants"].items():
        for s, m in r["sets"].items():
            if m:
                print(
                    f"{v:16s} {s:8s} n={m['n']:4d} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
                    f"ECE={m['ece_raw']:.3f} confWrong={m['confidently_wrong']:.3f}"
                )
    print("wrote", out)


if __name__ == "__main__":
    main()
