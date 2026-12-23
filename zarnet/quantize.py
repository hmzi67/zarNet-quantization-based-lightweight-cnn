"""ONNX export and static post-training INT8 quantization with ONNX Runtime.

Static, QDQ format, signed INT8 for weights and activations, symmetric (zero-point 0) for both,
min-max calibration on up to `per_class` training images per class (fixed seed).
per_channel=False quantizes each weight tensor with one scale; per_channel=True uses one scale per
output channel.
"""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from pathlib import Path

from .data import ImageItems


def export_onnx(model, path: Path, size: int = 224) -> Path:
    import torch

    m = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(
        m,
        torch.randn(1, 3, size, size),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "b"}, "logits": {0: "b"}},
        opset_version=13,
        dynamo=False,
    )
    return path


def calibration_items(train_items: list[dict], per_class: int = 60, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_cls = defaultdict(list)
    for it in train_items:
        by_cls[it["y"]].append(it)
    return [
        it for c in sorted(by_cls) for it in rng.sample(by_cls[c], min(per_class, len(by_cls[c])))
    ]


def build_int8(model, train_items, tf, size, work: Path, per_channel=False, per_class=60, seed=0):
    """Returns (ONNX Runtime session, number of calibration images, INT8 file size in MB)."""
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    work.mkdir(parents=True, exist_ok=True)
    fp32, pre = work / "fp32.onnx", work / "fp32_pre.onnx"
    int8 = work / f"int8_static_{'pc' if per_channel else 'pt'}.onnx"
    export_onnx(model, fp32, size)
    quant_pre_process(str(fp32), str(pre))
    calib = calibration_items(train_items, per_class, seed)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(ImageItems(calib, tf))

        def get_next(self):
            nxt = next(self.it, None)
            return None if nxt is None else {"input": nxt[0].unsqueeze(0).numpy()}

    quantize_static(
        str(pre),
        str(int8),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    sess = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    return sess, len(calib), int8.stat().st_size / 1e6
