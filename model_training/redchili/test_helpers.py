"""Shared helpers for Red Chili test suites (strictly test-split, app-parity gates)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from data_prep_redchili import build_file_lists

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70
RED_RATIO_MIN = 0.12
TEXTURE_VARIANCE_MIN = 150.0
SHARPNESS_MIN = 2.4


class TFLiteClassifier:
    """Thin TFLite wrapper matching app/src/ml/inference.ts IO contract."""

    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise SystemExit(f"[!] TFLite model not found at {model_path}")
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, img_array: np.ndarray) -> np.ndarray:
        if img_array.ndim == 3:
            img_array = np.expand_dims(img_array, 0)
        img_array = img_array.astype(np.float32)
        self.interpreter.set_tensor(self.input_details[0]["index"], img_array)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output_details[0]["index"])
        return out[0]


def compute_app_gates(img_array: np.ndarray) -> tuple[float, float, float, bool]:
    """Compute redRatio, textureVariance, and sharpnessScore matching app/src/ml/preprocess.ts."""
    r = img_array[:, :, 0]
    g = img_array[:, :, 1]
    b = img_array[:, :, 2]
    total_px = IMG_SIZE * IMG_SIZE

    red_mask = (r > 90) & (r > g * 1.35) & (r > b * 1.1)
    red_ratio = float(np.sum(red_mask) / total_px)

    texture_var = float((np.var(r) + np.var(g) + np.var(b)) / 3.0)

    r_sub = r[:-1:2, :-1:2]
    r_right = r[:-1:2, 1::2]
    r_down = r[1::2, :-1:2]
    sharpness = float(0.5 * np.mean(np.abs(r_sub - r_right) + np.abs(r_sub - r_down)))

    passed = (
        (red_ratio >= RED_RATIO_MIN)
        and (texture_var >= TEXTURE_VARIANCE_MIN)
        and (sharpness >= SHARPNESS_MIN)
    )
    return red_ratio, texture_var, sharpness, passed


def load_and_center_crop(path: Path) -> Image.Image:
    """Resize shortest side to 224 (aspect-preserved) then center-crop to 224x224."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = IMG_SIZE / min(w, h)
        resized_w = max(IMG_SIZE, round(w * scale))
        resized_h = max(IMG_SIZE, round(h * scale))
        img = img.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
        left = (resized_w - IMG_SIZE) // 2
        top = (resized_h - IMG_SIZE) // 2
        return img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))


def get_heldout_test_by_folder(balance_1to1: bool = False) -> dict[str, tuple[list[Path], int]]:
    """Return {folder_name: ([test_paths...], label)} strictly from splits['test']."""
    splits, _ = build_file_lists(balance_1to1=balance_1to1)
    test_paths, test_labels = splits["test"]
    grouped: dict[str, list[Path]] = defaultdict(list)
    label_map: dict[str, int] = {}
    for p_str, lbl in zip(test_paths, test_labels):
        p = Path(p_str)
        folder = p.parent.name
        grouped[folder].append(p)
        label_map[folder] = int(lbl)
    return {folder: (paths, label_map[folder]) for folder, paths in sorted(grouped.items())}
