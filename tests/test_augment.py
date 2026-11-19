import numpy as np
import pytest

A = pytest.importorskip("albumentations")

from dataset_forge.augment import sensor_augmentations  # noqa: E402


def test_augment_keeps_valid_yolo_boxes_and_grayscale():
    aug = sensor_augmentations("configs/bike3d.yaml", strength=1.0, p=1.0)
    rng = np.random.default_rng(0)
    img = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    for _ in range(20):
        out = aug(image=img, bboxes=[[0.5, 0.5, 0.4, 0.3]], class_labels=[0])
        assert out["image"].shape == (120, 160, 3)
        assert np.array_equal(out["image"][..., 0], out["image"][..., 1])  # N&B conservé
        for x, y, w, h in out["bboxes"]:
            assert 0 <= x - w / 2 + 1e-6 and x + w / 2 <= 1 + 1e-6
            assert w * h * 160 * 120 >= 0.06 * 160 * 120 - 1  # surface minimale du preset respectée
