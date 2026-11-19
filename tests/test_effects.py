import numpy as np

from dataset_forge.effects import apply_camera
from dataset_forge.sensor_stats import image_stats
from PIL import Image

CAM = {"vignette": 0.6, "blur_sigma": 0.8, "motion_px": 3.0, "motion_angle": 0.0, "ae_target": 0.4,
       "noise": 0.01, "read_noise": 0.004, "row_noise": 0.002, "gamma": 1.3, "contrast": 1.2,
       "black_level": 0.08, "sharpen": 0.6, "jpeg_quality": 80}


def _scene(h=360, w=480):
    rng = np.random.default_rng(1)
    a = np.full((h, w, 3), 0.5, np.float32)
    a[h // 3: h // 2, w // 4: w // 2] = 0.95
    return np.clip(a + rng.normal(0, 0.02, a.shape), 0, 1).astype(np.float32)


def test_supersampled_chain_outputs_target_size_and_is_reproducible():
    a = apply_camera(_scene(), CAM, np.random.default_rng(0), mono=True, size=(160, 120))
    b = apply_camera(_scene(), CAM, np.random.default_rng(0), mono=True, size=(160, 120))
    assert a.shape == (120, 160, 3)
    assert np.array_equal(a, b)
    assert np.allclose(a[..., 0], a[..., 1], atol=1 / 255) and np.allclose(a[..., 1], a[..., 2], atol=1 / 255)


def test_vignetting_and_black_level_are_measurable():
    a = apply_camera(_scene(), CAM, np.random.default_rng(0), mono=True, size=(160, 120))
    st = image_stats(Image.fromarray((a * 255).astype(np.uint8)))
    assert st["vignetting"] < 0.8          # coins nettement plus sombres que le centre
    assert st["black_p1"] >= 0.05 * 255    # noir relevé par le piédestal


def test_neutral_camera_is_identity():
    a = _scene(120, 160)
    out = apply_camera(a, {}, np.random.default_rng(0))
    assert np.allclose(out, a, atol=1e-6)
