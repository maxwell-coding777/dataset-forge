import numpy as np
from PIL import Image

from dataset_forge.audit import audit
from dataset_forge.config import ForgeConfig


def test_audit_flags_overlap_flat_image_and_small_box(tmp_path):
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    rng = np.random.default_rng(0)
    textured = (rng.random((120, 160)) * 255).astype(np.uint8)
    cases = {
        "ok": (textured, "0 0.5 0.5 0.4 0.3"),
        "overlap": (textured, "0 0.5 0.5 0.4 0.3\n0 0.52 0.5 0.4 0.3"),
        "flat": (np.full((120, 160), 128, np.uint8), "0 0.5 0.5 0.4 0.3"),
        "small": (textured, "0 0.5 0.5 0.1 0.08"),
    }
    for name, (img, lab) in cases.items():
        Image.fromarray(img, "L").save(tmp_path / "images" / "train" / f"{name}.png")
        (tmp_path / "labels" / "train" / f"{name}.txt").write_text(lab)
    rep = audit(tmp_path, ForgeConfig.from_yaml("configs/bike3d.yaml"), sample=4)
    flagged = {f["file"].split("/")[-1]: " ".join(f["why"]) for f in rep["flagged"]}
    assert "ok.png" not in flagged
    assert "chevauchement" in flagged["overlap.png"]
    assert "contraste" in flagged["flat.png"]
    assert "surface" in flagged["small.png"] or "taille" in flagged["small.png"]
    assert (tmp_path / "audit_random.png").exists() and (tmp_path / "audit.md").exists()
