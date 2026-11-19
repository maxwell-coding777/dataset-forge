import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from dataset_forge import DatasetEngine, ForgeConfig, export_dataset
from dataset_forge.sampling import inverse_cdf, latin_hypercube


def test_sizes_and_boxes():
    for res, size in (("QQVGA", (160, 120)), ("QVGA", (320, 240))):
        for s in DatasetEngine(ForgeConfig(resolution=res, num_images=5, seed=1)).generate():
            assert s.image.size == size
            for b in s.boxes:
                assert 0 <= b.x and 0 <= b.y and b.x + b.w <= size[0] and b.y + b.h <= size[1]


def test_grayscale():
    s = next(DatasetEngine(ForgeConfig(num_images=1, color_mode="grayscale")).generate())
    assert s.image.mode == "L"
    with pytest.raises(ValueError):
        ForgeConfig(color_mode="sepia").validate()


def test_reproducible():
    a = next(DatasetEngine(ForgeConfig(num_images=1, seed=7)).generate())
    b = next(DatasetEngine(ForgeConfig(num_images=1, seed=7)).generate())
    assert a.image.tobytes() == b.image.tobytes()


def test_latin_hypercube_stratification():
    u = latin_hypercube(50, 3, np.random.default_rng(0))
    for j in range(3):
        assert sorted(np.floor(u[:, j] * 50).astype(int)) == list(range(50))


def test_categorical_exact_proportions():
    spec = {"type": "categorical", "values": {"a": 1, "b": 1, "c": 2}}
    u = (np.arange(400) + 0.5) / 400
    c = Counter(inverse_cdf(spec, x) for x in u)
    assert c == {"a": 100, "b": 100, "c": 200}


def test_class_balance():
    cfg = ForgeConfig(num_images=120, seed=3, resolution="QQVGA")
    counts = Counter(b.class_id for s in DatasetEngine(cfg).generate() for b in s.boxes)
    assert max(counts.values()) - min(counts.values()) <= max(3, 0.05 * sum(counts.values()))


def test_export_and_report(tmp_path: Path):
    cfg = ForgeConfig(resolution="QQVGA", num_images=30, seed=3, output_dir=str(tmp_path))
    export_dataset(cfg)
    assert len(list(tmp_path.glob("images/*/*.png"))) == 30
    for f in ("data.yaml", "annotations_train.json", "manifest.jsonl", "report.md"):
        assert (tmp_path / f).exists()
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["classes_balance"] > 0.95
    assert rep["splits"]["val"] == 6


def test_3d_smoke(tmp_path: Path):
    pytest.importorskip("bpy")
    cfg = ForgeConfig.from_yaml("configs/street3d.yaml")
    cfg.num_images, cfg.output_dir, cfg.resolution = 2, str(tmp_path), "QQVGA"
    cfg.render3d["samples"] = 4
    export_dataset(cfg)
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["images"] == 2 and rep["resolution"] == "160x120"
    coco = json.loads((tmp_path / "annotations_train.json").read_text())
    assert all("visibility" in a for a in coco["annotations"])


def test_catalog_and_attribution(tmp_path: Path):
    from dataset_forge.assets.catalog import AssetEntry, Catalog, write_attribution
    c = Catalog(tmp_path)
    c.add(AssetEntry("a", "model", "models/car/a.glb", "CC-BY-4.0", "url", cls="car", status="ok", author="X"))
    c.add(AssetEntry("b", "hdri", "hdri/b.hdr", "CC0-1.0", "url", status="ok", tags=["night"]))
    c.save()
    c2 = Catalog(tmp_path)
    assert [e.id for e in c2.query("model", cls="car")] == ["a"]
    assert c2.query("hdri", exclude_tags=("night",)) == []
    write_attribution(c2, {"a", "b"}, tmp_path)
    assert "CC-BY-4.0" in (tmp_path / "ATTRIBUTION.md").read_text()
