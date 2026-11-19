from pathlib import Path

from dataset_forge import DatasetEngine, ForgeConfig, export_dataset


def test_sizes_and_boxes():
    for res, size in (("QQVGA", (160, 120)), ("QVGA", (320, 240))):
        cfg = ForgeConfig(resolution=res, num_images=5, seed=1)
        for s in DatasetEngine(cfg).generate():
            assert s.image.size == size
            for b in s.boxes:
                assert 0 <= b.x and 0 <= b.y
                assert b.x + b.w <= size[0] and b.y + b.h <= size[1]


def test_export(tmp_path: Path):
    cfg = ForgeConfig(resolution="QQVGA", num_images=10, seed=3, output_dir=str(tmp_path))
    export_dataset(cfg)
    assert len(list(tmp_path.glob("images/*/*.png"))) == 10
    assert (tmp_path / "data.yaml").exists()
    assert (tmp_path / "annotations_train.json").exists()


def test_reproducible():
    a = DatasetEngine(ForgeConfig(num_images=1, seed=7)).generate_one()
    b = DatasetEngine(ForgeConfig(num_images=1, seed=7)).generate_one()
    assert a.image.tobytes() == b.image.tobytes()
