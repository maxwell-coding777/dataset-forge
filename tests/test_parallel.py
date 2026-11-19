import json

from dataset_forge.parallel import main, shard_plan


def test_shard_plan_covers_all_images():
    assert shard_plan(40, 15) == [14, 13, 13]
    assert sum(shard_plan(10001, 250)) == 10001


def test_parallel_render_resume_and_merge(tmp_path):
    out = tmp_path / "ds"
    args = ["-c", "configs/default.yaml", "-n", "12", "-j", "2", "--shard-size", "5", "-o", str(out)]
    main(args)
    n_img = sum(1 for _ in (out / "images").rglob("*.png"))
    assert n_img == 12
    coco = json.loads((out / "annotations_train.json").read_text())
    ids = {i["id"] for i in coco["images"]}
    assert all(a["image_id"] in ids for a in coco["annotations"])
    assert len({a["id"] for a in coco["annotations"]}) == len(coco["annotations"])
    # Reprise : un lot sans report.json est refait, les autres sont conservés, la fusion est identique
    (out / "shards" / "shard_0001" / "report.json").unlink()
    before = (out / "manifest.jsonl").read_text()
    main(args)
    assert (out / "manifest.jsonl").read_text() == before
