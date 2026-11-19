"""dataset-forge-parallel : rendu en lots indépendants, en parallèle, puis fusion en un seul dataset.

    uv run dataset-forge-parallel -c configs/bike3d.yaml -n 10000 -j 4 -o output/bike_qqvga
    uv run dataset-forge-parallel -c configs/bike3d.yaml -n 10000 -j 4 -o output/bike_qqvga   # reprise

Inspiré du rendu distribué de Kubric : chaque lot est un dataset complet et reproductible
(sa graine, son plan stratifié, ses quotas). Un lot interrompu est simplement relancé ;
les lots terminés (report.json présent) sont gardés. La fusion renumérote les images,
regroupe YOLO, COCO et le manifeste, puis refait le rapport qualité et la mesure de
redondance sur l'ensemble (y compris entre lots).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import yaml
from PIL import Image

from .config import ForgeConfig
from .dedup import DuplicateFilter
from .report import ReportBuilder, write_report


def shard_plan(n: int, shard_size: int) -> list[int]:
    k = max(1, math.ceil(n / shard_size))
    base, extra = divmod(n, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def shard_seed(seed: int, k: int) -> int:
    return int(seed) * 1000 + 7919 * k + 1  # graines distinctes et reproductibles


def _run_shard(cfg_dict: dict, k: int, n: int, shard_dir: Path, threads: int, log) -> tuple[int, bool]:
    if (shard_dir / "report.json").exists() and (shard_dir / "records.jsonl").exists():
        log(f"  lot {k:04d} : déjà rendu, conservé")
        return k, True
    if shard_dir.exists():
        shutil.rmtree(shard_dir)  # lot interrompu : on le refait entièrement (reproductible)
    shard_dir.mkdir(parents=True)
    c = json.loads(json.dumps(cfg_dict))
    c.update(num_images=n, seed=shard_seed(cfg_dict.get("seed", 42), k), output_dir=str(shard_dir))
    if c.get("engine") == "3d":
        c.setdefault("render3d", {})["threads"] = threads
    cfg_file = shard_dir / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cmd = [sys.executable, "-m", "dataset_forge", "-c", str(cfg_file), "--no-preview"]
    with open(shard_dir / "render.log", "w", encoding="utf-8") as f:
        ok = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode == 0
    log(f"  lot {k:04d} : {'terminé' if ok else 'ÉCHEC (voir render.log)'} ({n} images)")
    return k, ok


def merge(cfg: ForgeConfig, shard_dirs: list[Path], out: Path, log=print) -> Path:
    """Fusionne des lots en un dataset unique (renumérotation, COCO, manifeste, rapport, redondance)."""
    w, h = cfg.size
    for s in ("train", "val"):
        for sub in ("images", "labels"):
            d = out / sub / s
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    cats = [{"id": i, "name": c} for i, c in enumerate(cfg.classes)]
    coco = {s: {"images": [], "annotations": [], "categories": cats} for s in ("train", "val")}
    report = ReportBuilder(cfg)
    dedup = DuplicateFilter(cfg.dedup.get("min_distance", 16))
    idx = ann_id = 0
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as manifest:
        for k, sd in enumerate(shard_dirs):
            recs = [json.loads(line) for line in (sd / "records.jsonl").open(encoding="utf-8")]
            shard_coco = {s: json.loads((sd / f"annotations_{s}.json").read_text(encoding="utf-8")) for s in ("train", "val")}
            anns = {s: {} for s in shard_coco}
            for s, data in shard_coco.items():
                for a in data["annotations"]:
                    anns[s].setdefault(a["image_id"], []).append(a)
            lines = [json.loads(line) for line in (sd / "manifest.jsonl").open(encoding="utf-8")]
            for local, (m, rec) in enumerate(zip(lines, recs)):
                split = m["split"]
                old = Path(m["file"]).stem
                name = f"{idx:06d}"
                src = sd / m["file"]
                shutil.copyfile(src, out / "images" / split / f"{name}.png")
                shutil.copyfile(sd / "labels" / split / f"{old}.txt", out / "labels" / split / f"{name}.txt")
                coco[split]["images"].append({"id": idx, "file_name": f"{name}.png", "width": w, "height": h})
                for a in anns[split].get(int(m["index"]), []):
                    coco[split]["annotations"].append({**a, "id": ann_id, "image_id": idx})
                    ann_id += 1
                manifest.write(json.dumps({**m, "file": f"images/{split}/{name}.png", "shard": k,
                                           "shard_file": m["file"]}) + "\n")
                report.records.append(rec)
                dedup.accept(Image.open(src))
                idx += 1
    for s, data in coco.items():
        (out / f"annotations_{s}.json").write_text(json.dumps(data), encoding="utf-8")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(cfg.classes))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8")
    rep = report.build(dedup)
    rep["shards"] = len(shard_dirs)
    write_report(rep, out)
    used = {a for r in report.records for a in r["params"].get("assets", [])}
    if used and cfg.assets_dir:
        from .assets.catalog import Catalog, write_attribution
        write_attribution(Catalog(cfg.assets_dir), used, out)
    log(f"Fusion : {idx} images, {ann_id} annotations dans {out}/ "
        f"({dedup.rejected} quasi-doublon(s) entre images, voir report.md)")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge-parallel", description=__doc__.split("\n")[0])
    p.add_argument("-c", "--config", required=True)
    p.add_argument("-n", "--num-images", type=int)
    p.add_argument("-o", "--output-dir")
    p.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 4),
                   help="Lots rendus en même temps (défaut : 1 par tranche de 4 cœurs)")
    p.add_argument("--shard-size", type=int, default=250, help="Images par lot (reprise au lot près)")
    p.add_argument("--seed", type=int)
    p.add_argument("--merge-only", action="store_true", help="Fusionner les lots déjà rendus, sans rendre")
    a = p.parse_args(argv)

    cfg = ForgeConfig.from_yaml(a.config)
    for key in ("num_images", "output_dir", "seed"):
        if getattr(a, key) is not None:
            setattr(cfg, key, getattr(a, key))
    out = Path(cfg.output_dir)
    shards_root = out / "shards"
    sizes = shard_plan(cfg.num_images, a.shard_size)
    dirs = [shards_root / f"shard_{k:04d}" for k in range(len(sizes))]
    if not a.merge_only:
        threads = max(1, (os.cpu_count() or 2) // a.jobs)
        cfg_dict = asdict(cfg)
        print(f"{cfg.num_images} images en {len(sizes)} lots, {a.jobs} en parallèle ({threads} cœurs chacun)")
        with ThreadPoolExecutor(a.jobs) as ex:
            res = list(ex.map(lambda k: _run_shard(cfg_dict, k, sizes[k], dirs[k], threads, print), range(len(sizes))))
        failed = [k for k, ok in res if not ok]
        if failed:
            raise SystemExit(f"{len(failed)} lot(s) en échec : {failed}. Relancer la même commande pour les refaire.")
    merge(cfg, dirs, out)


if __name__ == "__main__":
    main()
