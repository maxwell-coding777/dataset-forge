"""Téléchargement d'assets libres (CC0) depuis Poly Haven : HDRI urbains/extérieurs.

    uv run python -m dataset_forge.fetch --hdri 20 --res 1k

Les HDRI apportent l'éclairage et les reflets d'environnements photographiés :
c'est le levier de réalisme le plus efficace après les modèles 3D.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

API = "https://api.polyhaven.com"
UA = {"User-Agent": "dataset-forge/0.3"}


def _get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def fetch_hdris(out: Path, n: int, res: str = "1k", categories=("urban", "outdoor")):
    out.mkdir(parents=True, exist_ok=True)
    assets = json.loads(_get(f"{API}/assets?t=hdris&c={categories[0]}"))
    if len(categories) > 1:
        other = json.loads(_get(f"{API}/assets?t=hdris&c={categories[1]}"))
        assets.update({k: v for k, v in other.items() if k not in assets})
    # Les plus téléchargés d'abord (souvent les mieux exposés)
    ids = sorted(assets, key=lambda k: -assets[k].get("download_count", 0))[:n]
    for i, aid in enumerate(ids, 1):
        dest = out / f"{aid}_{res}.hdr"
        if dest.exists():
            continue
        files = json.loads(_get(f"{API}/files/{aid}"))
        url = files["hdri"][res]["hdr"]["url"]
        dest.write_bytes(_get(url))
        print(f"[{i}/{len(ids)}] {dest.name}")
    (out / "LICENSE.txt").write_text("HDRI : Poly Haven (https://polyhaven.com), licence CC0.\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="Télécharge des assets CC0 pour dataset-forge")
    p.add_argument("--hdri", type=int, default=20, help="Nombre de HDRI")
    p.add_argument("--res", default="1k", choices=["1k", "2k", "4k"])
    p.add_argument("--out", default="assets")
    a = p.parse_args(argv)
    fetch_hdris(Path(a.out) / "hdri", a.hdri, a.res)


if __name__ == "__main__":
    main()
