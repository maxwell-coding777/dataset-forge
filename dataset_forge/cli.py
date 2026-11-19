"""Interface en ligne de commande : python -m dataset_forge ..."""
from __future__ import annotations

import argparse

from .config import RESOLUTIONS, ForgeConfig
from .exporters import export_dataset


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge", description="Génère un dataset d'images pour la détection.")
    p.add_argument("-c", "--config", help="Fichier YAML de configuration")
    p.add_argument("-n", "--num-images", type=int)
    p.add_argument("-r", "--resolution", choices=list(RESOLUTIONS))
    p.add_argument("-o", "--output-dir")
    p.add_argument("--seed", type=int)
    p.add_argument("-m", "--color-mode", choices=["rgb", "grayscale"], help="Images couleur ou niveaux de gris")
    p.add_argument("--assets-dir", help="Dossier de découpes PNG : <dossier>/<classe>/*.png")
    p.add_argument("--no-preview", action="store_true", help="Ne pas générer les aperçus annotés")
    args = p.parse_args(argv)

    cfg = ForgeConfig.from_yaml(args.config) if args.config else ForgeConfig()
    for key in ("num_images", "resolution", "output_dir", "seed", "assets_dir", "color_mode"):
        val = getattr(args, key)
        if val is not None:
            setattr(cfg, key, val)

    out = export_dataset(cfg, preview=not args.no_preview)
    w, h = cfg.size
    print(f"{cfg.num_images} images {w}x{h} ({cfg.color_mode}) générées dans {out}/")
    print(f"Rapport qualité : {out}/report.md")


if __name__ == "__main__":
    main()
