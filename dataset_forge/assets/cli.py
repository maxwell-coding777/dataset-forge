"""dataset-forge-assets : récupérer, valider, inspecter les assets.

    uv run dataset-forge-assets fetch -c configs/assets.yaml       # télécharge selon la config
    uv run dataset-forge-assets fetch -c configs/assets.yaml --only url
    uv run dataset-forge-assets validate                            # contrôle qualité + vignettes
    uv run dataset-forge-assets list                                # état du catalogue
    uv run dataset-forge-assets review                              # planche des vignettes
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .catalog import Catalog
from .providers import PROVIDERS


def cmd_fetch(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cat = Catalog(args.root or cfg.get("root", "assets"))
    for i, src in enumerate(cfg.get("sources", [])):
        prov = src["provider"]
        if args.only and prov not in args.only:
            continue
        print(f"[{i + 1}] {prov} — {src.get('kind')} {src.get('class') or src.get('id') or ''}")
        try:
            PROVIDERS[prov](cat, src)
        except Exception as e:  # une source en panne ne bloque pas les autres
            print(f"  ! échec : {type(e).__name__}: {e}"[:300])
        cat.save()
    print(cat.summary())


def cmd_validate(args):
    from .validate import validate_all
    cat = Catalog(args.root)
    validate_all(cat, thumbs=not args.no_thumbs, revalidate=args.all)
    print(cat.summary())


def cmd_list(args):
    cat = Catalog(args.root)
    for e in sorted(cat.entries.values(), key=lambda e: (e.kind, e.cls or e.role or "", e.id)):
        extra = f" {e.stats.get('dims_raw', '')} {e.stats.get('tris', '')}" if e.kind == "model" else ""
        print(f"{e.status:8} {e.kind:7} {(e.cls or e.role or '-'):10} {e.id:40} {e.license:12}{extra} {e.reason}")
    print(cat.summary())


def cmd_review(args):
    from PIL import Image, ImageDraw
    cat = Catalog(args.root)
    thumbs = sorted((cat.root / "thumbs").glob("*.png"))
    if not thumbs:
        print("Aucune vignette : lancer d'abord `validate`.")
        return
    cols = 4
    w, h = 320, 240
    sheet = Image.new("RGB", (cols * w, ((len(thumbs) + cols - 1) // cols) * h), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(thumbs):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(Image.open(t).convert("RGB").resize((w, h)), (x, y))
        e = cat.entries.get(t.stem)
        label = f"{t.stem} [{e.status}]" if e else t.stem
        d.rectangle([x, y, x + w, y + 14], fill=(0, 0, 0))
        d.text((x + 3, y + 1), label[:52], fill=(255, 255, 0) if e and e.status == "ok" else (255, 80, 80))
    out = cat.root / "review.png"
    sheet.save(out)
    print(f"Planche : {out}")


def cmd_lod(args):
    from .lod import build_all
    cat = Catalog(args.root)
    print(f"{build_all(cat, force=args.force)} version(s) allégée(s) créée(s)")


def cmd_reject(args):
    cat = Catalog(args.root)
    for i in args.ids:
        if i in cat.entries:
            cat.entries[i].status, cat.entries[i].reason = "rejected", f"manuel : {args.reason}"
            print(f"  ✗ {i}")
    cat.save()


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge-assets")
    p.add_argument("--root", default="assets", help="Dossier des assets (catalog.json)")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("-c", "--config", default="configs/assets.yaml")
    f.add_argument("--only", nargs="*", help="Fournisseurs à exécuter (url, polyhaven, ambientcg, objaverse, sketchfab)")
    f.set_defaults(func=cmd_fetch)
    v = sub.add_parser("validate")
    v.add_argument("--no-thumbs", action="store_true")
    v.add_argument("--all", action="store_true", help="Revalider aussi les assets déjà validés")
    v.set_defaults(func=cmd_validate)
    sub.add_parser("list").set_defaults(func=cmd_list)
    sub.add_parser("review").set_defaults(func=cmd_review)
    lo = sub.add_parser("lod", help="Versions allégées des modèles (rendu basse résolution plus rapide)")
    lo.add_argument("--force", action="store_true")
    lo.set_defaults(func=cmd_lod)
    r = sub.add_parser("reject", help="Écarter des assets après revue visuelle")
    r.add_argument("ids", nargs="+")
    r.add_argument("--reason", default="revue visuelle")
    r.set_defaults(func=cmd_reject)
    args = p.parse_args(argv)
    if args.cmd == "fetch" and args.root == "assets":
        args.root = None
    args.func(args)


if __name__ == "__main__":
    main()
