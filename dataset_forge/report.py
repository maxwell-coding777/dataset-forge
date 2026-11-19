"""Rapport de qualité du dataset : distributions, équilibre, diversité, redondance."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dedup import HASH_BITS, hamming


def balance(counts: list[float]) -> float:
    """Entropie normalisée : 1.0 = parfaitement équilibré, 0 = une seule catégorie."""
    c = np.asarray(counts, float)
    if c.sum() == 0 or len(c) < 2:
        return 1.0
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(c)))


def uniformity(values, low, high, bins: int = 10) -> float:
    """Équilibre de l'histogramme d'un paramètre continu sur son intervalle."""
    hist, _ = np.histogram(values, bins=bins, range=(low, high))
    return balance(hist.tolist())


class ReportBuilder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.records: list[dict] = []

    def add(self, sample, split: str):
        w, h = self.cfg.size
        self.records.append({
            "split": split, "scene": sample.plan.scene, "camera": sample.plan.camera,
            "params": sample.plan.params,
            "boxes": [(b.class_id, b.x, b.y, b.w, b.h) for b in sample.boxes if not b.ignore],
            "ignored": sum(b.ignore for b in sample.boxes),
            "visibility": [b.visibility for b in sample.boxes if not b.ignore and b.visibility is not None],
            "size_bins": [o.size_bin for o in sample.rendered],
            "cells": [o.cell[1] * self.cfg.position_grid[0] + o.cell[0] for o in sample.rendered],
        })

    def build(self, dedup=None) -> dict:
        cfg, (w, h) = self.cfg, self.cfg.size
        recs = self.records
        boxes = [b for r in recs for b in r["boxes"]]
        class_counts = Counter(b[0] for b in boxes)
        size_counts = Counter(s for r in recs for s in r["size_bins"])
        cell_counts = Counter(c for r in recs for c in r["cells"])
        n_bins = len(cfg.size_bins) - 1
        gx, gy = cfg.position_grid

        rep = {
            "images": len(recs),
            "splits": dict(Counter(r["split"] for r in recs)),
            "objects": len(boxes),
            "empty_images": sum(1 for r in recs if not r["boxes"]),
            "ignored_objects": sum(r["ignored"] for r in recs),
            "visibility": _stats([v for r in recs for v in r["visibility"]]),
            "color_mode": cfg.color_mode,
            "resolution": f"{w}x{h}",
            "classes": {cfg.classes[i]: class_counts.get(i, 0) for i in range(len(cfg.classes))},
            "classes_balance": balance([class_counts.get(i, 0) for i in range(len(cfg.classes))]),
            "size_bins": {f"{cfg.size_bins[i]:.2f}-{cfg.size_bins[i+1]:.2f}": size_counts.get(i, 0)
                          for i in range(n_bins)},
            "size_balance": balance([size_counts.get(i, 0) for i in range(n_bins)]),
            "position_grid": [[cell_counts.get(y * gx + x, 0) for x in range(gx)] for y in range(gy)],
            "position_balance": balance([cell_counts.get(i, 0) for i in range(gx * gy)]),
            "objects_per_image": dict(sorted(Counter(len(r["boxes"]) for r in recs).items())),
            "scenes": dict(Counter(r["scene"] for r in recs)),
            "box_area_px": _stats([b[3] * b[4] for b in boxes]),
            "camera": {},
        }
        if cfg.engine == "3d":
            rep["scene3d"] = {}
            for k, spec in cfg.scene3d.items():
                if spec["type"] in ("uniform", "loguniform", "int_uniform") and k != "objects_per_image":
                    vals = [r["params"][k] for r in recs if k in r["params"]]
                    if k == "camera_yaw":
                        vals = [v % 90 for v in vals]
                    rep["scene3d"][k] = {**_stats(vals), "coverage_balance": uniformity(vals, spec["low"], spec["high"])}
        for k, spec in cfg.camera.items():
            vals = [r["camera"][k] for r in recs]
            if spec["type"] in ("uniform", "loguniform", "int_uniform"):
                v = np.log(vals) if spec["type"] == "loguniform" else np.asarray(vals, float)
                lo, hi = (np.log(spec["low"]), np.log(spec["high"])) if spec["type"] == "loguniform" \
                    else (spec["low"], spec["high"])
                rep["camera"][k] = {**_stats(vals), "coverage_balance": uniformity(v, lo, hi)}
            elif spec["type"] == "bernoulli":
                rep["camera"][k] = {"rate": float(np.mean(vals)), "target": spec["p"]}

        if dedup is not None:
            bank = dedup.hashes
            nn = [int(np.sort(hamming(bank[i], bank))[1]) for i in range(len(bank))] if len(bank) > 1 else []
            rep["redundancy"] = {
                "rejected_duplicates": dedup.rejected,
                "min_distance_threshold": dedup.min_distance,
                "nearest_neighbour_bits": _stats(nn),
                "diversity_score": float(np.mean(nn) / (HASH_BITS / 2)) if nn else None,
            }
        return rep


def _stats(v) -> dict:
    if not len(v):
        return {}
    a = np.asarray(v, float)
    return {"min": round(float(a.min()), 4), "mean": round(float(a.mean()), 4),
            "max": round(float(a.max()), 4), "std": round(float(a.std()), 4)}


def write_report(rep: dict, out: Path):
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    def bars(d: dict) -> str:
        m = max(d.values()) or 1
        return "\n".join(f"  {str(k):>12} | {'█' * int(30 * v / m):<30} {v}" for k, v in d.items())

    lines = [
        "# Rapport dataset-forge", "",
        f"- Images : **{rep['images']}** {rep['splits']} — {rep['resolution']} {rep['color_mode']}",
        f"- Objets : **{rep['objects']}** — images vides : {rep['empty_images']} — "
        f"objets ignorés (trop petits/masqués) : {rep['ignored_objects']}",
        f"- Visibilité des objets annotés : {rep['visibility']}" if rep["visibility"] else "", "",
        "Équilibre (1.0 = parfait) :",
        f"- classes : **{rep['classes_balance']:.3f}**",
        f"- tailles : **{rep['size_balance']:.3f}**",
        f"- positions : **{rep['position_balance']:.3f}**", "",
        "## Classes", "```", bars(rep["classes"]), "```",
        "## Tailles (relatives à la hauteur)", "```", bars(rep["size_bins"]), "```",
        "## Objets par image", "```", bars(rep["objects_per_image"]), "```",
        "## Scènes", "```", bars(rep["scenes"]), "```",
        "## Grille de positions", "```",
        *["  " + " ".join(f"{c:5d}" for c in row) for row in rep["position_grid"]], "```",
        *(["## Scène 3D", "| paramètre | min | moyenne | max | couverture |", "|---|---|---|---|---|",
            *[f"| {k} | {v['min']} | {v['mean']} | {v['max']} | {v['coverage_balance']:.3f} |"
              for k, v in rep.get("scene3d", {}).items() if v]] if rep.get("scene3d") else []),
        "## Caméra (effets capteur)", "| paramètre | min | moyenne | max | couverture |", "|---|---|---|---|---|",
    ]
    for k, s in rep["camera"].items():
        if "rate" in s:
            lines.append(f"| {k} | | taux {s['rate']:.3f} (cible {s['target']}) | | |")
        else:
            lines.append(f"| {k} | {s['min']} | {s['mean']} | {s['max']} | {s['coverage_balance']:.3f} |")
    if "redundancy" in rep:
        r = rep["redundancy"]
        lines += ["", "## Redondance",
                  f"- quasi-doublons rejetés : {r['rejected_duplicates']} (seuil {r['min_distance_threshold']} bits)",
                  f"- distance au plus proche voisin : {r['nearest_neighbour_bits']}",
                  f"- score de diversité : **{r['diversity_score']:.3f}** (1.0 ≈ images indépendantes)"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
