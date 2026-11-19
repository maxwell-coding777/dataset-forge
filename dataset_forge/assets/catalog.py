"""Catalogue des assets : ce qui a été importé, d'où, sous quelle licence, et s'il est validé.

Le catalogue (assets/catalog.json) est la seule source de vérité pour le moteur
de rendu : un asset n'est utilisé que s'il a le statut "ok". Chaque image du
dataset garde la liste des assets employés, et un fichier ATTRIBUTION.md est
généré à l'export pour les licences qui exigent de citer l'auteur (CC-BY...).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Licences acceptées par défaut pour un dataset d'entraînement (usage commercial possible)
PERMISSIVE = {"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "MIT", "Apache-2.0", "Public-Domain"}
NEEDS_ATTRIBUTION = {"CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0"}


@dataclass
class AssetEntry:
    id: str
    kind: str  # "model" | "hdri" | "texture"
    path: str  # relatif au dossier racine des assets (fichier ou dossier)
    license: str
    source: str  # fournisseur : url, polyhaven, ambientcg, objaverse, sketchfab, local
    cls: str | None = None  # classe annotée pour un modèle (car, bicycle, person...) ou "prop" (décor non annoté)
    role: str | None = None  # rôle d'une texture : road, bike_lane, sidewalk, curb, verge, wall
    author: str = ""
    url: str = ""  # page d'origine
    tags: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | ok | rejected
    reason: str = ""  # motif de rejet
    stats: dict = field(default_factory=dict)  # dimensions, triangles, taille physique de texture...


class Catalog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.file = self.root / "catalog.json"
        self.entries: dict[str, AssetEntry] = {}
        if self.file.exists():
            for d in json.loads(self.file.read_text(encoding="utf-8")):
                self.entries[d["id"]] = AssetEntry(**d)

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        data = [asdict(e) for e in sorted(self.entries.values(), key=lambda e: (e.kind, e.cls or e.role or "", e.id))]
        self.file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, e: AssetEntry, overwrite: bool = False) -> bool:
        if e.id in self.entries and not overwrite:
            return False
        self.entries[e.id] = e
        return True

    def has(self, asset_id: str) -> bool:
        """Déjà récupéré : rejeté (inutile de le retélécharger) ou fichier présent sur disque.

        Seul catalog.json est versionné : sur un clone neuf, `fetch` retélécharge donc les
        fichiers manquants, et l'entrée existante (statut, stats de validation) est conservée.
        """
        e = self.entries.get(asset_id)
        return e is not None and (e.status == "rejected" or (self.root / e.path).exists())

    def query(self, kind: str, cls: str | None = None, role: str | None = None, status: str = "ok",
              exclude_tags: tuple = ()) -> list[AssetEntry]:
        out = []
        for e in self.entries.values():
            if e.kind != kind or (status and e.status != status):
                continue
            if cls is not None and e.cls != cls:
                continue
            if role is not None and e.role != role:
                continue
            if any(t in e.tags for t in exclude_tags):
                continue
            out.append(e)
        return sorted(out, key=lambda e: e.id)

    def abspath(self, e: AssetEntry) -> Path:
        return self.root / e.path

    def summary(self) -> dict:
        out: dict = {}
        for e in self.entries.values():
            key = f"{e.kind}:{e.cls or e.role or '-'}"
            out.setdefault(key, {}).setdefault(e.status, 0)
            out[key][e.status] += 1
        return dict(sorted(out.items()))


def write_attribution(catalog: Catalog, used_ids: set[str], out: Path):
    """Crédits des assets réellement utilisés dans le dataset."""
    used = [catalog.entries[i] for i in sorted(used_ids) if i in catalog.entries]
    lines = ["# Attributions", "", "Assets tiers utilisés pour générer ce dataset.", "",
             "| Asset | Type | Auteur | Licence | Source |", "|---|---|---|---|---|"]
    for e in used:
        lines.append(f"| {e.id} | {e.kind} | {e.author or '?'} | {e.license} | {e.url or e.source} |")
    needs = [e for e in used if e.license in NEEDS_ATTRIBUTION]
    lines += ["", f"{len(needs)} asset(s) sous licence exigeant une attribution (CC-BY) : "
              "citer ce fichier lors de toute diffusion du dataset."]
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
