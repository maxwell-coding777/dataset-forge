"""Planification contrôlée du dataset.

Deux mécanismes complémentaires garantissent des distributions maîtrisées :

1. **Paramètres d'image (scène, caméra, nombre d'objets)** : échantillonnage par
   hypercube latin (LHS). Chaque paramètre est stratifié en N strates (N = nombre
   d'images) : les distributions empiriques collent aux distributions cibles, même
   sur de petits datasets, et l'espace est couvert sans trous ni amas.

2. **Paramètres d'objet (classe × taille × position)** : équilibrage par quotas.
   L'espace est découpé en cellules ; chaque nouvel objet est placé dans la cellule
   la plus en retard sur sa cible. Les classes, tailles et positions restent
   équilibrées tout au long de la génération.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Distributions déclaratives (YAML -> inverse de la fonction de répartition)
# ---------------------------------------------------------------------------


def inverse_cdf(spec: dict, u: float) -> Any:
    """Transforme u ∈ [0, 1) en une valeur de la distribution décrite par `spec`."""
    t = spec["type"]
    if t == "uniform":
        return float(spec["low"] + u * (spec["high"] - spec["low"]))
    if t == "loguniform":
        lo, hi = np.log(spec["low"]), np.log(spec["high"])
        return float(np.exp(lo + u * (hi - lo)))
    if t == "int_uniform":
        lo, hi = spec["low"], spec["high"]
        return int(min(hi, lo + np.floor(u * (hi - lo + 1))))
    if t == "bernoulli":
        return bool(u < spec["p"])
    if t == "categorical":
        names = list(spec["values"])
        w = np.array([spec["values"][k] for k in names], dtype=float)
        cdf = np.cumsum(w / w.sum())
        return names[int(np.searchsorted(cdf, u, side="right").clip(0, len(names) - 1))]
    if t == "constant":
        return spec["value"]
    raise ValueError(f"Type de distribution inconnu : {t}")


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Matrice (n, d) : chaque colonne contient exactement un point par strate [i/n, (i+1)/n)."""
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


@dataclass
class ObjectPlan:
    class_id: int
    size_bin: int
    cell: tuple[int, int]  # (colonne, ligne) dans la grille de positions
    scale: float  # taille du plus grand côté, relative à la hauteur de l'image
    cx: float  # centre, normalisé [0, 1]
    cy: float


@dataclass
class ImagePlan:
    index: int
    seed: int
    scene: str
    camera: dict[str, Any]
    objects: list[ObjectPlan] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)  # paramètres de scène (moteur 3D)

    def to_dict(self) -> dict:
        return {
            "index": self.index, "seed": self.seed, "scene": self.scene, "camera": self.camera,
            "params": self.params, "objects": [o.__dict__ | {"cell": list(o.cell)} for o in self.objects],
        }


class QuotaBalancer:
    """Choisit la cellule (classe, taille, position) la plus en retard sur sa cible."""

    def __init__(self, class_w, size_w, grid: tuple[int, int], rng: np.random.Generator):
        gx, gy = grid
        pos_w = np.full(gx * gy, 1.0 / (gx * gy))
        cw = np.asarray(class_w, float) / np.sum(class_w)
        sw = np.asarray(size_w, float) / np.sum(size_w)
        self.target = np.einsum("i,j,k->ijk", cw, sw, pos_w)  # fractions cibles
        self.counts = np.zeros_like(self.target)
        self.grid = grid
        self.rng = rng

    def pick(self, pending: np.ndarray) -> tuple[int, int, int]:
        total = self.counts.sum() + pending.sum() + 1
        deficit = self.target * total - (self.counts + pending)
        best = np.flatnonzero(deficit.ravel() >= deficit.max() - 1e-9)
        return np.unravel_index(self.rng.choice(best), self.target.shape)

    def commit(self, cells):
        for c in cells:
            self.counts[c] += 1


class DatasetPlanner:
    def __init__(self, cfg):
        self.cfg = cfg
        root = np.random.SeedSequence(cfg.seed)
        self._plan_rng = np.random.default_rng(root.spawn(1)[0])
        self._image_seeds = root.spawn(cfg.num_images * (cfg.dedup.get("max_retries", 0) + 1) + 1)

        # Paramètres image tirés par hypercube latin
        self.image_specs: dict[str, dict] = {
            "scene": {"type": "categorical", "values": cfg.scenes},
            "n_objects": cfg.objects_per_image,
            **{f"camera.{k}": v for k, v in cfg.camera.items()},
        }
        self.lhs = latin_hypercube(cfg.num_images, len(self.image_specs), self._plan_rng)

        n_bins = len(cfg.size_bins) - 1
        size_w = cfg.size_weights or [1.0] * n_bins
        class_w = cfg.class_weights or [1.0] * len(cfg.classes)
        self.balancer = QuotaBalancer(class_w, size_w, tuple(cfg.position_grid), self._plan_rng)
        self._seed_cursor = 0

    def _next_seed(self) -> int:
        s = int(self._image_seeds[self._seed_cursor].generate_state(1)[0])
        self._seed_cursor += 1
        return s

    def plan(self, index: int) -> ImagePlan:
        """Plan d'une image (non validé tant que `commit` n'est pas appelé)."""
        row = self.lhs[index]
        vals = {k: inverse_cdf(spec, row[j]) for j, (k, spec) in enumerate(self.image_specs.items())}
        camera = {k.split(".", 1)[1]: v for k, v in vals.items() if k.startswith("camera.")}
        plan = ImagePlan(index, self._next_seed(), vals["scene"], camera)

        rng = self._plan_rng
        gx, gy = self.cfg.position_grid
        bins = self.cfg.size_bins
        pending = np.zeros_like(self.balancer.counts)
        for _ in range(int(vals["n_objects"])):
            c, s, p = self.balancer.pick(pending)
            pending[c, s, p] += 1
            col, line = p % gx, p // gx
            lo, hi = np.log(bins[s]), np.log(bins[s + 1])
            plan.objects.append(ObjectPlan(
                class_id=int(c), size_bin=int(s), cell=(int(col), int(line)),
                scale=float(np.exp(rng.uniform(lo, hi))),
                cx=float((col + rng.random()) / gx), cy=float((line + rng.random()) / gy),
            ))
        return plan

    def commit(self, plan: ImagePlan):
        gx = self.cfg.position_grid[0]
        self.balancer.commit([(o.class_id, o.size_bin, o.cell[1] * gx + o.cell[0]) for o in plan.objects])


class Planner3D(DatasetPlanner):
    """Planification pour le moteur 3D.

    Paramètres de scène et caméra 3D : hypercube latin (comme en 2D).
    Objets : quotas sur classe × cellule de l'image. Dans une vue en plongée, la
    ligne de la cellule fixe la distance, donc la taille apparente : équilibrer les
    positions équilibre aussi les tailles.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        root = np.random.SeedSequence(cfg.seed)
        self._plan_rng = np.random.default_rng(root.spawn(1)[0])
        self._image_seeds = root.spawn(cfg.num_images * (cfg.dedup.get("max_retries", 0) + 1) + 1)
        s3 = cfg.scene3d
        self.image_specs = {
            "n_objects": s3["objects_per_image"],
            **{f"scene.{k}": v for k, v in s3.items() if k != "objects_per_image"},
            **{f"camera.{k}": v for k, v in cfg.camera.items()},
        }
        self.lhs = latin_hypercube(cfg.num_images, len(self.image_specs), self._plan_rng)
        class_w = cfg.class_weights or [1.0] * len(cfg.classes)
        # Taille contrainte (render3d.object_size) : quotas aussi sur les tranches de taille (size_bins)
        n_size = len(cfg.size_bins) - 1 if cfg.render3d.get("object_size") else 1
        size_w = (cfg.size_weights or [1.0] * n_size) if n_size > 1 else [1.0]
        self.balancer = QuotaBalancer(class_w, size_w, tuple(cfg.position_grid), self._plan_rng)
        self._seed_cursor = 0

    def plan(self, index: int) -> ImagePlan:
        row = self.lhs[index]
        vals = {k: inverse_cdf(spec, row[j]) for j, (k, spec) in enumerate(self.image_specs.items())}
        camera = {k.split(".", 1)[1]: v for k, v in vals.items() if k.startswith("camera.")}
        params = {k.split(".", 1)[1]: v for k, v in vals.items() if k.startswith("scene.")}
        # Vue 3/4 : le lacet est tiré dans un quadrant, puis le quadrant est choisi au hasard
        quadrant = int(self._plan_rng.integers(4))
        params["camera_yaw_quadrant"] = quadrant
        if "camera_yaw" in params:
            params["camera_yaw"] = float(params["camera_yaw"] + 90 * quadrant)
        plan = ImagePlan(index, self._next_seed(), "street", camera, params=params)
        rng = self._plan_rng
        gx, gy = self.cfg.position_grid
        pending = np.zeros_like(self.balancer.counts)
        for _ in range(int(vals["n_objects"])):
            c, s, p = self.balancer.pick(pending)
            pending[c, s, p] += 1
            col, line = p % gx, p // gx
            plan.objects.append(ObjectPlan(int(c), int(s), (int(col), int(line)), 1.0,
                                           float((col + rng.random()) / gx), float((line + rng.random()) / gy)))
        return plan

    def commit(self, plan: ImagePlan):
        gx = self.cfg.position_grid[0]
        ns = self.balancer.counts.shape[1]  # 1 tranche si la taille n'est pas contrainte
        self.balancer.commit([(o.class_id, min(o.size_bin, ns - 1), o.cell[1] * gx + o.cell[0])
                              for o in plan.objects])
