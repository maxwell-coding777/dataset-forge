"""Configuration du moteur : toutes les distributions sont déclarées ici."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

RESOLUTIONS = {
    "QQVGA": (160, 120),
    "QVGA": (320, 240),
}


def _default_camera() -> dict:
    return {
        "exposure": {"type": "uniform", "low": 0.6, "high": 1.3},
        "contrast": {"type": "uniform", "low": 0.75, "high": 1.25},
        "white_balance": {"type": "uniform", "low": 0.9, "high": 1.1},
        "vignette": {"type": "uniform", "low": 0.0, "high": 0.45},
        "blur_sigma": {"type": "uniform", "low": 0.0, "high": 1.0},
        "motion_blur": {"type": "bernoulli", "p": 0.15},
        "noise": {"type": "loguniform", "low": 0.003, "high": 0.05},
        "jpeg_quality": {"type": "int_uniform", "low": 35, "high": 95},
        "shadow": {"type": "bernoulli", "p": 0.6},
    }


@dataclass
class ForgeConfig:
    resolution: str = "QVGA"
    num_images: int = 100
    seed: int = 42
    output_dir: str = "output"
    val_split: float = 0.2
    color_mode: str = "rgb"  # "rgb" (3 canaux) ou "grayscale" (1 canal)

    # Objets : classes × tailles × positions, équilibrés par quotas
    classes: list[str] = field(default_factory=lambda: ["circle", "rectangle", "triangle"])
    class_weights: list[float] | None = None  # None = classes équilibrées
    size_bins: list[float] = field(default_factory=lambda: [0.06, 0.12, 0.22, 0.40])
    size_weights: list[float] | None = None  # None = autant de petits/moyens/grands objets
    position_grid: list[int] = field(default_factory=lambda: [3, 3])
    max_iou: float = 0.3  # chevauchement maximal toléré entre deux objets
    assets_dir: str | None = None

    # Paramètres image : stratifiés par hypercube latin
    objects_per_image: dict = field(default_factory=lambda: {"type": "int_uniform", "low": 1, "high": 5})
    scenes: dict = field(default_factory=lambda: {"outdoor": 1.0, "indoor": 1.0, "texture": 1.0})
    camera: dict = field(default_factory=_default_camera)

    # Anti-redondance
    dedup: dict = field(default_factory=lambda: {"enabled": True, "min_distance": 24, "max_retries": 10})

    @property
    def size(self) -> tuple[int, int]:
        key = self.resolution.upper()
        if key not in RESOLUTIONS:
            raise ValueError(f"Résolution inconnue : {self.resolution} (choix : {list(RESOLUTIONS)})")
        return RESOLUTIONS[key]

    def validate(self):
        _ = self.size
        if self.color_mode not in ("rgb", "grayscale"):
            raise ValueError(f"color_mode doit valoir 'rgb' ou 'grayscale', pas {self.color_mode!r}")
        if self.class_weights and len(self.class_weights) != len(self.classes):
            raise ValueError("class_weights doit avoir autant d'éléments que classes")
        if self.size_weights and len(self.size_weights) != len(self.size_bins) - 1:
            raise ValueError("size_weights doit avoir len(size_bins) - 1 éléments")
        if sorted(self.size_bins) != list(self.size_bins):
            raise ValueError("size_bins doit être croissant")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ForgeConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "camera" in data:
            data["camera"] = {**_default_camera(), **data["camera"]}
        if "dedup" in data:
            data["dedup"] = {**cls().dedup, **data["dedup"]}
        return cls(**data).validate()
