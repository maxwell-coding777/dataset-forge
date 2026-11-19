"""Configuration du moteur de génération."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

RESOLUTIONS = {
    "QQVGA": (160, 120),
    "QVGA": (320, 240),
}


@dataclass
class ForgeConfig:
    resolution: str = "QVGA"
    num_images: int = 100
    seed: int | None = 42
    output_dir: str = "output"
    classes: list[str] = field(default_factory=lambda: ["circle", "rectangle", "triangle"])
    objects_per_image: tuple[int, int] = (1, 5)
    object_scale: tuple[float, float] = (0.08, 0.35)  # taille relative à la hauteur de l'image
    assets_dir: str | None = None  # dossier de découpes PNG (transparence) : assets/<classe>/*.png
    val_split: float = 0.2
    effects: dict = field(default_factory=lambda: {
        "lighting": 0.8,
        "shadow": 0.6,
        "blur": 0.4,
        "motion_blur": 0.15,
        "sensor_noise": 0.9,
        "vignette": 0.5,
        "jpeg": 0.7,
    })

    @property
    def size(self) -> tuple[int, int]:
        key = self.resolution.upper()
        if key not in RESOLUTIONS:
            raise ValueError(f"Résolution inconnue : {self.resolution} (choix : {list(RESOLUTIONS)})")
        return RESOLUTIONS[key]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ForgeConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for key in ("objects_per_image", "object_scale"):
            if key in data:
                data[key] = tuple(data[key])
        if "effects" in data:
            data["effects"] = {**cls().effects, **data["effects"]}
        return cls(**data)
