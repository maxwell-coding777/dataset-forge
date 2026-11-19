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


def _default_scene3d() -> dict:
    return {
        "objects_per_image": {"type": "int_uniform", "low": 2, "high": 7},
        "camera_height": {"type": "uniform", "low": 3.0, "high": 9.0},      # m
        "camera_pitch": {"type": "uniform", "low": 18.0, "high": 45.0},     # degrés sous l'horizon
        "camera_yaw": {"type": "uniform", "low": 15.0, "high": 75.0},       # angle avec l'axe de la route (vue 3/4)
        "camera_roll": {"type": "uniform", "low": -2.0, "high": 2.0},
        "focal_mm": {"type": "uniform", "low": 20.0, "high": 40.0},         # équivalent 24x36
        "sun_elevation": {"type": "uniform", "low": 8.0, "high": 65.0},
        "sun_azimuth": {"type": "uniform", "low": 0.0, "high": 360.0},
        "overcast": {"type": "uniform", "low": 0.0, "high": 0.85},
        "exposure_ev": {"type": "uniform", "low": -0.8, "high": 0.6},
        "bike_lane": {"type": "bernoulli", "p": 0.85},
        "props_density": {"type": "uniform", "low": 0.3, "high": 1.0},
    }


@dataclass
class ForgeConfig:
    engine: str = "2d"  # "2d" (formes procédurales) ou "3d" (Blender)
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

    # Moteur 3D
    scene3d: dict = field(default_factory=_default_scene3d)
    scene3d_options: dict = field(default_factory=lambda: {"rider_probability": 0.6})
    class_zones: dict = field(default_factory=dict)  # ex. {bicycle: {bike_lane: 0.8, road: 0.2}}
    render3d: dict = field(default_factory=lambda: {
        "samples": 16, "denoise": True, "max_bounces": 4, "max_distance": 70, "device": "cpu",
        "min_visibility": 0.15, "min_box_px": 4, "min_object_px": 12, "hdri_dir": None,
        "hdri_probability": 0.7, "texture_probability": 0.85, "real_asset_ratio": 0.85,
    })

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
        if self.engine not in ("2d", "3d"):
            raise ValueError(f"engine doit valoir '2d' ou '3d', pas {self.engine!r}")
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
        if "scene3d" in data:
            data["scene3d"] = {**_default_scene3d(), **data["scene3d"]}
        if "render3d" in data:
            data["render3d"] = {**cls().render3d, **data["render3d"]}
        if "dedup" in data:
            data["dedup"] = {**cls().dedup, **data["dedup"]}
        return cls(**data).validate()
