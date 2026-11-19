"""dataset-forge : moteur de génération d'images synthétiques pour la détection d'objets."""
from .config import ForgeConfig
from .engine import DatasetEngine
from .exporters import export_dataset

__all__ = ["ForgeConfig", "DatasetEngine", "export_dataset"]
__version__ = "0.1.0"
