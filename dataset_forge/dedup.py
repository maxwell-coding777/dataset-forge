"""Détection de quasi-doublons par empreinte perceptuelle (dHash 256 bits).

Deux images dont les empreintes diffèrent de moins de `min_distance` bits sont
considérées comme redondantes : la seconde est rejetée puis régénérée.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

HASH_BITS = 256


def dhash(img: Image.Image) -> np.ndarray:
    """Empreinte de gradient horizontal sur une vignette 17x16 en niveaux de gris -> 4 x uint64."""
    g = np.asarray(img.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return np.packbits(bits).view(">u8").astype(np.uint64)


def hamming(a: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Distances de Hamming entre une empreinte et une banque (n, 4)."""
    return np.bitwise_count(np.bitwise_xor(bank, a[None, :])).sum(axis=1)


class DuplicateFilter:
    def __init__(self, min_distance: int):
        self.min_distance = min_distance
        self._bank = np.empty((0, HASH_BITS // 64), dtype=np.uint64)
        self.rejected = 0

    def nearest(self, h: np.ndarray) -> int:
        return int(hamming(h, self._bank).min()) if len(self._bank) else HASH_BITS

    def accept(self, img: Image.Image) -> bool:
        h = dhash(img)
        if self.nearest(h) < self.min_distance:
            self.rejected += 1
            return False
        self._bank = np.vstack([self._bank, h])
        return True

    @property
    def hashes(self) -> np.ndarray:
        return self._bank
