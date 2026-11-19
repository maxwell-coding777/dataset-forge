"""Réparation de fichiers glTF binaires avant import dans Blender.

Le paquet `bpy` (PyPI) n'embarque pas la bibliothèque Draco : les .glb compressés
avec KHR_draco_mesh_compression (très courants sur le web) ne s'importent pas.
`undraco` décode chaque primitive avec DracoPy et réécrit un .glb standard.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

DRACO = "KHR_draco_mesh_compression"
TYPE_FOR_COMPONENTS = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}


def read_glb(path: Path) -> tuple[dict, bytes]:
    b = path.read_bytes()
    magic, _, _ = struct.unpack("<III", b[:12])
    if magic != 0x46546C67:
        raise ValueError("pas un fichier .glb")
    jlen = struct.unpack("<I", b[12:16])[0]
    js = json.loads(b[20:20 + jlen])
    rest = b[20 + jlen:]
    bin_chunk = rest[8:8 + struct.unpack("<I", rest[:4])[0]] if len(rest) >= 8 else b""
    return js, bin_chunk


def write_glb(path: Path, js: dict, bin_chunk: bytes):
    jb = json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * (-len(jb) % 4)
    bin_chunk += b"\0" * (-len(bin_chunk) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bin_chunk)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(jb), 0x4E4F534A) + jb
                     + struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk)


def is_draco(path: Path) -> bool:
    if path.suffix.lower() != ".glb":
        return False
    try:
        js, _ = read_glb(path)
    except Exception:
        return False
    return DRACO in js.get("extensionsUsed", [])


def undraco(src: Path, dst: Path) -> Path:
    import DracoPy

    js, binc = read_glb(src)
    out = bytearray(binc)

    def add_view(arr: np.ndarray, target: int | None) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        off = len(out)
        out.extend(arr.tobytes())
        js["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes,
                                  **({"target": target} if target else {})})
        return len(js["bufferViews"]) - 1

    def add_accessor(arr: np.ndarray, ctype: int, target: int, minmax: bool = False) -> int:
        view = add_view(arr, target)
        n_comp = 1 if arr.ndim == 1 else arr.shape[1]
        acc = {"bufferView": view, "componentType": ctype, "count": int(arr.shape[0]),
               "type": TYPE_FOR_COMPONENTS[n_comp]}
        if minmax:
            acc["min"] = arr.min(0).astype(float).tolist()
            acc["max"] = arr.max(0).astype(float).tolist()
        js["accessors"].append(acc)
        return len(js["accessors"]) - 1

    for mesh in js.get("meshes", []):
        for prim in mesh["primitives"]:
            ext = prim.get("extensions", {}).get(DRACO)
            if not ext:
                continue
            bv = js["bufferViews"][ext["bufferView"]]
            off = bv.get("byteOffset", 0)
            m = DracoPy.decode(bytes(binc[off:off + bv["byteLength"]]))
            for name, uid in ext["attributes"].items():
                a = m.get_attribute_by_unique_id(uid)
                data = np.asarray(a["data"], dtype=np.float32).reshape(-1, a["num_components"])
                if name.startswith("JOINTS"):
                    prim["attributes"][name] = add_accessor(data.astype(np.uint16), 5123, 34962)
                else:
                    prim["attributes"][name] = add_accessor(data, 5126, 34962, minmax=(name == "POSITION"))
            faces = np.asarray(m.faces, dtype=np.uint32).reshape(-1)
            prim["indices"] = add_accessor(faces, 5125, 34963)
            del prim["extensions"][DRACO]
            if not prim["extensions"]:
                del prim["extensions"]
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in js:
            js[key] = [e for e in js[key] if e != DRACO]
            if not js[key]:
                del js[key]
    js["buffers"][0]["byteLength"] = len(out) + (-len(out) % 4)
    write_glb(dst, js, bytes(out))
    return dst
