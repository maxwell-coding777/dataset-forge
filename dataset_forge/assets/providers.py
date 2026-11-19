"""Fournisseurs d'assets : récupèrent des fichiers et les enregistrent dans le catalogue.

| fournisseur | contenu | licence | accès |
|---|---|---|---|
| url        | tout fichier (GitHub raw, site perso, archive .zip) | déclarée dans la config | libre |
| polyhaven  | HDRI, textures PBR photoscannées, modèles | CC0 | API publique |
| ambientcg  | textures PBR (2000+) | CC0 | API publique |
| objaverse  | ~800k modèles 3D (Sketchfab), catégories LVIS | par objet (CC-BY, CC0...) | paquet `objaverse` |
| sketchfab  | modèles téléchargeables | par modèle | token API (SKETCHFAB_API_TOKEN) |

Chaque fournisseur ne fait que télécharger et cataloguer (statut "pending") :
la validation (`dataset-forge-assets validate`) décide ensuite ce qui est utilisable.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .catalog import PERMISSIVE, AssetEntry, Catalog

UA = {"User-Agent": "dataset-forge/0.4 (+https://github.com/maxwell-coding777/dataset-forge)"}
MODEL_EXTS = (".glb", ".gltf", ".blend", ".fbx", ".obj")


def http_get(url: str, headers: dict | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_json(url: str, headers: dict | None = None):
    return json.loads(http_get(url, headers))


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def _save(dest: Path, data: bytes) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def _extract_model(data: bytes, dest_dir: Path) -> Path | None:
    """Décompresse une archive et renvoie le fichier modèle principal."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(dest_dir)
    cands = [p for p in dest_dir.rglob("*") if p.suffix.lower() in MODEL_EXTS]
    order = {e: i for i, e in enumerate(MODEL_EXTS)}
    return sorted(cands, key=lambda p: (order[p.suffix.lower()], len(str(p))))[0] if cands else None


# ---------------------------------------------------------------------------
# URL directe (GitHub raw, etc.)
# ---------------------------------------------------------------------------

def fetch_url(cat: Catalog, src: dict, log=print):
    kind = src["kind"]
    aid = src.get("id") or slug(Path(urllib.parse.urlparse(src["url"]).path).stem)
    if cat.has(aid):
        log(f"  = {aid} (déjà présent)")
        return
    data = http_get(src["url"])
    name = Path(urllib.parse.urlparse(src["url"]).path).name
    if kind == "model":
        base = Path("models") / src["class"] / aid
        if name.lower().endswith(".zip"):
            f = _extract_model(data, cat.root / base)
            if f is None:
                log(f"  ! {aid} : aucun modèle dans l'archive")
                return
            path = f.relative_to(cat.root)
        else:
            path = base / name
            _save(cat.root / path, data)
    elif kind == "hdri":
        path = Path("hdri") / f"{aid}{Path(name).suffix}"
        _save(cat.root / path, data)
    elif kind == "texture":
        path = Path("textures") / src["role"] / aid
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                z.extractall(cat.root / path)
        else:
            _save(cat.root / path / f"albedo{Path(name).suffix}", data)
    else:
        raise ValueError(f"kind inconnu : {kind}")
    cat.add(AssetEntry(id=aid, kind=kind, path=str(path), license=src.get("license", "unknown"), source="url",
                       cls=src.get("class"), role=src.get("role"), author=src.get("author", ""),
                       url=src.get("page", src["url"]), tags=src.get("tags", []),
                       stats={k: src[k] for k in ("size_m", "real_size") if k in src}))
    log(f"  + {aid} ({kind}, {src.get('license', '?')})")


# ---------------------------------------------------------------------------
# Poly Haven (CC0)
# ---------------------------------------------------------------------------

PH_API = "https://api.polyhaven.com"


def fetch_polyhaven(cat: Catalog, src: dict, log=print):
    kind, res = src["kind"], src.get("resolution", "1k")
    if kind == "hdri":
        assets = {}
        for c in src.get("categories", ["urban"]):
            assets.update(http_json(f"{PH_API}/assets?t=hdris&c={c}"))
        ids = sorted(assets, key=lambda k: -assets[k].get("download_count", 0))
        ids = [i for i in ids if not any(t in assets[i].get("categories", []) for t in src.get("exclude", ["night"]))]
        for aid in ids[: src.get("count", 20)]:
            eid = f"ph_{aid}"
            if cat.has(eid):
                continue
            f = http_json(f"{PH_API}/files/{aid}")["hdri"][res]["hdr"]
            path = Path("hdri") / f"{eid}_{res}.hdr"
            _save(cat.root / path, http_get(f["url"]))
            cat.add(AssetEntry(eid, "hdri", str(path), "CC0-1.0", "polyhaven", author=", ".join(assets[aid].get("authors", {})),
                               url=f"https://polyhaven.com/a/{aid}", tags=assets[aid].get("categories", [])))
            log(f"  + {eid}")
    elif kind == "texture":
        for role, queries in src["roles"].items():
            found = {}
            for q in queries:
                found.update(http_json(f"{PH_API}/assets?t=textures&c={q}"))
            ids = sorted(found, key=lambda k: -found[k].get("download_count", 0))[: src.get("per_role", 4)]
            for aid in ids:
                eid = f"ph_{aid}"
                if cat.has(eid):
                    continue
                files = http_json(f"{PH_API}/files/{aid}")
                info = http_json(f"{PH_API}/info/{aid}")
                d = Path("textures") / role / eid
                for key, out in (("Diffuse", "albedo"), ("nor_gl", "normal"), ("Rough", "roughness")):
                    if key in files and res in files[key]:
                        u = files[key][res].get("jpg", files[key][res].get("png"))["url"]
                        _save(cat.root / d / f"{out}{Path(u).suffix}", http_get(u))
                size_m = (info.get("dimensions", [2000, 2000])[0] or 2000) / 1000.0  # mm -> m
                cat.add(AssetEntry(eid, "texture", str(d), "CC0-1.0", "polyhaven", role=role,
                                   author=", ".join(info.get("authors", {})), url=f"https://polyhaven.com/a/{aid}",
                                   tags=found[aid].get("categories", []), stats={"size_m": size_m}))
                log(f"  + {eid} ({role})")
    elif kind == "model":
        # Objets annotés par catégorie Poly Haven, et/ou décor (`props`) : identifiants explicites par type
        jobs = []
        for cls, queries in src.get("classes", {}).items():
            found = {}
            for q in queries:
                found.update(http_json(f"{PH_API}/assets?t=models&c={q}"))
            jobs += [(aid, cls, None) for aid in sorted(found)[: src.get("per_class", 10)]]
        for role, ids in src.get("props", {}).items():
            jobs += [(aid, "prop", role) for aid in ids]
        for aid, cls, role in jobs:
            eid = f"ph_{aid}"
            if cat.has(eid):
                continue
            try:
                g = http_json(f"{PH_API}/files/{aid}")["gltf"][res]["gltf"]
                info = http_json(f"{PH_API}/info/{aid}")
            except Exception as e:  # identifiant inconnu ou retiré
                log(f"  ! {eid} : {type(e).__name__}: {e}"[:200])
                continue
            d = cat.root / "models" / cls / (role or "") / eid
            _save(d / Path(g["url"]).name, http_get(g["url"]))
            for rel, inc in g.get("include", {}).items():  # textures et .bin référencés
                _save(d / rel, http_get(inc["url"]))
            cat.add(AssetEntry(eid, "model", str((d / Path(g["url"]).name).relative_to(cat.root)), "CC0-1.0",
                               "polyhaven", cls=cls, role=role, author=", ".join(info.get("authors", {})),
                               url=f"https://polyhaven.com/a/{aid}", tags=info.get("categories", [])))
            log(f"  + {eid} ({cls}{':' + role if role else ''})")


# ---------------------------------------------------------------------------
# ambientCG (CC0)
# ---------------------------------------------------------------------------

def fetch_ambientcg(cat: Catalog, src: dict, log=print):
    res = src.get("resolution", "1K-JPG")
    for role, queries in src["roles"].items():
        n = 0
        for q in queries:
            url = ("https://ambientcg.com/api/v2/full_json?type=Material&include=downloadData,dimensionsData"
                   f"&sort=Popular&limit={src.get('per_role', 4) * 2}&q={urllib.parse.quote(q)}")
            for a in http_json(url).get("foundAssets", []):
                if n >= src.get("per_role", 4):
                    break
                eid = f"acg_{a['assetId']}"
                if any(x.lower() in a["assetId"].lower() for x in src.get("exclude", [])):
                    continue
                if cat.has(eid):
                    n += 1
                    continue
                dls = a["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]
                dl = next((d for d in dls if d["attribute"] == res), None)
                if dl is None:
                    continue
                d = cat.root / "textures" / role / eid
                with zipfile.ZipFile(io.BytesIO(http_get(dl["downloadLink"]))) as z:
                    z.extractall(d)
                # Normalisation des noms : *_Color -> albedo, *_NormalGL -> normal, *_Roughness -> roughness
                for f in list(d.iterdir()):
                    for pat, out in (("_Color", "albedo"), ("_NormalGL", "normal"), ("_Roughness", "roughness")):
                        if pat in f.name:
                            f.rename(d / f"{out}{f.suffix}")
                size_m = float(a.get("dimensionX") or 200) / 100.0 if a.get("dimensionX") else 2.0
                cat.add(AssetEntry(eid, "texture", str(d.relative_to(cat.root)), "CC0-1.0", "ambientcg", role=role,
                                   url=f"https://ambientcg.com/view?id={a['assetId']}", tags=a.get("tags", []),
                                   stats={"size_m": size_m}))
                log(f"  + {eid} ({role})")
                n += 1


# ---------------------------------------------------------------------------
# Objaverse (Sketchfab, catégories LVIS)
# ---------------------------------------------------------------------------

OBJAVERSE_LICENSES = {"by": "CC-BY-4.0", "by-sa": "CC-BY-SA-4.0", "cc0": "CC0-1.0"}


def text_filter(name: str, tags: list[str], rules: dict) -> tuple[bool, float]:
    """Filtre par mots-clés sur le nom et les tags : (accepté, bonus de pertinence)."""
    text = " ".join([name, *tags]).lower()
    if any(w in text for w in rules.get("exclude", [])):
        return False, 0.0
    req = rules.get("require_any", [])
    if req and not any(w in text for w in req):
        return False, 0.0
    return True, float(sum(w in text for w in rules.get("prefer", [])))


def fetch_objaverse(cat: Catalog, src: dict, log=print):
    try:
        import objaverse  # uv sync --extra assets
    except ImportError as e:
        raise RuntimeError("Installer le paquet objaverse : uv sync --extra assets") from e
    lvis = objaverse.load_lvis_annotations()
    for cls, cats in src["classes"].items():
        uids = [u for c in cats for u in lvis.get(c, [])]
        missing = [c for c in cats if c not in lvis]
        if missing:
            log(f"  ! catégories LVIS inconnues : {missing}")
        ann = objaverse.load_annotations(uids)
        ok = []
        rules = src.get("filters", {}).get(cls, {})
        for u in uids:
            a = ann.get(u, {})
            lic = OBJAVERSE_LICENSES.get(a.get("license", ""))
            if not lic or lic not in src.get("licenses", PERMISSIVE) or cat.has(f"ov_{u}"):
                continue
            keep, bonus = text_filter(a.get("name", ""), [t.get("name", "") for t in a.get("tags", [])], rules)
            if keep:
                # Pertinence (mots recherchés) d'abord, puis popularité (en moyenne meilleure qualité)
                ok.append((bonus * 1000 + a.get("likeCount", 0) + a.get("viewCount", 0) / 100, u, a, lic))
        ok.sort(reverse=True)
        sel = ok[: src.get("per_class", 20)]
        paths = objaverse.load_objects([u for _, u, _, _ in sel], download_processes=src.get("processes", 4))
        for _, u, a, lic in sel:
            if u not in paths:
                continue
            d = cat.root / "models" / cls / f"ov_{u}"
            d.mkdir(parents=True, exist_ok=True)
            dst = d / "model.glb"
            shutil.copy(paths[u], dst)
            cat.add(AssetEntry(f"ov_{u}", "model", str(dst.relative_to(cat.root)), lic, "objaverse", cls=cls,
                               author=a.get("user", {}).get("displayName", ""), url=a.get("viewerUrl", ""),
                               tags=[t.get("name", "") for t in a.get("tags", [])][:10]))
            log(f"  + ov_{u} ({cls}, {lic}) {a.get('name', '')}")


# ---------------------------------------------------------------------------
# Sketchfab (API officielle, token requis)
# ---------------------------------------------------------------------------

SKETCHFAB_LICENSES = {"cc0": "CC0-1.0", "by": "CC-BY-4.0", "by-sa": "CC-BY-SA-4.0"}


def _sketchfab_search(cls_spec, licenses: list[str], max_faces: int, max_pages: int, auth: dict):
    """Résultats de recherche (dédupliqués) pour une classe : requêtes × licences × pages."""
    if isinstance(cls_spec, str):
        cls_spec = {"queries": [cls_spec]}
    elif isinstance(cls_spec, list):
        cls_spec = {"queries": cls_spec}
    cats = cls_spec.get("categories", [])
    seen: dict[str, tuple[dict, str]] = {}
    for q in cls_spec.get("queries", []):
        for lic_slug in licenses:
            params = {"type": "models", "downloadable": "true", "archives_flavours": "false",
                      "sort_by": "-likeCount", "license": lic_slug, "q": q, "max_face_count": max_faces,
                      "count": 24}
            if cats:
                params["categories"] = ",".join(cats)
            url = "https://api.sketchfab.com/v3/search?" + urllib.parse.urlencode(params)
            for _ in range(max_pages):
                page = http_json(url, auth)
                for m in page.get("results", []):
                    seen.setdefault(m["uid"], (m, lic_slug))
                url = page.get("next")
                if not url:
                    break
    return list(seen.values())


def _sketchfab_download_info(uid: str, auth: dict, log=print, waits=(15, 30, 60, 120, 240)):
    """Lien de téléchargement ; l'API limite le débit (HTTP 429, sans Retry-After) : attente croissante."""
    for w in (*waits, None):
        try:
            return http_json(f"https://api.sketchfab.com/v3/models/{uid}/download", auth)
        except urllib.error.HTTPError as e:
            if e.code != 429 or w is None:
                raise
            log(f"    (limite de débit Sketchfab : pause {w} s)")
            time.sleep(w)


def fetch_sketchfab(cat: Catalog, src: dict, log=print):
    token = next((os.environ[k] for k in (src.get("token_env", "SKETCHFAB_API_TOKEN"), "SKETCHFAB_API_TOKEN",
                                          "SKETCHFAB_TOKEN") if os.environ.get(k)), None)
    # Sans token local : authentification déléguée au proxy (« network secret » de l'environnement cloud
    # Claude Code, qui ajoute l'en-tête Authorization vers api.sketchfab.com sans exposer la clé).
    auth = {"Authorization": f"Token {token}"} if token else {}
    if not token:
        log("  (pas de token local : authentification par le proxy / network secret)")
    licenses = src.get("licenses", ["cc0", "by"])
    max_mb = float(src.get("max_mb", 80))
    as_prop = bool(src.get("as_prop"))  # les clés de `classes` sont alors des types de décor (non annotés)
    for cls, spec in src["classes"].items():
        rules = src.get("filters", {}).get(cls, {})
        ranked = []
        for m, lic_slug in _sketchfab_search(spec, licenses, src.get("max_faces", 300000),
                                             src.get("max_pages", 2), auth):
            if cat.has(f"sf_{m['uid']}"):
                continue
            keep, bonus = text_filter(m.get("name", ""), [t["name"] for t in m.get("tags", [])], rules)
            if keep:
                # Pertinence (mots recherchés) d'abord, puis popularité
                ranked.append((bonus * 1000 + m.get("likeCount", 0), m["uid"], m, lic_slug))
        ranked.sort(key=lambda r: r[0], reverse=True)
        log(f"  {cls} : {len(ranked)} candidats après filtrage")
        n = 0
        for _, uid, m, lic_slug in ranked:
            if n >= src.get("per_class", 10):
                break
            eid = f"sf_{uid}"
            time.sleep(float(src.get("delay", 2)))
            try:
                dl = _sketchfab_download_info(uid, auth, log)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise RuntimeError("Sketchfab refuse le téléchargement (401/403) : token absent ou invalide. "
                                       "Définir SKETCHFAB_TOKEN, ou un network secret pour api.sketchfab.com") from e
                log(f"  ! {eid} : HTTP {e.code}")
                continue
            fmt = "glb" if dl.get("glb") else "gltf" if dl.get("gltf") else None
            if not fmt:
                continue
            size_mb = (dl[fmt].get("size") or 0) / 1e6
            if size_mb > max_mb:
                log(f"  - {eid} ignoré : {size_mb:.0f} Mo > {max_mb:.0f} Mo")
                continue
            d = cat.root / "models" / ("prop/" + cls if as_prop else cls) / eid
            try:
                data = http_get(dl[fmt]["url"], timeout=600)
                f = _save(d / "model.glb", data) if fmt == "glb" else _extract_model(data, d)
            except Exception as e:  # un téléchargement raté ne bloque pas les autres
                log(f"  ! {eid} : {type(e).__name__}: {e}"[:200])
                shutil.rmtree(d, ignore_errors=True)
                continue
            if f is None:
                continue
            cat.add(AssetEntry(eid, "model", str(f.relative_to(cat.root)), SKETCHFAB_LICENSES[lic_slug], "sketchfab",
                               cls="prop" if as_prop else cls, role=cls if as_prop else None,
                               author=m.get("user", {}).get("displayName", ""), url=m.get("viewerUrl", ""),
                               tags=[t["name"] for t in m.get("tags", [])][:10],
                               stats={"name": m.get("name", ""), "faces_src": m.get("faceCount")}))
            log(f"  + {eid} ({cls}, {SKETCHFAB_LICENSES[lic_slug]}) {m.get('name', '')}")
            n += 1


PROVIDERS = {
    "url": fetch_url,
    "polyhaven": fetch_polyhaven,
    "ambientcg": fetch_ambientcg,
    "objaverse": fetch_objaverse,
    "sketchfab": fetch_sketchfab,
}
