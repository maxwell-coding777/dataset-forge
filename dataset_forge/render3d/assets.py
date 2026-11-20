"""Utilisation des assets du catalogue dans le rendu 3D.

- Modèles : import, normalisation (centre, sol, orientation, échelle réelle),
  recoloration de la carrosserie pour multiplier la diversité.
- HDRI : éclairage et arrière-plan photographiques.
- Textures PBR : sols et murs selon leur rôle (road, sidewalk, wall...).
Le procédural sert de repli quand le catalogue ne couvre pas un besoin.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..assets.catalog import AssetEntry, Catalog
from ..assets.validate import import_model
from . import bl
from .objects3d import CAR_PAINT, Built, mount_rider
from .riders import find_rig, pose_rider

# Dimension de référence (m) : (axe, min, max) — "x" longueur, "z" hauteur
REAL_SIZE = {
    "person": ("z", 1.5, 1.95),
    "bicycle": ("x", 1.6, 1.85),
    "car": ("x", 3.8, 5.0),
    "motorcycle": ("x", 1.9, 2.3),
    "moped": ("x", 1.6, 1.9),  # scooter / cyclomoteur
    "bus": ("x", 10.0, 13.0),
    "truck": ("x", 6.0, 10.0),
    "scooter": ("x", 1.0, 1.2),
}
EXTS = (".glb", ".gltf", ".blend", ".fbx", ".obj")

# Décor réel (cls "prop", non annoté) : hauteur plausible (m) par type. Un modèle déjà à l'échelle réelle
# (Poly Haven) garde sa taille à ±8 % près ; sinon il est remis dans la plage.
PROP_HEIGHT = {
    "tree": (4.0, 10.0),
    "street_lamp": (3.5, 9.0),
    "sign": (2.0, 3.5),
    "bench": (0.4, 1.1),
    "trash_can": (0.6, 1.4),
    "utility_box": (0.8, 1.7),
    "barrier": (0.6, 1.3),
    "bollard": (0.5, 1.2),
    "hydrant": (0.5, 1.0),
    "planter": (0.3, 1.4),
    "shrub": (0.3, 2.2),
    "bike_rack": (0.6, 1.1),
    "clutter": (0.2, 1.0),  # sacs, cartons, tonneaux
}
# Orientation : "along" = grande dimension le long de la route, "random" = lacet quelconque,
# "arm" = lampadaire, crosse tournée vers la chaussée
PROP_ALIGN = {"tree": "random", "shrub": "random", "hydrant": "random", "clutter": "random", "bollard": "random",
              "street_lamp": "arm", "sign": "facing"}


class AssetLibrary3D:
    vary_people = True  # apparence des scans de personnes variée à chaque image (render3d.vary_people)
    use_lod = True  # modèles allégés pour le rendu basse résolution (render3d.use_lod)

    def __init__(self, root: str | None, classes: list[str]):
        self.catalog = Catalog(root) if root and Path(root).is_dir() else None
        self.models: dict[str, list[AssetEntry]] = {}
        self.missing: set[str] = set()
        if self.catalog:
            for c in classes:
                found = self._present(self.catalog.query("model", cls=c))
                # Fichiers déposés à la main dans assets/3d/<classe>/ (sans passer par le catalogue)
                manual = Path(root) / "3d" / c
                if manual.is_dir():
                    for f in sorted(manual.glob("*")):
                        if f.suffix.lower() in EXTS:
                            found.append(AssetEntry(f"local_{f.stem}", "model", str(f.relative_to(root)),
                                                    "local", "local", cls=c, status="ok"))
                if found:
                    self.models[c] = found
        self._load_props()
        self._load_riders()

    # ------------------------------------------------------------------
    # Cyclistes réalistes : scans riggés (voir riders.py)
    # ------------------------------------------------------------------
    def _load_riders(self):
        """Scans de personnes candidats : riggés ou non, on ne le sait qu'à l'import (mis en cache).
        Les scans en T-pose, rejetés comme piétons, conviennent comme cyclistes une fois posés."""
        self.rider_pool, self._no_rig = [], set()
        if not self.catalog:
            return
        for e in self._present(self.catalog.query("model", cls="person", status=None)):
            if e.status == "ok" or (e.status == "rejected" and not e.reason.startswith("manuel")
                                    and ("emprise" in e.reason or "triangles" in e.reason)):
                self.rider_pool.append(e)

    def rider(self, root, meta: dict, rng, ratio: float = 0.7, max_miss: float = 0.06):
        """Cycliste réaliste posé sur le vélo de `root` ; None -> cycliste procédural.

        Contrôle qualité : si un pied ou une main reste à plus de `max_miss` de sa cible, la pose est
        rejetée (on essaie un autre scan, puis on renonce)."""
        pool = [e for e in self.rider_pool if e.id not in self._no_rig]
        if not pool or rng.random() >= ratio:
            return None
        for _ in range(5):
            e = pool[rng.integers(len(pool))]
            objs = import_model(self._model_path(e))
            arm = next((o for o in objs if o.type == "ARMATURE"), None)
            rig = find_rig(arm) if arm else None
            if rig is None:
                self._no_rig.add(e.id)
                _delete(objs)
                pool = [x for x in pool if x.id != e.id]
                if not pool:
                    return None
                continue
            holder, empties, miss = pose_rider(objs, rig, root, meta.get("saddle"), meta["bar"], meta.get("bb"),
                                               meta.get("crank", 0.0), meta.get("phase", 0.0),
                                               meta.get("lean", (0.15, 0.45)), rng, key=e.id,
                                               stand=meta.get("stand"))
            if miss <= max_miss:
                self.last_rider = e.id
                if self.vary_people:
                    vary_appearance(objs, rng)
                return holder
            _delete(objs + empties + [holder])
        return None

    # ------------------------------------------------------------------
    # Décor réel
    # ------------------------------------------------------------------
    def _load_props(self):
        self.props: dict[str, list[AssetEntry]] = {}
        if self.catalog:
            for e in self._present(self.catalog.query("model", cls="prop")):
                if e.role:
                    self.props.setdefault(e.role, []).append(e)
        self._tpl: dict[str, tuple] = {}

    def has_prop(self, role: str) -> bool:
        return bool(self.props.get(role))

    def new_scene(self):
        """À appeler après chaque remise à zéro de la scène : les gabarits importés n'existent plus."""
        self._tpl = {}

    def _template(self, e: AssetEntry):
        """Importe un modèle une fois par image : racine normalisée (centrée, au sol, longueur sur X)."""
        if e.id not in self._tpl:
            objs = import_model(self._model_path(e))
            st = e.stats
            lo, hi, rot90 = Vector(st["lo"]), Vector(st["hi"]), st.get("rot90", False)
            # Côté de la crosse mesuré dans le repère d'origine ; une rotation de +90° envoie +Y sur -X
            c0 = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
            arm = self._arm_sign(objs, c0, rot90) if e.role == "street_lamp" else 1.0
            if rot90:
                arm = -arm
            root = bl.empty(f"proptpl_{e.role}")
            for o in objs:
                if o.parent is None:
                    o.parent = root
            bpy.context.view_layer.update()
            c = c0
            inner = bl.empty("prop_norm")
            for o in list(root.children):
                o.matrix_world = Matrix.Translation(-c) @ o.matrix_world
                o.parent = inner
                o.matrix_parent_inverse = Matrix.Identity(4)
            inner.parent = root
            inner.rotation_euler[2] = math.pi / 2 if rot90 else 0.0
            ext = hi - lo
            self._tpl[e.id] = (root, float(ext.z), arm, True)
        return self._tpl[e.id]

    @staticmethod
    def _arm_sign(objs, c, rot90: bool) -> float:
        """Côté (+X / -X après normalisation) vers lequel penche le haut du lampadaire."""
        pts = []
        for o in objs:
            if o.type == "MESH" and len(o.data.vertices):
                co = np.empty(len(o.data.vertices) * 3)
                o.data.vertices.foreach_get("co", co)
                co = co.reshape(-1, 3)[:: max(1, len(o.data.vertices) // 3000)]
                mw = np.array(o.matrix_world)
                pts.append(co @ mw[:3, :3].T + mw[:3, 3])
        if not pts:
            return 1.0
        a = np.concatenate(pts)
        top = a[a[:, 2] > np.percentile(a[:, 2], 80)]
        axis = 1 if rot90 else 0
        off = float(top[:, axis].mean() - (c.y if rot90 else c.x))
        return 1.0 if off >= 0 else -1.0

    @staticmethod
    def _dup(obj, parent=None):
        """Copie d'une hiérarchie en partageant les maillages (instances légères pour Cycles)."""
        o2 = obj.copy()
        bpy.context.scene.collection.objects.link(o2)
        o2.parent = parent
        if parent is not None:
            o2.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        for ch in obj.children:
            AssetLibrary3D._dup(ch, o2)
        return o2

    def place_prop(self, role: str, rng, location, toward_road: float) -> tuple[object, str, float] | None:
        """Pose un élément de décor réel ; renvoie (racine, id, rayon d'emprise) ou None.

        `toward_road` : signe de la direction Y vers la chaussée depuis le trottoir (+1 ou -1).
        """
        cands = self.props.get(role)
        if not cands:
            return None
        e = cands[rng.integers(len(cands))]
        try:
            tpl, h_raw, arm, fresh = self._template(e)
        except Exception as ex:  # fichier illisible : on retombe sur le procédural
            print(f"  ! décor {e.id} : {type(ex).__name__}: {ex}"[:200])
            self.props[role] = [c for c in cands if c.id != e.id]
            return None
        if fresh:  # première pose : le gabarit lui-même devient l'instance
            root = tpl
            self._tpl[e.id] = (tpl, h_raw, arm, False)
        else:
            root = self._dup(tpl)
        a, b = PROP_HEIGHT.get(role, (0.5, 3.0))
        k = float(rng.uniform(0.92, 1.08))
        if not (a <= h_raw * k <= b):
            k = float(rng.uniform(a, b)) / max(h_raw, 1e-6)
        root.scale = (k, k, k)
        root.location = location
        mode = PROP_ALIGN.get(role, "along")
        if mode == "random":
            yaw = float(rng.uniform(0, 2 * math.pi))
        elif mode == "arm":  # crosse (+X du modèle normalisé, signe `arm`) vers la route (Y = toward_road)
            yaw = (math.pi / 2 if arm * toward_road > 0 else -math.pi / 2) + math.radians(rng.normal(0, 4))
        elif mode == "facing":
            yaw = math.pi / 2 * toward_road + (math.pi if rng.random() < 0.5 else 0) + math.radians(rng.normal(0, 8))
        else:
            yaw = (math.pi if rng.random() < 0.5 else 0.0) + math.radians(rng.normal(0, 3))
        root.rotation_euler[2] = yaw
        st = e.stats
        ext = Vector(st["hi"]) - Vector(st["lo"])
        # Emprise au sol (évitement des objets annotés) : tronc ou mât pour les éléments hauts
        radius = 0.4 if role in ("tree", "street_lamp", "sign") else 0.5 * k * max(ext.x, ext.y)
        return root, e.id, radius

    def _model_path(self, e: AssetEntry):
        """Version allégée (dataset-forge-assets lod) si elle existe, sinon l'original."""
        lod = e.stats.get("lod") if self.use_lod else None
        if lod and (self.catalog.root / lod).exists():
            return self.catalog.root / lod
        return self.catalog.abspath(e)

    def _present(self, entries: list[AssetEntry]) -> list[AssetEntry]:
        """Écarte les assets catalogués dont le fichier est absent (clone neuf : seul catalog.json est versionné)."""
        out = []
        for e in entries:
            if self.catalog.abspath(e).exists():
                out.append(e)
            elif e.id not in self.missing:
                self.missing.add(e.id)
        return out

    def has(self, cls: str) -> bool:
        return bool(self.models.get(cls))

    # ------------------------------------------------------------------
    def build(self, cls: str, rng, ctx: dict | None = None) -> tuple[Built, str]:
        e = self.models[cls][rng.integers(len(self.models[cls]))]
        objs = import_model(self._model_path(e))
        clamp_albedo(objs)
        if cls == "person" and self.vary_people:
            vary_appearance(objs, rng)
        root = bl.empty(cls)
        for o in objs:
            if o.parent is None:
                o.parent = root
        bpy.context.view_layer.update()
        st = e.stats
        if "lo" in st:
            lo, hi, rot90 = Vector(st["lo"]), Vector(st["hi"]), st.get("rot90", False)
        else:  # asset local non validé : on mesure maintenant
            from ..assets.validate import mesh_stats
            ms = mesh_stats(objs)
            lo, hi = Vector(ms["lo"]), Vector(ms["hi"])
            rot90 = (hi - lo).y > (hi - lo).x
        c = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
        for o in root.children:
            o.matrix_world = Matrix.Translation(-c) @ o.matrix_world
        ext = hi - lo
        length, height = max(ext.x, ext.y), ext.z
        axis, a, b = REAL_SIZE.get(cls, ("z", 1.0, 1.0))
        k = float(rng.uniform(a, b)) / max(length if axis == "x" else height, 1e-6)
        # Racine intermédiaire : orientation + échelle, puis la racine "classe" reçoit position/lacet
        inner = bl.empty(f"{cls}_norm")
        for o in list(root.children):
            o.parent = inner
            o.matrix_parent_inverse = Matrix.Identity(4)
        inner.parent = root
        inner.scale = (k, k, k)
        inner.rotation_euler[2] = (math.pi / 2 if rot90 else 0.0) + (math.pi if rng.random() < 0.5 else 0.0)
        self._recolor(objs, st.get("paint_materials", []), cls, rng)
        built = Built(root)
        if cls == "bicycle" and rng.random() < (ctx or {}).get("rider_probability", 0.6):
            rider = self._mount(root, inner, rng, {**(ctx or {}), "_entry": e})
            if rider is None:
                built.meta["rider_failed"] = True  # le moteur remplacera ce vélo par un vélo procédural
            else:
                built.extra.append(("person", rider))
        return built, e.id

    @staticmethod
    def _mount(root, inner, rng, ctx=None):
        """Cycliste sur un vrai modèle : repérage de la selle et du guidon dans le maillage.

        - avant / arrière : le guidon est LARGE (50-70 cm), la selle étroite (15-20 cm) ; en haut de chaque
          moitié, la plus large est l'avant (un panier, un porte-bagages ou une caisse ne trompent plus) ;
        - zones : selle au-dessus du tube de selle (5-32 % de longueur derrière le centre), guidon au-dessus de
          la fourche (10-42 % devant) ; porte-bagages et paniers, aux extrémités, sont ignorés.
        Si le guidon est vers -X, le vélo est retourné pour rouler vers +X (repère des cyclistes).
        """
        bpy.context.view_layer.update()
        pts = []
        for o in bl.meshes_under(root):
            n = len(o.data.vertices)
            if not n:
                continue
            co = np.empty(n * 3)
            o.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)[:: max(1, n // 6000)]
            mw = np.array(o.matrix_world)
            pts.append(co @ mw[:3, :3].T + mw[:3, 3])
        a = np.concatenate(pts)
        x0, x1 = np.percentile(a[:, 0], [1, 99])
        mid, L = (x0 + x1) / 2, max(x1 - x0, 1e-3)

        def zone(side, lo, hi):
            x = (a[:, 0] - mid) * side
            q = a[(x >= lo * L) & (x <= hi * L)]
            if len(q) < 10:
                return None
            return q[q[:, 2] >= np.percentile(q[:, 2], 92)]

        def width(q):
            return float(np.percentile(q[:, 1], 98) - np.percentile(q[:, 1], 2)) if q is not None and len(q) > 4 else 0.0

        # Sens : ne garder que le HAUT du vélo (> 82 % de la hauteur) -> seuls la selle et le guidon y sont ;
        # porte-bagages, paniers, garde-boue et caisses sont plus bas. Le guidon est le plus large des deux.
        zmax = float(np.percentile(a[:, 2], 99.5))
        top = a[a[:, 2] >= 0.82 * zmax]
        xt = top[:, 0] - mid
        wf, wr = width(top[xt > 0]), width(top[xt < 0])
        entry = (ctx or {}).get("_entry")
        front = 1 if wf >= wr else -1
        if entry is not None and entry.stats.get("front_flip"):  # correction manuelle après revue visuelle
            front = -front
        if front < 0:  # guidon vers -X : on retourne le vélo (rotation de 180° autour de l'origine)
            inner.rotation_euler[2] += math.pi
            bpy.context.view_layer.update()
            a = a * np.array([-1.0, -1.0, 1.0])
            mid = -mid
        sq, bq = zone(-1, 0.05, 0.32), zone(1, 0.10, 0.42)
        if sq is None or bq is None:
            return None
        xs, zs = float(sq[:, 0].mean()), float(sq[:, 2].max())
        xb, zb = float(bq[:, 0].mean()), float(bq[:, 2].max())
        saddle = Vector((xs, 0.0, zs - 0.03))
        bar = Vector((xb - 0.04, 0.0, zb - 0.02))
        bb = Vector((xs + 0.1 * L, 0.0, 0.17 * L))
        meta = {"saddle": saddle, "bar": bar, "bb": bb, "crank": 0.1 * L, "phase": float(rng.uniform(0, 2 * math.pi))}
        root["saddle"], root["bar"] = list(saddle), list(bar)  # propriétés : contrôle visuel (banc d'essai)
        rider_fn = (ctx or {}).get("rider_fn")
        # Un vélo réel ne reçoit qu'un vrai scan : le cycliste procédural ne s'adapte bien qu'au vélo procédural
        # (dont il connaît la géométrie exacte). Sans scan valide : None -> le moteur bascule sur un vélo procédural.
        return rider_fn(root, meta) if rider_fn else mount_rider(rng, root, saddle, bar, bb, 0.1 * L)

    @staticmethod
    def _recolor(objs, names: list[str], cls: str, rng):
        """Change la couleur de carrosserie (copie du matériau, l'original reste intact)."""
        if cls != "car" or not names or rng.random() < 0.15:
            return
        col = bl.pick(rng, CAR_PAINT)
        col = tuple(float(np.clip(x * rng.uniform(0.92, 1.08), 0, 1)) for x in col)
        done = {}
        for o in objs:
            for s in getattr(o, "material_slots", []):
                m = s.material
                if m is None or m.name not in names:
                    continue
                if m.name not in done:
                    nm = m.copy()
                    b = next((n for n in nm.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if b is not None and not b.inputs["Base Color"].is_linked:
                        b.inputs["Base Color"].default_value = (*col, 1.0)
                    done[m.name] = nm
                s.material = done[m.name]

    # ------------------------------------------------------------------
    def hdris(self, include_night: bool = False) -> list[AssetEntry]:
        if not self.catalog:
            return []
        return self._present(self.catalog.query("hdri", exclude_tags=() if include_night else ("night", "indoor")))

    def textures(self, role: str) -> list[AssetEntry]:
        return self._present(self.catalog.query("texture", role=role)) if self.catalog else []

    def texture_maps(self, e: AssetEntry) -> dict:
        d = self.catalog.abspath(e)
        maps = {}
        for key in ("albedo", "normal", "roughness"):
            f = next(iter(sorted(d.glob(f"{key}.*"))), None)
            if f is not None:
                maps[key] = str(f)
        maps["size_m"] = float(e.stats.get("size_m", 2.0))
        return maps


def _delete(objs):
    for o in objs:
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except (ReferenceError, RuntimeError):
            pass


def clamp_albedo(objs, max_value: float = 0.8):
    """Couleurs de base plafonnées à un albédo réaliste (~0,8 : peinture blanche, neige tassée).

    Certains modèles ont des couleurs unies à 0,95-1,0 : au soleil, après l'auto-exposition, ces
    surfaces saturent et « brillent » (pneus crème qui ressortent comme des néons). Matériaux copiés."""
    done = {}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if m is None or not m.use_nodes or m.name in done:
                if m is not None and m.name in done:
                    slot.material = done[m.name]
                continue
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            inp = b.inputs["Base Color"] if b is not None else None
            if inp is None or inp.is_linked or max(inp.default_value[:3]) <= max_value:
                continue
            nm = m.copy()
            nb = next(n for n in nm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            col = nb.inputs["Base Color"].default_value
            k = max_value / max(col[:3])
            nb.inputs["Base Color"].default_value = (col[0] * k, col[1] * k, col[2] * k, col[3])
            done[m.name] = nm
            slot.material = nm


def vary_appearance(objs, rng, value=(0.55, 1.45), contrast=(0.8, 1.3), hue=0.08):
    """Variation d'apparence d'un scan (vêtements, peau, cheveux) : luminosité, contraste, teinte.

    Avec une dizaine de scans seulement, le modèle risquerait d'apprendre ces personnes-là ; varier leur
    apparence à chaque image (en niveaux de gris : surtout la luminosité) multiplie les silhouettes vues.
    Les matériaux sont copiés : l'original reste intact pour les autres images."""
    v, c, h = float(rng.uniform(*value)), float(rng.uniform(*contrast)), float(rng.uniform(-hue, hue))
    done = {}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            m = slot.material
            if m is None or not m.use_nodes:
                continue
            if m.name not in done:
                nm = m.copy()
                nt = nm.node_tree
                b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if b is None:
                    continue
                inp = b.inputs["Base Color"]
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Hue"].default_value = 0.5 + h
                hsv.inputs["Value"].default_value = v
                bc = nt.nodes.new("ShaderNodeBrightContrast")
                bc.inputs["Contrast"].default_value = c - 1.0
                if inp.is_linked:
                    nt.links.new(inp.links[0].from_socket, hsv.inputs["Color"])
                else:
                    hsv.inputs["Color"].default_value = tuple(inp.default_value)
                nt.links.new(hsv.outputs["Color"], bc.inputs["Color"])
                nt.links.new(bc.outputs["Color"], inp)
                done[m.name] = nm
            slot.material = done[m.name]
