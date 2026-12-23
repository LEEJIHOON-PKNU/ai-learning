"""The steel-mill hall drawn in the SteelCrane clips, authored with plain USD (no Isaac Sim import, so any PC can check it).

Taken from the simulator (config.py, trajectories) and never changed here: the coil's radius and width, the three
obstacle boxes, the trolley point (x, y, BRIDGE_Z) and the coil centre in every frame. Each obstacle drawing fills its
box exactly and never leaves it. Everything else is set dressing outside the crane's working area; the pickup and
delivery stands are fitted just below the lowest coil position of the runs that are drawn.
The near-side columns and runway are left out, so they cannot hide the coil or its ropes.
"""
import math
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from config import BRIDGE_Z, COIL_LENGTH, COIL_RADIUS, HALL_X, OBSTACLES

BORE = 0.40          # radius of the hole through the coil (m)
ROPE_TOP = 13.60     # underside of the trolley, where the ropes become visible (m)
BLOCK_TOP = 2.00     # top of the hook block above the coil centre, along the ropes (m)
OBS = {o["id"]: o for o in OBSTACLES}
# Square cameras. Each keeps the trolley, ropes and coil in frame and unhidden for the whole transfer.
CAMERAS = {
    "hero": {"pos": (54.16, -6.64, 23.74), "at": (22.28, 11.78, 8.11), "fov": 36},   # along the hall: the coil comes towards the viewer
    "side": {"pos": (45.91, -35.19, 22.28), "at": (26.59, -1.73, 11.93), "fov": 34},   # across the hall: travel and sway read from left to right
    "whole": {"pos": (64.41, -33.51, 31.12), "at": (37.83, -6.94, 17.44), "fov": 34},  # the complete bridge stays in frame at all times
}


# ---------------------------------------------------------------- geometry
class Geo:
    """Triangles that share one material. UVs are in metres."""

    def __init__(self):
        self.p, self.n, self.t = [], [], []

    def add(self, p, n, t):
        p, n, t = (np.array(a, float).reshape(-1, 3, k) for a, k in ((p, 3), (n, 3), (t, 2)))
        g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        flip = (g * n.sum(1)).sum(1) < 0
        for a in (p, n, t):
            a[flip] = a[flip][:, ::-1]
        keep = np.linalg.norm(g, axis=1) > 1e-9
        self.p.append(p[keep]), self.n.append(n[keep]), self.t.append(t[keep])

    def quads(self, p, n, t):
        """Arrays shaped (quads, 4, components)."""
        k = [0, 1, 2, 0, 2, 3]
        self.add(*(np.asarray(a, float).reshape(-1, 4, m)[:, k] for a, m in ((p, 3), (n, 3), (t, 2))))

    def box(self, lo, hi, bevel=0.0):
        lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
        c, h, e = (lo + hi) / 2, (hi - lo) / 2, np.eye(3)
        b = min(bevel, 0.45 * h.min())
        at = lambda s, a: c + np.array(s) * (h - b * (1 - e[a]))
        p, n, t = [], [], []
        for a in range(3):
            i, j = (k for k in range(3) if k != a)
            for sa in (-1, 1):
                q = []
                for si, sj in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    s = [0, 0, 0]
                    s[a], s[i], s[j] = sa, si, sj
                    q.append(at(s, a))
                p.append(q), n.append([sa * e[a]] * 4), t.append([np.delete(v, a) for v in q])
            if b > 0:
                for si, sj in product((-1, 1), repeat=2):  # rounded edges parallel to axis a
                    s0, s1 = [0, 0, 0], [0, 0, 0]
                    s0[a], s0[i], s0[j] = -1, si, sj
                    s1[a], s1[i], s1[j] = 1, si, sj
                    q = [at(s0, i), at(s1, i), at(s1, j), at(s0, j)]
                    p.append(q), n.append([si * e[i]] * 2 + [sj * e[j]] * 2), t.append([np.delete(v, i) for v in q])
        self.quads(p, n, t)
        if b > 0:
            for s in product((-1, 1), repeat=3):
                q = [at(s, a) for a in range(3)]
                self.add([q], [[s[a] * e[a] for a in range(3)]], [[v[:2] for v in q]])

    def rect(self, x0, y0, x1, y1, z):
        """A flat marking on the floor."""
        q = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        self.quads([q], [[(0, 0, 1)] * 4], [[v[:2] for v in q]])

    def frame(self, x0, y0, x1, y1, w, z):
        """A painted outline of width w around the rectangle."""
        for r in ((x0 - w, y0 - w, x1 + w, y0), (x0 - w, y1, x1 + w, y1 + w), (x0 - w, y0, x0, y1), (x1, y0, x1 + w, y1)):
            self.rect(*r, z)

    def tube(self, a, b, r, seg=14, r2=None, caps=True):
        a, b, r2 = np.array(a, float), np.array(b, float), r if r2 is None else r2
        w = b - a
        ln = np.linalg.norm(w)
        w /= ln
        u = np.cross(w, (0, 0, 1.0) if abs(w[2]) < 0.9 else (1.0, 0, 0))
        u /= np.linalg.norm(u)
        th = np.linspace(0, 2 * math.pi, seg + 1)
        d = np.cos(th)[:, None] * u + np.sin(th)[:, None] * np.cross(w, u)
        lo, hi, n = a + r * d, b + r2 * d, d + w * (r - r2) / ln
        t0, t1 = np.stack([th * r, 0 * th], 1), np.stack([th * r, 0 * th + ln], 1)
        four = lambda x, y: np.stack([x[:-1], x[1:], y[1:], y[:-1]], 1)
        self.quads(four(lo, hi), four(n, n), four(t0, t1))
        for c, ring, s, rr in ((a, lo, -w, r), (b, hi, w, r2)) if caps else ():
            if rr > 1e-6:
                p = np.stack([np.repeat(c[None], seg, 0), ring[:-1], ring[1:]], 1)
                self.add(p, np.broadcast_to(s, p.shape), (p - c) @ np.stack([u, np.cross(w, u)], 1))

    def lathe(self, prof, centre=(0, 0, 0), axis=2, seg=96, smooth=40.0, planar=False):
        """Revolve (radius, height) points. Walk counter-clockwise in the (r, h) plane so that normals point outwards."""
        prof = np.array(prof, float)
        d = np.diff(prof, axis=0)
        n = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
        v = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1))])
        th, rmax = np.linspace(0, 2 * math.pi, seg + 1), prof[:, 0].max()
        order = {0: (2, 0, 1), 1: (0, 2, 1), 2: (0, 1, 2)}[axis]
        ring = lambda r, h: np.stack([r * np.cos(th), r * np.sin(th), np.full_like(th, h)], 1)[:, order]
        soft = lambda i, j: 0 <= j < len(n) and n[i] @ n[j] > math.cos(math.radians(smooth))
        four = lambda x, y: np.stack([x[:-1], x[1:], y[1:], y[:-1]], 1)
        for i in range(len(n)):
            n0 = n[i] + n[i - 1] if soft(i, i - 1) else n[i]
            n1 = n[i] + n[i + 1] if soft(i, i + 1) else n[i]
            a, b = ring(*prof[i]), ring(*prof[i + 1])
            if planar:
                keep = [k for k in range(3) if k != axis]
                ta, tb = a[:, keep] / (2 * rmax) + 0.5, b[:, keep] / (2 * rmax) + 0.5
            else:
                ta, tb = np.stack([th * rmax, 0 * th + v[i]], 1), np.stack([th * rmax, 0 * th + v[i + 1]], 1)
            unit = lambda q: ring(*(q / np.linalg.norm(q)))
            self.quads(four(a, b) + np.array(centre, float), four(unit(n0), unit(n1)), four(ta, tb))

    def wedge(self, poly, y0, y1, plane="xz"):
        """Extrude a convex polygon given in x-z along y (plane="xz") or in y-z along x (plane="yz")."""
        at = (lambda a, h, c: (a, h, c)) if plane == "xz" else (lambda a, h, c: (h, a, c))
        mid = np.mean(poly, 0)
        for (a0, c0), (a1, c1) in zip(poly, poly[1:] + poly[:1]):
            n = np.array([c1 - c0, a0 - a1], float)
            n *= np.sign(n @ (np.array([a0, c0]) - mid)) / np.linalg.norm(n)
            q = [at(a0, y0, c0), at(a1, y0, c1), at(a1, y1, c1), at(a0, y1, c0)]
            self.quads([q], [[at(n[0], 0, n[1])] * 4], [[(0, y0), (1, y0), (1, y1), (0, y1)]])
        for y, s in ((y0, -1), (y1, 1)):
            for k in range(1, len(poly) - 1):
                q = [poly[0], poly[k], poly[k + 1]]
                self.add([[at(a, y, c) for a, c in q]], [[at(0, s, 0)] * 3], [q])


# ---------------------------------------------------------------- procedural textures (nothing is downloaded)
def _noise(n, beta, seed):
    """Tileable 1/f noise in 0..1."""
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    f[0, 0] = 1
    a = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).standard_normal((n, n))) * f ** (-beta / 2)).real
    lo, hi = np.percentile(a, (0.5, 99.5))
    return np.clip((a - lo) / (hi - lo), 0, 1)


def _srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)


def make_textures(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    save = lambda name, a: Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(folder / f"{name}.png")
    big, fine, blot = _noise(1024, 2.9, 1), _noise(1024, 1.0, 2), _noise(1024, 3.2, 3)
    base = 0.082 + 0.026 * (big - 0.5) + 0.004 * (fine - 0.5) - 0.014 * np.clip((blot - 0.62) / 0.30, 0, 1)
    save("concrete", _srgb(base[..., None] * np.array([0.92, 0.98, 1.08])))
    save("concrete_rough", 0.36 + 0.28 * big + 0.03 * (fine - 0.5) + 0.12 * np.clip((blot - 0.6) / 0.3, 0, 1))
    wear = 1 - 0.16 * _noise(512, 1.8, 5) - 0.18 * np.clip((_noise(512, 2.6, 6) - 0.7) / 0.3, 0, 1)
    for name, c in {"yellow": (1.0, 0.50, 0.010), "blue": (0.020, 0.135, 0.52), "red": (0.40, 0.060, 0.022)}.items():
        save(name, _srgb(wear[..., None] * np.array(c)))
    y, x = np.mgrid[0:512, 0:512] / 512.0
    stripe = ((x + y) * 2 % 1.0 < 0.5)[..., None]
    save("hazard", _srgb(np.where(stripe, np.array([0.95, 0.50, 0.01]), 0.012) * wear[..., None]))
    n = 1024
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    turn = np.hypot(x, y) * COIL_RADIUS / 0.0135 - np.arctan2(y, x) / (2 * math.pi)  # one spiral, sheet after sheet
    lap, inside = np.floor(turn).astype(int), turn % 1.0
    tone = np.random.default_rng(7).uniform(0.55, 0.88, lap.max() + 2)[lap + 1] * (1 - 0.55 * (inside < 0.22))
    save("coil_side", _srgb(tone[..., None] * np.array([0.95, 0.98, 1.04])))
    streak = np.repeat(_noise(1024, 1.6, 9).mean(1)[:, None], 1024, 1)
    streak = (streak - streak.min()) / np.ptp(streak) + 0.25 * (_noise(1024, 1.4, 10) - 0.5)
    save("coil_barrel", _srgb((0.70 + 0.18 * streak)[..., None] * np.array([0.96, 0.99, 1.04])))
    # glowing steel: dark scale on the strip, and laps that cool from the inside out on the coiler
    save("scale", np.clip(1.0 - 0.75 * np.clip((_noise(512, 1.9, 11) - 0.52) / 0.35, 0, 1) - 0.12 * _noise(512, 1.0, 12), 0.08, 1))
    save("laps", np.repeat(np.repeat(np.random.default_rng(13).uniform(0.15, 1.0, 64), 8)[:, None], 64, 1))


# name: (colour or texture, roughness or texture, metallic, emission, metres per texture tile[, emission pattern])
MATERIALS = {
    "floor": ("concrete", "concrete_rough", 0.0, None, 9.0),
    "joint": ((0.018, 0.020, 0.024), 0.9, 0.0, None, 1),
    "marking": ((0.62, 0.36, 0.02), 0.55, 0.0, None, 1),
    "hazard": ("hazard", 0.5, 0.0, None, 1.0),
    "cladding": ((0.034, 0.050, 0.070), 0.55, 0.25, None, 1),
    "wainscot": ((0.075, 0.082, 0.092), 0.85, 0.0, None, 1),
    "window": ((0.02, 0.03, 0.04), 0.3, 0.0, (0.030, 0.048, 0.072), 1),
    "dark": ((0.020, 0.023, 0.028), 0.45, 0.5, None, 1),
    "structure": ((0.090, 0.120, 0.155), 0.48, 0.2, None, 1),
    "rail": ((0.50, 0.51, 0.53), 0.32, 1.0, None, 1),
    "yellow": ("yellow", 0.38, 0.0, None, 4.0),
    "graphite": ((0.045, 0.052, 0.064), 0.42, 0.4, None, 1),
    "rope": ((0.80, 0.82, 0.85), 0.45, 0.0, None, 1),
    "hook": ((0.72, 0.060, 0.010), 0.36, 0.0, None, 1),
    "coil_side": ("coil_side", 0.42, 0.30, None, 1.0),
    "coil_barrel": ("coil_barrel", 0.30, 0.55, None, 2.4),
    "strap": ((0.012, 0.030, 0.075), 0.4, 0.4, None, 1),
    "stock": ((0.045, 0.056, 0.074), 0.45, 0.5, None, 1),
    "stock_side": ((0.070, 0.080, 0.098), 0.60, 0.4, None, 1),
    "concrete": ((0.16, 0.165, 0.175), 0.85, 0.0, None, 1),
    "red": ("red", 0.50, 0.1, None, 3.0),
    "shell": ((0.055, 0.050, 0.050), 0.52, 0.6, None, 1),
    "electrode": ((0.022, 0.022, 0.025), 0.55, 0.1, None, 1),
    "copper": ((0.70, 0.29, 0.13), 0.36, 1.0, None, 1),
    "molten": ((0.10, 0.02, 0.0), 0.5, 0.0, (1.00, 0.170, 0.012), 1),
    "hot": ((0.10, 0.02, 0.0), 0.5, 0.0, (0.60, 0.070, 0.0035), 1.6, "scale"),
    "ember": ((0.06, 0.01, 0.0), 0.5, 0.0, (0.34, 0.028, 0.0012), 0.62, "laps"),
    "blue": ("blue", 0.36, 0.0, None, 4.0),
    "roll": ((0.62, 0.64, 0.67), 0.20, 1.0, None, 1),
    "amber": ((0.30, 0.135, 0.010), 0.55, 0.0, None, 1),
    "pickup": ((0.015, 0.22, 0.52), 0.40, 0.0, None, 1),
    "pickup_glow": ((0.01, 0.1, 0.2), 0.4, 0.0, (0.020, 0.26, 0.60), 1),
    "goal": ((0.012, 0.36, 0.100), 0.40, 0.0, None, 1),
    "goal_glow": ((0.01, 0.2, 0.05), 0.4, 0.0, (0.020, 0.55, 0.13), 1),
    "rubber": ((0.020, 0.020, 0.022), 0.8, 0.0, None, 1),
}


class Parts(dict):
    """Geometry of one object, sorted by material."""

    def __missing__(self, name):
        assert name in MATERIALS, name
        self[name] = Geo()
        return self[name]


# ---------------------------------------------------------------- the scene
class CraneScene:
    def __init__(self, stage, scenario: dict, runs: list, textures: Path):
        """runs: one list of frames per controller; used only to fit the stands under the coil."""
        self.stage, self.textures = stage, Path(textures)
        self.lights, self.glow, self.mats = [], [], {}
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        make_textures(self.textures)
        self._hall()
        self._furnace(OBS["eaf_furnace"])
        self._mill(OBS["rolling_mill"])
        self._rack(OBS["coil_rack"])
        self.stand_top = {}
        for name, xyz in (("pickup", scenario["start_xyz"]), ("goal", scenario["goal_xyz"])):
            self._stand(name, xyz, runs)
        self._crane()
        self._lights()
        self.set_gain(1.0)
        self.check_obstacles()

    # --- USD plumbing
    def _material(self, name):
        if name in self.mats:
            return self.mats[name]
        stage, (colour, rough, metal, emit, _, *pattern) = self.stage, MATERIALS[name]
        path = f"/World/Looks/{name}"
        mat, sh = UsdShade.Material.Define(stage, path), UsdShade.Shader.Define(stage, f"{path}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")

        def texture(slot, file, space):
            st = UsdShade.Shader.Define(stage, f"{path}/st")
            st.CreateIdAttr("UsdPrimvarReader_float2")
            st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            tx = UsdShade.Shader.Define(stage, f"{path}/{slot}")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set((self.textures / f"{file}.png").as_posix())
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
            for wrap in ("wrapS", "wrapT"):
                tx.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set("repeat")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            return tx

        diffuse, roughness = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f), sh.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        if isinstance(colour, str):
            diffuse.ConnectToSource(texture("Colour", colour, "sRGB").ConnectableAPI(), "rgb")
        else:
            diffuse.Set(Gf.Vec3f(*colour))
        if isinstance(rough, str):
            roughness.ConnectToSource(texture("Roughness", rough, "raw").ConnectableAPI(), "r")
        else:
            roughness.Set(float(rough))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
        if emit:
            e = sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
            if pattern:  # a grey texture multiplied by the glow colour
                tx = texture("Emission", pattern[0], "raw")
                e.ConnectToSource(tx.ConnectableAPI(), "rgb")
                e = tx.CreateInput("scale", Sdf.ValueTypeNames.Float4)
            self.glow.append((e, emit))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.mats[name] = mat
        return mat

    def _write(self, path, parts):
        for name, g in parts.items():
            p, n, t = (np.concatenate(a).reshape(-1, k).astype(np.float32) for a, k in ((g.p, 3), (g.n, 3), (g.t, 2)))
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            mesh = UsdGeom.Mesh.Define(self.stage, f"{path}/{name}")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(p) // 3, 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(p), dtype=np.int32)))
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray.FromNumpy((t / MATERIALS[name][4]).astype(np.float32)))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p.min(0))), Gf.Vec3f(*map(float, p.max(0)))]))
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._material(name))

    # --- the hall: far side and left end only, so nothing stands between the camera and the crane
    def _hall(self):
        g = Parts()
        x0, x1, y1, top = -4.0, 84.0, 27.5, 32.0
        g["floor"].rect(x0, -60.0, x1, y1, 0.0)
        for x in np.arange(0.0, x1, 6.0):
            g["joint"].rect(x - 0.015, -60.0, x + 0.015, y1, 0.003)
        for y in np.arange(-54.0, y1, 6.0):
            g["joint"].rect(x0, y - 0.015, x1, y + 0.015, 0.003)
        for y in (1.5, 20.5):
            g["marking"].rect(-1.0, y - 0.08, 37.0, y + 0.08, 0.006)
        for o in OBSTACLES:  # painted keep-out band around the simulator's footprint
            g["hazard"].frame(o["x_min"], o["y_min"], o["x_max"], o["y_max"], 0.35, 0.009)
        # far wall and left end wall: ribbed cladding on a concrete base, with window bands
        for a0, a1, put in ((x0, x1, lambda a, d, z: (a, y1 - d, z)), (-60.0, y1, lambda a, d, z: (x0 + d, a, z))):
            q = [(a0, 0, 0), (a1, 0, 0), (a1, 0, 3.0), (a0, 0, 3.0)]
            face = np.array(put(0, 1, 0), float) - np.array(put(0, 0, 0), float)
            g["wainscot"].quads([[put(a, 0.12, z) for a, _, z in q]], [[face] * 4], [[(a, z) for a, _, z in q]])
            g["wainscot"].box(put(a0, -0.3, 2.85), put(a1, 0.14, 3.02))  # ledge that closes the gap below the cladding
            for z0, z1 in ((3.0, 9.4), (11.9, 17.4), (19.6, top)):
                for a in np.arange(a0, a1 - 0.01, 1.0):
                    pts = [(a, 0), (a + 0.34, 0), (a + 0.42, 0.09), (a + 0.92, 0.09), (a + 1.0, 0)]
                    for (u0, d0), (u1, d1) in zip(pts, pts[1:]):
                        e = np.array(put(u1, d1, 0), float) - np.array(put(u0, d0, 0), float)
                        nn = np.cross(e, (0, 0, 1.0))
                        nn *= np.sign(nn @ face) / np.linalg.norm(nn)
                        g["cladding"].quads([[put(u0, d0, z0), put(u1, d1, z0), put(u1, d1, z1), put(u0, d0, z1)]], [[nn] * 4],
                                            [[(u0, z0), (u1, z0), (u1, z1), (u0, z1)]])
            for z0, z1 in ((9.4, 11.9), (17.4, 19.6)):
                g["window"].quads([[put(a0, 0.02, z0), put(a1, 0.02, z0), put(a1, 0.02, z1), put(a0, 0.02, z1)]], [[face] * 4],
                                  [[(a0, z0), (a1, z0), (a1, z1), (a0, z1)]])
                for z in (z0, (z0 + z1) / 2, z1):
                    g["dark"].box(put(a0, 0.0, z - 0.05), put(a1, 0.10, z + 0.05))
                for a in np.arange(a0, a1, 1.5):
                    g["dark"].box(put(a - 0.035, 0.0, z0), put(a + 0.035, 0.10, z1))
            for a in np.arange(math.ceil(a0 / 9) * 9, a1, 9.0):
                g["structure"].box(put(a - 0.22, 0.1, 0), put(a + 0.22, 0.55, top), 0.02)
        # roller door in the left end wall
        g["dark"].box((x0 + 0.1, 7.6, 0), (x0 + 0.35, 14.4, 7.2))
        for z in np.arange(0.4, 7.1, 0.4):
            g["graphite"].box((x0 + 0.3, 7.8, z - 0.15), (x0 + 0.42, 14.2, z + 0.15), 0.05)
        for y in (7.35, 14.45):
            g["hazard"].box((x0 + 0.1, y, 0), (x0 + 0.5, y + 0.25, 7.5), 0.02)
        g["hazard"].box((x0 + 0.1, 7.35, 7.25), (x0 + 0.5, 14.7, 7.5), 0.02)
        # far-side columns and runway, standing behind the crane's reach
        for x in np.arange(0.0, 37.0, 9.0):
            g["structure"].box((x - 0.30, 21.15, 0.0), (x + 0.30, 21.21, 12.3))
            g["structure"].box((x - 0.30, 21.69, 0.0), (x + 0.30, 21.75, 12.3))
            g["structure"].box((x - 0.03, 21.2, 0.0), (x + 0.03, 21.7, 12.3))
            g["concrete"].box((x - 0.55, 20.9, 0.0), (x + 0.55, 22.0, 0.45), 0.04)
            g["structure"].box((x - 0.40, 21.05, 11.9), (x + 0.40, 21.85, 12.3), 0.03)
            g["hazard"].box((x - 0.32, 21.13, 0.45), (x + 0.32, 21.77, 1.75))
        g["structure"].box((-3.4, 21.15, 12.3), (38.5, 21.75, 12.38))
        g["structure"].box((-3.4, 21.42, 12.38), (38.5, 21.48, 13.34))
        g["structure"].box((-3.4, 21.15, 13.34), (38.5, 21.75, 13.42))
        for x in np.arange(-3.0, 38.6, 1.5):
            g["structure"].box((x - 0.02, 21.18, 12.38), (x + 0.02, 21.72, 13.34))
        g["rail"].box((-3.4, 21.41, 13.42), (38.5, 21.49, 13.54), 0.015)
        # finished coils stored in the aisle behind the columns, where the crane cannot reach
        for x in (3.2, 5.6, 21.2, 23.6, 30.2, 32.6):
            self._coil(g, (x, 24.6, COIL_RADIUS + 0.18), "stock", "stock_side")
            for s in (-1, 1):
                g["dark"].wedge([(x + s * 0.35, 0.0), (x + s * 1.05, 0.0), (x + s * 1.05, 0.5), (x + s * 0.55, 0.14)], 24.0, 25.2)
        for x in (4.4, 22.4, 31.4):
            self._coil(g, (x, 24.6, COIL_RADIUS + 0.18 + 1.74), "stock", "stock_side")
        self._write("/World/Hall", g)

    def _coil(self, g, centre, barrel="coil_barrel", side="coil_side", seg=128):
        """A steel coil with its hole: exactly COIL_RADIUS by COIL_LENGTH, axis along y."""
        r, w, b = COIL_RADIUS, COIL_LENGTH / 2, 0.025
        g[barrel].lathe([(r - b, -w), (r, -w + b), (r, w - b), (r - b, w)], centre, 1, seg)
        for s in (-1, 1):
            rim = [(r - b, s * w), (BORE + 0.02, s * w)]
            g[side].lathe(rim if s > 0 else rim[::-1], centre, 1, seg, planar=True)
        g["dark"].lathe([(BORE + 0.02, w), (BORE, w - 0.02), (BORE, -w + 0.02), (BORE + 0.02, -w)], centre, 1, seg)

    # --- obstacles: each drawing fills its simulator box
    def _furnace(self, o):
        """Electric arc furnace: ribbed shell, domed roof, three electrodes on arms, slag door and a ladle."""
        g = Parts()
        x0, x1, y0, y1, zt = (o[k] for k in ("x_min", "x_max", "y_min", "y_max", "z_top"))
        cx, cy, r = (x0 + x1) / 2, y0 + 3.35, 2.50
        g["concrete"].box((x0, y0, 0), (x1, y1, 0.95), 0.05)
        c = (cx, cy, 0)
        g["shell"].lathe([(1.5, 0.95), (2.1, 1.35), (2.42, 1.9), (r, 2.45), (r + 0.16, 2.45), (r + 0.16, 2.62), (r - 0.08, 2.62)], c)
        g["red"].lathe([(r - 0.10, 2.62), (r - 0.10, 4.42)], c)
        for a in np.arange(0, 2 * math.pi, 2 * math.pi / 44):
            px, py = cx + (r - 0.10) * math.cos(a), cy + (r - 0.10) * math.sin(a)
            g["red"].tube((px, py, 2.64), (px, py, 4.40), 0.135, 10, caps=False)
        g["shell"].lathe([(r - 0.1, 4.40), (r + 0.16, 4.40), (r + 0.16, 4.56), (r - 0.30, 4.56)], c)
        g["molten"].lathe([(r - 0.12, 4.55), (r - 0.12, 4.70)], c)  # light escaping between shell and roof
        dome = [(r + 0.02 - 1.62 * (1 - math.cos(a)), 4.86 + 0.80 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 9)]
        g["shell"].lathe([(r - 0.2, 4.69), (r + 0.10, 4.69), (r + 0.14, 4.78), (r + 0.02, 4.86), *dome[1:], (0.0, 5.66)], c)
        for a in np.arange(0.13, 2 * math.pi, 2 * math.pi / 16):
            for (ra, za), (rb, zb) in zip(dome, dome[1:]):
                g["red"].tube((cx + ra * math.cos(a), cy + ra * math.sin(a), za + 0.03), (cx + rb * math.cos(a), cy + rb * math.sin(a), zb + 0.03), 0.055, 8)
        g["molten"].lathe([(0.98, 5.665), (0.0, 5.67)], c)
        g["concrete"].lathe([(1.0, 5.60), (1.0, 5.80), (0.86, 5.80), (0.86, 5.62)], c)
        for k, a in enumerate((math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6)):
            ex, ey = cx + 0.52 * math.cos(a), cy + 0.52 * math.sin(a)
            for name, za, zb in (("molten", 5.60, 5.86), ("hot", 5.86, 6.10), ("ember", 6.10, 6.32), ("electrode", 6.32, zt)):
                g[name].tube((ex, ey, za), (ex, ey, zb), 0.23, 28)
            zc, mx = 6.72, (cx, cx - 0.95, cx + 0.95)[k]  # clamp, copper arm and lifting mast
            g["graphite"].box((ex - 0.36, ey - 0.36, zc - 0.17), (ex + 0.36, ey + 0.36, zc + 0.17), 0.05)
            g["copper"].tube((ex, ey + 0.3, zc), (mx, y1 - 0.75, zc), 0.13, 16)
            g["graphite"].box((mx - 0.26, y1 - 1.05, 0.95), (mx + 0.26, y1 - 0.50, zc + 0.35), 0.05)
            g["rail"].tube((mx, y1 - 0.30, 0.95), (mx, y1 - 0.30, zc + 0.1), 0.09, 16)
        g["structure"].box((cx - 1.7, y1 - 0.45, 0.95), (cx + 1.7, y1, 3.2), 0.04)
        g["shell"].tube((cx - 1.45, cy + 0.9, 5.2), (cx - 1.45, cy + 0.9, 6.45), 0.42, 28)  # off-gas duct
        g["shell"].tube((cx - 1.45, cy + 0.9, 6.42), (cx - 1.45, y1 - 0.02, 6.42), 0.42, 28)
        a = -math.pi / 4  # slag door, facing the open corner
        for name, ra, rb, hw, za, zb in (("shell", 2.2, 2.86, 0.62, 2.55, 3.72), ("molten", 2.4, 2.87, 0.40, 2.74, 3.50)):
            d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            q = [np.array([cx, cy]) + d * u + s * v for u, v in ((ra, -hw), (rb, -hw), (rb, hw), (ra, hw))]
            quad = [[(*q[i], za), (*q[j], za), (*q[j], zb), (*q[i], zb)] for i, j in ((0, 1), (1, 2), (2, 3))]
            quad.append([(*q[i], zb) for i in range(4)])
            nn = [[(*(-s), 0)] * 4, [(*d, 0)] * 4, [(*s, 0)] * 4, [(0, 0, 1)] * 4]
            g[name].quads(quad, nn, [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 4)
        lx, ly = x1 - 0.72, y0 + 0.72  # small ladle on the corner of the platform
        g["shell"].lathe([(0.44, 0.95), (0.62, 2.0), (0.66, 2.0), (0.66, 2.1), (0.52, 2.1), (0.50, 1.9)], (lx, ly, 0), seg=48)
        g["molten"].lathe([(0.52, 1.98), (0.0, 1.985)], (lx, ly, 0), seg=48)
        self._railing(g, [(x0 + 0.06, y0 + 0.06), (x1 - 1.6, y0 + 0.06)], 0.95)
        self._railing(g, [(x1 - 0.06, y0 + 1.6), (x1 - 0.06, y1 - 0.06)], 0.95)
        self._write("/World/Obstacles/eaf_furnace", g)

    def _railing(self, g, line, z, h=1.0):
        a, b = np.array(line[0], float), np.array(line[1], float)
        n = max(1, round(np.linalg.norm(b - a) / 1.2))
        for k in range(n + 1):
            p = a + (b - a) * k / n
            g["yellow"].tube((*p, z), (*p, z + h), 0.028, 8)
        for zz in (z + 0.52 * h, z + h):
            g["yellow"].tube((*a, zz), (*b, zz), 0.028, 8)

    def _mill(self, o):
        """Hot strip mill: two four-high stands, glowing strip on a roller table, and a coiler at the near end."""
        g = Parts()
        x0, x1, y0, y1, zt = (o[k] for k in ("x_min", "x_max", "y_min", "y_max", "z_top"))
        g["concrete"].box((x0, y0, 0), (x1, y1, 0.45), 0.04)
        cx, zp = (x0 + x1) / 2, 2.35  # centre line and height of the strip
        for ys in (y0 + 3.75, y0 + 6.95):
            for xa in (cx - 2.35, cx + 1.60):  # housings: heavy window frames
                xb = xa + 0.75
                for ya, yb in ((ys - 1.15, ys - 0.52), (ys + 0.52, ys + 1.15)):
                    g["blue"].box((xa, ya, 0.45), (xb, yb, 5.35), 0.07)
                g["blue"].box((xa, ys - 1.15, 0.45), (xb, ys + 1.15, 0.85), 0.06)
                g["blue"].box((xa, ys - 1.15, 4.62), (xb, ys + 1.15, 5.45), 0.09)
                for zc, hz in ((1.22, 0.36), (zp - 0.27, 0.22), (zp + 0.27, 0.22), (3.48, 0.40)):  # bearing chocks
                    g["graphite"].box((xa + 0.06, ys - 0.48, zc - hz), (xb + (0.10 if xa > cx else -0.06), ys + 0.48, zc + hz), 0.04)
                    if xa > cx:
                        g["rail"].tube((xb + 0.08, ys, zc), (xb + 0.16, ys, zc), 0.17, 20)
                g["rail"].tube((xa + 0.375, ys, 3.85), (xa + 0.375, ys, 4.70), 0.22, 24)
                g["graphite"].tube((xa + 0.375, ys, 5.42), (xa + 0.375, ys, 5.90), 0.40, 32)
                g["rail"].tube((xa + 0.375, ys, 5.88), (xa + 0.375, ys, zt), 0.19, 24)
            g["blue"].box((cx - 2.3, ys - 0.34, 5.35), (cx + 2.3, ys + 0.34, 5.72), 0.05)
            for zc, rr in ((zp - 0.27, 0.25), (zp + 0.27, 0.25), (zp - 0.27 - 0.88, 0.61), (zp + 0.27 + 0.88, 0.61)):  # rolls
                g["roll"].lathe([(0, -1.52), (rr - 0.03, -1.52), (rr, -1.49), (rr, 1.49), (rr - 0.03, 1.52), (0, 1.52)], (cx, ys, zc), 0, 72)
        yc, rc = y0 + 1.12, 0.95  # coiler
        g["hot"].box((cx - 1.0, y0 + 2.2, zp - 0.02), (cx + 1.0, y1 - 0.1, zp + 0.02))
        g["hot"].wedge([(yc + 0.1, 1.55 + rc - 0.02), (y0 + 2.25, zp - 0.02), (y0 + 2.25, zp + 0.02), (yc + 0.1, 1.55 + rc + 0.02)], cx - 1.0, cx + 1.0, "yz")
        g["hot"].lathe([(rc, -1.0), (rc, 1.0)], (cx, yc, 1.55), 0, 96)
        for s in (-1, 1):
            rim = [(rc, s * 1.0), (0.36, s * 1.0)]
            g["ember"].lathe(rim if s > 0 else rim[::-1], (cx, yc, 1.55), 0, 96)
        g["roll"].tube((cx - 1.7, yc, 1.55), (cx + 1.35, yc, 1.55), 0.34, 40)
        g["blue"].box((cx - 2.35, yc - 0.70, 0.45), (cx - 1.45, yc + 0.80, 2.55), 0.08)
        for ya, yb in ((y0 + 2.25, y0 + 2.6), (y0 + 4.95, y0 + 5.75), (y0 + 8.12, y1 - 0.05)):  # roller table between the stands
            for y in np.arange(ya + 0.12, yb, 0.30):
                g["roll"].tube((cx - 1.2, y, zp - 0.16), (cx + 1.2, y, zp - 0.16), 0.12, 20)
            for s in (-1, 1) if yb - ya > 0.5 else ():
                g["graphite"].box((cx + s * 1.22, ya, 0.45), (cx + s * 1.38, yb, zp + 0.05), 0.02)
        g["graphite"].box((x0, y0 + 2.6, 0.45), (x0 + 0.55, y1, 3.1), 0.06)  # drives on the far side
        g["structure"].box((x1 - 0.72, y0 + 2.4, 1.18), (x1, y1, 1.26))
        for y in np.arange(y0 + 2.5, y1, 1.95):
            g["structure"].box((x1 - 0.66, y - 0.05, 0.45), (x1 - 0.56, y + 0.05, 1.18))
            g["structure"].box((x1 - 0.12, y - 0.05, 0.45), (x1 - 0.02, y + 0.05, 1.18))
        self._railing(g, [(x1 - 0.05, y0 + 2.45), (x1 - 0.05, y1 - 0.05)], 1.26)
        self._write("/World/Obstacles/rolling_mill", g)

    def _rack(self, o):
        """Two-level buffer rack filled with coils of the same size as the load."""
        g = Parts()
        x0, x1, y0, y1, zt = (o[k] for k in ("x_min", "x_max", "y_min", "y_max", "z_top"))
        xs, ys = (x0 + 0.12, (x0 + x1) / 2, x1 - 0.12), np.linspace(y0 + 0.12, y1 - 0.12, 4)
        for x, y in product(xs, ys):
            g["dark"].box((x - 0.12, y - 0.12, 0), (x + 0.12, y + 0.12, zt), 0.015)
        for z in (0.34, 2.94, zt - 0.10):
            for y in ys:
                g["amber"].box((x0, y - 0.09, z - 0.10), (x1, y + 0.09, z + 0.10), 0.015)
            for x in xs:
                g["amber"].box((x - 0.07, y0, z - 0.08), (x + 0.07, y1, z + 0.08), 0.015)
        w = (x1 - x0) / 2
        for k, (xa, ya) in product((0, 1), product((x0 + w / 2 + 0.03, x1 - w / 2 - 0.03), (ys[:-1] + ys[1:]) / 2)):
            z = (0.44, 3.04)[k]
            if zt - z > 2 * COIL_RADIUS + 0.1:
                self._coil(g, (xa, ya, z + COIL_RADIUS + 0.06), "stock", "stock_side", seg=72)
                for s in (-1, 1):
                    g["dark"].wedge([(xa + s * 0.30, z), (xa + s * 0.95, z), (xa + s * 0.95, z + 0.38), (xa + s * 0.55, z + 0.10)], ya - 0.6, ya + 0.6)
        self._write("/World/Obstacles/coil_rack", g)

    def _stand(self, name, xyz, runs):
        """Transfer car under the pickup or delivery point. Its top stays just below the lowest coil that comes near it."""
        g, (x, y) = Parts(), xyz[:2]
        near = [f["pz"] for frames in runs for f in frames if abs(f["px"] - x) < 2.6 and abs(f["py"] - y) < 2.4]
        top = min(near + [xyz[2]]) - COIL_RADIUS - 0.05
        self.stand_top[name] = round(top, 3)
        glow = f"{name}_glow"
        g[name].frame(x - 1.75, y - 1.75, x + 1.75, y + 1.75, 0.22, 0.009)
        for s in (-1, 1):
            g["rail"].box((x - 2.6, y + s * 0.85 - 0.04, 0), (x + 2.6, y + s * 0.85 + 0.04, 0.10))
            for u in (-1, 1):
                g["graphite"].tube((x + u * 0.85, y + s * 0.85 - 0.09, 0.33), (x + u * 0.85, y + s * 0.85 + 0.09, 0.33), 0.23, 28)
                g["roll"].tube((x + u * 0.62, y + s * 0.55, 0.7), (x + u * 0.62, y + s * 0.55, top - 0.25), 0.13, 24)
        g[name].box((x - 1.25, y - 1.05, 0.36), (x + 1.25, y + 1.05, 0.82), 0.05)
        g[name].box((x - 1.20, y - 1.00, top - 0.34), (x + 1.20, y + 1.00, top - 0.06), 0.04)
        g[glow].box((x - 1.215, y - 1.015, top - 0.24), (x + 1.215, y + 1.015, top - 0.16))
        g["rubber"].box((x - 1.05, y - 0.85, top - 0.07), (x + 1.05, y + 0.85, top), 0.02)
        self._write(f"/World/Stands/{name}", g)

    # --- moving parts
    def _crane(self):
        st = self.stage
        self._bridge_t = UsdGeom.Xform.Define(st, "/World/Bridge").AddTranslateOp()
        self._trolley_t = UsdGeom.Xform.Define(st, "/World/Trolley").AddTranslateOp()
        self._load_t = UsdGeom.Xform.Define(st, "/World/Load").AddTransformOp()
        g = Parts()  # double box girder on two end trucks; x = 0 is the trolley point
        y0, y1, zb, zt = 0.35, 21.95, BRIDGE_Z + 0.10, BRIDGE_Z + 1.35
        for s in (-1, 1):
            g["yellow"].box((s * 0.78, y0 + 0.9, zb), (s * 1.34, y1 - 0.9, zt), 0.04)
            for ya, yb in ((y0, y0 + 0.9), (y1 - 0.9, y1)):
                g["hazard"].box((s * 0.78, ya, zb), (s * 1.34, yb, zt), 0.04)
            g["yellow"].box((s * 0.72, y0, zt), (s * 1.40, y1, zt + 0.05))
            g["yellow"].box((s * 0.72, y0, zb - 0.05), (s * 1.40, y1, zb))
            g["rail"].box((s * 1.02, y0 + 0.4, zt + 0.05), (s * 1.10, y1 - 0.4, zt + 0.15), 0.015)
        for y in (0.65, 21.45):
            g["graphite"].box((-2.45, y - 0.24, 13.68), (2.45, y + 0.24, 14.22), 0.05)
            for s in (-1, 1):
                g["rail"].tube((s * 1.85, y - 0.13, 13.82), (s * 1.85, y + 0.13, 13.82), 0.28, 36)
                g["hazard"].box((s * 2.45, y - 0.26, 13.66), (s * 2.52, y + 0.26, 14.24), 0.02)
        g["graphite"].box((-2.05, y0 + 0.5, zt - 0.02), (-1.42, y1 - 0.5, zt + 0.05))  # service walkway
        self._railing(g, [(-2.02, y0 + 0.5), (-2.02, y1 - 0.5)], zt + 0.05)
        self._write("/World/Bridge", g)
        g = Parts()  # hoist trolley
        zr = zt + 0.15
        g["graphite"].box((-1.35, -1.15, zr + 0.12), (1.35, 1.15, zr + 0.36), 0.05)
        for s, u in product((-1, 1), repeat=2):
            g["rail"].tube((s * 0.98, u * 0.85, zr + 0.16), (s * 1.14, u * 0.85, zr + 0.16), 0.16, 28)
        g["roll"].lathe([(0, -0.8), (0.40, -0.8), (0.40, -0.74), (0.34, -0.72), (0.34, 0.72), (0.40, 0.74), (0.40, 0.8), (0, 0.8)], (0, 0, zr + 0.80), 0, 64)
        for x in (-0.95, 0.83):
            g["hook"].box((x, -0.42, zr + 0.36), (x + 0.12, 0.42, zr + 1.05), 0.03)
        g["hook"].tube((0.15, 0.78, zr + 0.62), (1.15, 0.78, zr + 0.62), 0.24, 32)
        g["graphite"].box((0.55, -1.0, zr + 0.36), (1.2, -0.5, zr + 0.95), 0.04)
        g["graphite"].box((-0.55, -0.62, ROPE_TOP), (0.55, 0.62, zr + 0.12), 0.06)
        for s in (-1, 1):
            g["hazard"].box((s * 0.55, -0.60, ROPE_TOP + 0.02), (s * 0.56, 0.60, ROPE_TOP + 0.30))
            g["hazard"].box((-0.53, s * 0.62, ROPE_TOP + 0.02), (0.53, s * 0.63, ROPE_TOP + 0.30))
        self._write("/World/Trolley", g)
        g = Parts()  # coil, C-hook and hook block; origin at the coil centre, z along the ropes
        self._coil(g, (0, 0, 0))
        for y in (-0.40, 0.40):
            r = COIL_RADIUS + 0.004
            g["strap"].lathe([(r - 0.01, y - 0.05), (r, y - 0.05), (r, y + 0.05), (r - 0.01, y + 0.05)], (0, 0, 0), 1, 128)
        g["hook"].box((-0.15, -0.93, 0.13), (0.15, 1.36, 0.36), 0.05)
        g["hook"].box((-0.17, 0.98, 0.13), (0.17, 1.36, 1.56), 0.06)
        g["hook"].box((-0.17, -0.40, 1.16), (0.17, 1.36, 1.56), 0.06)
        g["graphite"].box((-0.12, -0.16, 1.50), (0.12, 0.16, 1.66), 0.03)
        g["hazard"].box((-0.32, -0.44, 1.60), (0.32, 0.44, BLOCK_TOP), 0.05)
        for s in (-1, 1):
            g["rail"].tube((s * 0.18 - 0.05, 0, BLOCK_TOP - 0.16), (s * 0.18 + 0.05, 0, BLOCK_TOP - 0.16), 0.30, 36)
        self._write("/World/Load", g)
        self._ropes = []
        for i, (sx, sy) in enumerate(product((-1, 1), repeat=2)):
            path = f"/World/Rope_{i}"
            op, g = UsdGeom.Xform.Define(st, path).AddTransformOp(), Parts()
            g["rope"].tube((0, 0, 0), (0, 0, 1), 0.042, 12)
            self._write(path, g)
            self._ropes.append((op, np.array([sx * 0.26, sy * 0.36, ROPE_TOP - BRIDGE_Z]), np.array([sx * 0.20, sy * 0.28, BLOCK_TOP - 0.05])))

    def set_pose(self, f):
        """Place every moving part from one simulator frame: trolley point (x, y) and coil centre (px, py, pz)."""
        trolley, coil = np.array([f["x"], f["y"], BRIDGE_Z]), np.array([f["px"], f["py"], f["pz"]])
        up = (trolley - coil) / np.linalg.norm(trolley - coil)
        turn = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, up))))
        m = Gf.Matrix4d(turn)
        m.SetTranslateOnly(Gf.Vec3d(*map(float, coil)))
        self._bridge_t.Set(Gf.Vec3d(float(f["x"]), 0, 0))
        self._trolley_t.Set(Gf.Vec3d(float(f["x"]), float(f["y"]), 0))
        self._load_t.Set(m)
        rot = np.array(turn).reshape(4, 4)[:3, :3]  # row vectors
        for op, top, bottom in self._ropes:
            a, b = trolley + top, coil + bottom @ rot
            d = b - a
            ln = max(0.02, float(np.linalg.norm(d)))
            r = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, d / ln))))
            rm = Gf.Matrix4d(1.0).SetScale(Gf.Vec3d(1, 1, ln)) * r
            rm.SetTranslateOnly(Gf.Vec3d(*map(float, a)))
            op.Set(rm)

    # --- light
    def _lights(self):
        st = self.stage

        def add(kind, name, intensity, colour, **attrs):
            light = kind.Define(st, f"/World/{name}")
            a = light.CreateIntensityAttr(float(intensity))
            light.CreateColorAttr(Gf.Vec3f(*colour))
            for k, v in attrs.items():
                getattr(light, f"Create{k}Attr")(float(v))
            self.lights.append((a, float(intensity)))
            return UsdGeom.Xformable(light)

        add(UsdLux.DomeLight, "Lights/Fill", 130, (0.62, 0.76, 1.0))
        add(UsdLux.DistantLight, "Lights/Key", 2300, (1.0, 0.955, 0.88), Angle=3.0).AddRotateXYZOp().Set(Gf.Vec3f(41.3, -9.2, 0.0))  # from the front left, over the end wall
        for i, (y, power) in enumerate(((3.5, 2600), (11.0, 2600), (18.5, 2600))):  # long skylights above the crane, facing down
            x = add(UsdLux.RectLight, f"Lights/Skylight_{i}", power, (0.86, 0.93, 1.0), Width=34, Height=1.6)
            x.AddTranslateOp().Set(Gf.Vec3d(HALL_X / 2, y, 23.0))
        work = add(UsdLux.RectLight, "Trolley/WorkLight", 20000, (1.0, 0.97, 0.92), Width=1.6, Height=1.0)  # travels with the trolley
        work.AddTranslateOp().Set(Gf.Vec3d(0, 0, ROPE_TOP - 0.08))
        o = OBS["eaf_furnace"]
        glow = add(UsdLux.SphereLight, "Lights/FurnaceGlow", 26000, (1.0, 0.36, 0.08), Radius=0.5)
        glow.AddTranslateOp().Set(Gf.Vec3d((o["x_min"] + o["x_max"]) / 2, o["y_min"] + 3.35, 6.15))

    def set_gain(self, gain):
        """One exposure control: scales every lamp and every glowing surface together."""
        for a, base in self.lights:
            a.Set(base * gain)
        for e, base in self.glow:
            rgb = [float(v * gain) for v in base]
            e.Set(Gf.Vec4f(*rgb, 1.0) if e.GetTypeName() == Sdf.ValueTypeNames.Float4 else Gf.Vec3f(*rgb))

    # --- checks
    def measure(self, runs: list) -> dict:
        """Read the drawn sizes and positions back from the stage and compare them with the simulator's numbers."""
        cache, out = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_]), {"obstacles_m": {}}
        for name, o in OBS.items():
            r = cache.ComputeWorldBound(self.stage.GetPrimAtPath(f"/World/Obstacles/{name}")).ComputeAlignedRange()
            drawn, want = [*r.GetMin(), *r.GetMax()], [o["x_min"], o["y_min"], 0.0, o["x_max"], o["y_max"], o["z_top"]]
            out["obstacles_m"][name] = {"order": "x_min y_min z_min x_max y_max z_max", "drawn": [round(v, 3) for v in drawn], "simulator": want,
                                        "largest_difference": round(max(abs(a - b) for a, b in zip(drawn, want)), 4)}
        p = np.concatenate([np.array(UsdGeom.Mesh(self.stage.GetPrimAtPath(f"/World/Load/{k}")).GetPointsAttr().Get()) for k in ("coil_barrel", "coil_side")])
        out["coil_m"] = {"drawn_radius": round(float(np.hypot(p[:, 0], p[:, 2]).max()), 4), "simulator_radius": COIL_RADIUS,
                         "drawn_width": round(float(np.ptp(p[:, 1])), 4), "simulator_width": COIL_LENGTH, "bore_radius": BORE}
        load, gap, steps = UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/Load")), 0.0, 0
        for f in (f for frames in runs for f in frames):
            self.set_pose(f)
            at = load.ComputeLocalToWorldTransform(0).ExtractTranslation()
            gap, steps = max(gap, math.dist(at, (f["px"], f["py"], f["pz"]))), steps + 1
        out["coil_centre"] = {"steps_checked": steps, "largest_distance_to_simulator_m": round(gap, 6)}
        return out

    def check_obstacles(self):
        """Every obstacle drawing must fill its simulator box to within 1 cm and never stick out of it."""
        for name, m in self.measure([])["obstacles_m"].items():
            if m["largest_difference"] > 0.01:
                raise ValueError(f"{name}: {m}")
