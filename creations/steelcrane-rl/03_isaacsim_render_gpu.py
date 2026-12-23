"""Step 3b: draw the evaluated crane runs in NVIDIA Isaac Sim 6.3 (headless RTX) and encode one real-time video per controller.

Three stages, because PyTorch and Isaac Sim need different Python environments:
  python 03_isaacsim_render_gpu.py rollout CHECKPOINT.pt   PyTorch: record both controllers at every 0.05 s simulator step
  python 03_isaacsim_render_gpu.py render                  Isaac Sim 6.3 (Python 3.12): draw every recorded step
  python 03_isaacsim_render_gpu.py encode                  imageio-ffmpeg: isaac_lqr.mp4, isaac_ppo.mp4, two stills, render_meta.json

The motion comes from this project's PyTorch simulator (steel_crane_env.py). Isaac Sim sets the object poses step by step and
ray-traces the picture; PhysX does not compute the crane's dynamics. Video frame k is simulator step k at 20 frames per
second, so video time equals simulation time.

Environment: OUT (results), WORK (raw frames, about 2 GB), VIDEOS (finished files), BUNDLE (eval_bundle.json from step 3),
SCENARIO, CAMERA, RENDERER, MAX_MB (largest size of one video).
"""
from __future__ import annotations

import faulthandler
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from config import BRIDGE_Z, COIL_RADIUS, DATA_PROC_DIR, MAX_STEPS, OUTPUTS_DIR, PLANT_PEAK_CAP_KW, SIM_DT

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OUT", OUTPUTS_DIR / "isaac_rtx"))
WORK = Path(os.environ.get("WORK", OUT / "work"))
VIDEOS = Path(os.environ.get("VIDEOS", OUT))
SCENARIO = os.environ.get("SCENARIO", "maximum_onpeak")
RUNS = {"lqr": "safe_lqr", "ppo": "ppo_eco_safe"}
SIZE, OVERSAMPLE = 1080, 2             # pixels; drawn at twice the size and averaged down, so ropes and railings stay smooth
FPS = round(1 / SIM_DT)
KEY_EVERY = 10                         # a keyframe every half second, so the page can seek quickly
MAX_MB = float(os.environ.get("MAX_MB", "6"))
CAMERA = os.environ.get("CAMERA", "hero")
RENDERER = os.environ.get("RENDERER", "RealTimePathTracing")   # or "PathTracing"
SUBFRAMES = int(os.environ.get("SUBFRAMES", "16"))
TARGET_LUMA = 82.0
MOTION = "SteelCrane PyTorch simulator, replayed step by step as object poses (PhysX does not compute the dynamics)"
T0 = time.perf_counter()


def say(msg: str) -> None:
    print(f"[isaac {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- stage 1: record both controllers
def rollout(ckpt: Path) -> None:
    import torch

    from controllers import SafeLPathPIDController

    spec = importlib.util.spec_from_file_location("evaluate", HERE / "03_evaluate_and_roi.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    bundle = json.loads(Path(os.environ.get("BUNDLE", OUTPUTS_DIR / "eval_bundle.json")).read_text(encoding="utf-8"))
    page = next(s for s in bundle["scenarios"] if s["id"] == SCENARIO)
    scenario = {k: v for k, v in page.items() if k != "trajectories"}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    policy, model = ev.load_policy(ckpt, device)
    if bundle.get("model") != json.loads(json.dumps(model)):
        say(f"WARNING: {SCENARIO} was evaluated with another model: {bundle.get('model')}")
    data = {
        "scenario": scenario, "time_limit_s": round(MAX_STEPS * SIM_DT, 2), "fps": FPS,
        "model": model, "same_model_as_page": bundle.get("model") == json.loads(json.dumps(model)),
        "model_name": ckpt.stem, "model_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "runs": {},
    }
    for tag, key in RUNS.items():
        neural = key == "ppo_eco_safe"
        ctrl = policy if neural else SafeLPathPIDController()
        r = ev.rollout_scenario(ctrl, neural, DATA_PROC_DIR / "factory_profiles.npz", device, scenario, stride=1)
        shown = page["trajectories"][key]["frames"]  # the page stores every second step
        same = len(r["frames"][::2]) == len(shown)
        gap = max(abs(a[k] - b[k]) for a, b in zip(r["frames"][::2], shown) for k in ("x", "y", "px", "py", "pz"))
        data["runs"][tag] = {"controller": key, **r, "same_length_as_page": same, "max_gap_to_page_m": round(gap, 3)}
        say(f"{key}: {len(r['frames'])} steps, {r['summary']} | page data: same length {same}, largest position gap {gap:.3f} m")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trajectories.json").write_text(json.dumps(data), encoding="utf-8")


def load_runs() -> dict:
    return json.loads((OUT / "trajectories.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- stage 2: Isaac Sim
def beat(msg: str = "", limit: int = 240) -> None:
    """Heartbeat: if nothing calls this again within `limit` seconds, print every stack and quit instead of hanging."""
    faulthandler.dump_traceback_later(limit, exit=True)
    if msg:
        say(msg)


def nvidia_smi(fields: str) -> dict[int, list[str]]:
    q = subprocess.run(["nvidia-smi", f"--query-gpu=index,{fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    rows = [[c.strip() for c in ln.split(",")] for ln in q.stdout.strip().splitlines()]
    return {int(r[0]): r[1:] for r in rows}


class Studio:
    """Isaac Sim on one GPU, the hall, and one square camera."""

    def __init__(self, data: dict, camera: str = CAMERA):
        os.environ["OMNI_KIT_ACCEPT_EULA"] = os.environ["ACCEPT_EULA"] = "Y"
        sys.argv = sys.argv[:1]  # Isaac Sim would forward our arguments to Kit
        self.gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
        self.mem0 = int(nvidia_smi("memory.used")[self.gpu][0])
        beat(f"booting on GPU {self.gpu} only", 420)
        from isaacsim import SimulationApp

        px = SIZE * OVERSAMPLE
        self.app = SimulationApp({
            "headless": True, "renderer": "RealTimePathTracing", "width": SIZE, "height": SIZE, "anti_aliasing": 3,
            "active_gpu": int(os.environ.get("ISAAC_ACTIVE_GPU", "0")), "multi_gpu": False, "max_gpu_count": 1, "physics_gpu": 0,
            "limit_cpu_threads": 8, "disable_viewport_updates": True,
            "extra_args": ["--/renderer/multiGpu/autoEnable=false", "--/app/hangDetector/timeout=540",
                           "--/telemetry/enableAnonymousData=false", "--/telemetry/enableAnonymousAppName=false"],
        })
        beat("Isaac Sim is ready", 300)
        import carb.settings
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        from isaac_scene import CAMERAS, CraneScene

        self.rep, self.settings, self.cameras, self.Gf = rep, carb.settings.get_settings(), CAMERAS, Gf
        self.settings.set("/rtx/post/dlss/execMode", 2)  # DLSS "quality"
        rep.orchestrator.set_capture_on_play(False)
        self.scene = CraneScene(omni.usd.get_context().get_stage(), data["scenario"], [r["frames"] for r in data["runs"].values()], WORK / "textures")
        cam = UsdGeom.Camera.Define(self.scene.stage, "/World/Camera")
        cam.CreateHorizontalApertureAttr(20.955), cam.CreateVerticalApertureAttr(20.955)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.5, 500.0))
        self.focal, self.cam_op = cam.CreateFocalLengthAttr(), UsdGeom.Xformable(cam).AddTransformOp()
        self.look(camera)
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach([rep.create.render_product("/World/Camera", (px, px))])

    def look(self, name: str) -> None:
        c, Gf = self.cameras[name], self.Gf
        self.focal.Set(20.955 / (2 * math.tan(math.radians(c["fov"]) / 2)))
        self.cam_op.Set(Gf.Matrix4d(1.0).SetLookAt(Gf.Vec3d(*c["pos"]), Gf.Vec3d(*c["at"]), Gf.Vec3d(0, 0, 1)).GetInverse())

    def renderer(self, mode: str, samples: int = 64) -> None:
        self.settings.set("/rtx/rendermode", mode)
        if mode == "PathTracing":
            self.settings.set("/rtx/pathtracing/spp", 1)
            self.settings.set("/rtx/pathtracing/totalSpp", samples)
            self.settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)

    def shoot(self, subframes: int = SUBFRAMES) -> np.ndarray | None:
        """One finished picture, averaged down to SIZE x SIZE."""
        self.rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
        a = self.rgb.get_data()
        a = a.get("data") if isinstance(a, dict) else a
        if a is None or getattr(a, "ndim", 0) != 3 or a.shape[0] != SIZE * OVERSAMPLE:
            return None
        k = OVERSAMPLE
        return np.asarray(a)[:, :, :3].reshape(SIZE, k, SIZE, k, 3).mean((1, 3), dtype=np.float32).round().astype(np.uint8)

    def expose(self, frame: dict, fixed: float | None = None) -> float:
        """Warm the renderer up and pick one light level for the whole clip; refuse to go on without a real picture."""
        self.scene.set_pose(frame)
        gain, img = fixed or 1.0, None
        self.scene.set_gain(gain)
        beat("compiling shaders", 600)
        for _ in range(20):
            self.app.update()
        for k in range(10):
            img = self.shoot(32)
            if img is None:
                beat(f"warm-up {k}: no picture yet", 600)
                self.app.update()
                continue
            luma, clipped = float(img.mean()), float((img.min(axis=2) >= 250).mean())
            beat(f"warm-up {k}: mean={luma:.1f} spread={img.std():.1f} clipped={clipped:.3f} gain={gain:.3f}", 600)
            if (abs(luma - TARGET_LUMA) < 4 and clipped < 0.05) or (fixed and k >= 2):
                break
            if not fixed and k < 9:
                gain = float(np.clip(gain * (0.75 if clipped >= 0.05 else np.clip((TARGET_LUMA / max(luma, 1.0)) ** 1.5, 0.2, 5.0)), 0.01, 100.0))
                self.scene.set_gain(gain)
        self.mem = int(nvidia_smi("memory.used")[self.gpu][0]) - self.mem0
        if img is None or img.std() < 6:
            say("FATAL: the renderer returned an empty or flat picture")
            os._exit(24)
        if self.mem < 500:
            say(f"FATAL: Isaac Sim is not running on the assigned GPU {self.gpu}; stopping to leave other GPUs alone")
            os._exit(25)
        return gain

    def draw(self, frames: list[dict], folder: Path, subframes: int = SUBFRAMES, first: int = 0) -> float:
        """Draw every frame that is not saved yet. Files appear under their final name only when complete."""
        folder.mkdir(parents=True, exist_ok=True)

        def save(img, path):
            tmp = path.with_name("." + path.name)
            Image.fromarray(img).save(tmp, format="PNG", compress_level=1)
            os.replace(tmp, path)

        todo = [i for i in range(len(frames)) if not (folder / f"{i:05d}.png").exists()]
        beat(f"drawing {len(todo)} of {len(frames)} steps into {folder.name}", 180)
        t = time.perf_counter()
        with ThreadPoolExecutor(4) as pool:
            jobs = []
            for n, i in enumerate(todo):
                self.scene.set_pose(frames[i])
                img = self.shoot(subframes if n else 64)  # settle once after the jump in the motion
                beat(limit=180)
                if img is None or img.std() < 6:
                    say(f"{folder.name} step {i}: no usable picture")
                    continue
                jobs.append(pool.submit(save, img, folder / f"{i:05d}.png"))
                if n % 100 == 0:
                    beat(f"{folder.name} {i + 1}/{len(frames)} mean={img.mean():.1f}", 180)
            for j in jobs:
                j.result()
        return (time.perf_counter() - t) / max(1, len(todo))

    def describe(self) -> dict:
        import omni.kit.app
        from isaacsim.core.version import get_version

        version, (driver, gpu) = get_version()[0], nvidia_smi("driver_version,name")[self.gpu]
        return {
            "engine": f"NVIDIA Isaac Sim {version}, headless RTX", "isaac_sim_version": version,
            "isaac_sim_package": importlib.metadata.version("isaacsim"),
            "kit_build": getattr(omni.kit.app.get_app(), "get_build_version", lambda: None)(),
            "driver_version": driver, "gpu_name": gpu, "gpu_memory_used_mib": self.mem,
            "render_mode": self.settings.get("/rtx/rendermode"),
        }


def render() -> None:
    data, state = load_runs(), WORK / "render_state.json"
    old = json.loads(state.read_text()) if state.exists() else {}
    studio = Studio(data)
    studio.renderer(RENDERER, SUBFRAMES)
    ppo = data["runs"]["ppo"]["frames"]
    gain = studio.expose(ppo[len(ppo) // 2], old.get("gain"))  # after a crash the clip keeps its light level
    WORK.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"gain": gain}))
    per_frame = {tag: round(studio.draw(run["frames"], WORK / tag), 3) for tag, run in data["runs"].items()}
    info = {**studio.describe(), "geometry_check": studio.scene.measure([r["frames"] for r in data["runs"].values()]), "light_gain": round(gain, 3), "subframes": SUBFRAMES, "drawn_at_px": SIZE * OVERSAMPLE,
            "camera": {"name": CAMERA, **studio.cameras[CAMERA]}, "stand_top_m": studio.scene.stand_top, "seconds_per_frame": per_frame}
    state.write_text(json.dumps({"gain": gain, "info": info}))
    say(f"all steps drawn, seconds per frame {per_frame}")
    faulthandler.cancel_dump_traceback_later()
    studio.app.close()


# ---------------------------------------------------------------- stage 3: video
def load_box(f: dict, c: dict) -> tuple[int, int, int, int]:
    """Pixel rectangle around the ropes and the coil in one frame, seen by camera c."""
    pos, fwd = np.array(c["pos"], float), np.array(c["at"], float) - np.array(c["pos"], float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    p = np.array([(f["x"] + s, f["y"] + u, BRIDGE_Z - 0.4) for s in (-0.3, 0.3) for u in (-0.4, 0.4)]
                 + [(f["px"] + s * COIL_RADIUS, f["py"] + u, f["pz"] + w * COIL_RADIUS) for s in (-1, 1) for u in (-0.9, 0.9) for w in (-1, 1)]) - pos
    k = SIZE / 2 / math.tan(math.radians(c["fov"]) / 2) / (p @ fwd)
    x, y = SIZE / 2 + k * (p @ right), SIZE / 2 - k * (p @ np.cross(right, fwd))
    return max(0, int(x.min()) - 4), max(0, int(y.min()) - 4), min(SIZE, int(x.max()) + 5), min(SIZE, int(y.max()) + 5)


def encode_clip(files: list[Path], frames: list[dict], camera: dict, mp4: Path, max_mb: float = MAX_MB) -> dict:
    """H.264 that every browser plays: yuv420p, BT.709, index at the front, no reordered frames, best quality below max_mb.
    The result is read back and checked: frame count, timing, keyframes, and that every frame shows its own step."""
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    raw = [np.asarray(Image.open(f).convert("RGB")) for f in files]

    def run(crf: int, target: Path) -> int:
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-framerate", str(FPS), "-i", "-",
               "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p",
               "-c:v", "libx264", "-preset", "slower", "-crf", str(crf), "-profile:v", "high", "-g", str(KEY_EVERY), "-bf", "0", "-threads", "8",
               "-x264-params", "aq-mode=3:deblock=-1,-1", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-map_metadata", "-1", "-movflags", "+faststart", str(target)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for a in raw:
            p.stdin.write(a.tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        return target.stat().st_size

    sizes, crf, limit = {}, 26, max_mb * 1e6
    while crf not in sizes:  # one step of 6 roughly halves the size; stop at the lowest value that fits
        sizes[crf] = run(crf, mp4.with_suffix(f".crf{crf}.mp4"))
        say(f"{mp4.name}: crf {crf} gives {sizes[crf] / 1e6:.2f} MB, limit {max_mb:g} MB")
        fits, over = [c for c in sizes if sizes[c] <= limit], [c for c in sizes if sizes[c] > limit]
        guess = min(40, max(16, math.ceil(crf + 6 * math.log2(sizes[crf] / limit))))
        if fits and over:
            guess = min(max(guess, max(over) + 1), min(fits))
        elif guess == crf:
            guess = crf - 1 if fits else crf + 1
        crf = guess
    crf = min(c for c in sizes if sizes[c] <= limit)
    for c in sizes:
        f = mp4.with_suffix(f".crf{c}.mp4")
        os.replace(f, mp4) if c == crf else f.unlink()

    log = subprocess.run([ff, "-hide_banner", "-i", str(mp4), "-vf", "showinfo", "-f", "null", "-"], capture_output=True, text=True).stderr
    rows = re.findall(r"\bn:\s*(\d+) pts:\s*\S+\s+pts_time:(\S+).*?iskey:(\d)", log)
    times, keys = [float(t) for _, t, _ in rows], [int(n) for n, _, k in rows if k == "1"]
    dec = subprocess.Popen([ff, "-loglevel", "error", "-i", str(mp4), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    db = lambda a, b: 10 * math.log10(255 ** 2 / max(1e-6, float(((a - b) ** 2).mean())))
    whole, near_load, sharp, order = [], [], [], []
    for k, src in enumerate(raw):
        a, b = np.frombuffer(dec.stdout.read(SIZE * SIZE * 3), np.uint8).reshape(SIZE, SIZE, 3).astype(np.float32), src.astype(np.float32)
        x0, y0, x1, y1 = load_box(frames[k], camera)
        ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        whole.append(db(a, b)), near_load.append(db(ca, cb))
        sharp.append(float(np.abs(np.diff(ca, axis=1)).mean() / np.abs(np.diff(cb, axis=1)).mean()))  # 1.0 = edges as strong as in the drawing
        other = raw[k - 5] if k >= 5 else raw[k + 5]
        order.append(db(ca, cb) >= db(ca, other[y0:y1, x0:x1].astype(np.float32)) - 1.5)  # 1.5 dB: frames at rest look alike
    dec.stdout.close(), dec.wait()
    head = mp4.read_bytes()
    checks = {
        "frames": len(rows) == len(files), "timing": all(abs(t - k / FPS) < 1e-3 for k, t in enumerate(times)),
        "keyframes": bool(keys[0] == 0 and max(np.diff([*keys, len(rows)])) <= KEY_EVERY), "yuv420p": "yuv420p" in log and "h264" in log,
        "faststart": 0 < head.find(b"moov") < head.find(b"mdat"), "picture": min(whole) > 28, "every_frame_shows_its_step": all(order),
        "size": len(head) <= limit,
    }
    lo_mean = lambda v: [round(min(v), 2), round(float(np.mean(v)), 2)]
    info = {"file": mp4.name, "frames": len(rows), "fps": FPS, "duration_s": round(len(rows) / FPS, 2), "bytes": len(head), "crf": crf, "keyframe_every": KEY_EVERY,
            "psnr_db_min_mean": lo_mean(whole), "psnr_db_ropes_and_coil_min_mean": lo_mean(near_load), "edge_strength_ropes_and_coil_min_mean": lo_mean(sharp),
            "checks": checks, "sha256": hashlib.sha256(head).hexdigest()}
    say(f"{mp4.name}: {info}")
    if not all(checks.values()):
        raise RuntimeError(f"{mp4.name} failed its checks: {checks}")
    return info


def encode() -> None:
    data, videos, info = load_runs(), {}, json.loads((WORK / "render_state.json").read_text())["info"]
    VIDEOS.mkdir(parents=True, exist_ok=True)
    for tag, run in data["runs"].items():
        frames = run["frames"]
        files = [WORK / tag / f"{i:05d}.png" for i in range(len(frames))]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"{tag}: {len(missing)} steps were not drawn, first {missing[0]}")
        still = min(range(len(frames)), key=lambda i: abs(frames[i]["px"] - 12.0))  # the coil in the air next to the furnace
        Image.open(files[still]).convert("RGB").save(VIDEOS / f"isaac_{tag}.jpg", quality=90, subsampling=0, optimize=True)
        videos[tag] = {**encode_clip(files, frames, info["camera"], VIDEOS / f"isaac_{tag}.mp4"), "still": f"isaac_{tag}.jpg", "still_step": still, "still_time_s": round(still / FPS, 2)}
    meta = {
        **info, "resolution": [SIZE, SIZE], "video_time_equals_simulation_time": True, "videos": videos, "motion_source": MOTION,
        "cutaway": "the near-side columns and runway are left out so that they do not hide the coil and its ropes",
        **{k: data[k] for k in ("model_name", "model_sha256", "model", "same_model_as_page", "scenario", "time_limit_s")}, "peak_cap_kw": PLANT_PEAK_CAP_KW,
        "runs": {t: {k: v for k, v in r.items() if k != "frames"} for t, r in data["runs"].items()}, "complete": True,
    }
    (VIDEOS / "render_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    say("videos, stills and render_meta.json are complete")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "rollout" and len(sys.argv) == 3:
        rollout(Path(sys.argv[2]))
    elif stage in ("render", "encode"):
        {"render": render, "encode": encode}[stage]()
    else:
        raise SystemExit(__doc__)
