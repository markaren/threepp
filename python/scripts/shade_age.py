"""Does a frame get dearer after a while of drawing, with nothing in the scene changing?

    python shade_age.py [--seconds 70] [--out run.csv] [knobs...]

One still view of a self-contained scene (ground, stones, a grove of leaf cards, a sun, height fog), drawn on a
headless canvas for --seconds. Every frame's pass timings are kept; a line of medians is printed every
--every seconds, and at the end the early and late level of the shade pass and of the frame, with the moment
(second and frame number) the shade pass left its early level for good, if it did. Run it alone on the GPU
(scripts/gpu_run.py --exclusive).

What it was written for (2026-12-13, RTX 5080, NVIDIA 621.47): a few seconds into a run a thread of the driver
(nvoglv64.dll, --threads shows it) finishes some work of its own, and in about two runs of three the driver
then stops letting one compute dispatch finish before the next starts. A shade that started beside the RTAO
dispatch ran at little over half its speed from then on (shade 1.15 -> 2.05 ms, rtao_ms 0.06 -> 0.035, board
power down). The renderer now puts a full barrier ahead of the shade (PassBuilder::afterAll), and both states
cost the same; rtao_ms still tells which state a run is in.

The knobs take one thing away, or change the rate:
  --throttle MS     sleep per frame: the same seconds hold fewer frames
  --sim-time X      pin the renderer clock at X seconds (default: the headless clock, 1/60 s a frame)
  --idle S          sleep S seconds after the first frame, before the timed loop
  --ao-toggle T,..  deferred_ao flips at each T;  --passes T,..  the pass table at each T;  --snap T,..  frames compared
  --no-rr, --no-dlss, --no-fog, --fog-half, --clouds, --no-ao, --no-probes, --lamp, --scale S, --size WxH
  --smi, --threads  board power and clocks / CPU by thread (the main one, the rest by the module they started in)
"""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--tp", default=os.environ.get("TP", ""), help="folder holding the threepp package to import")
ap.add_argument("--seconds", type=float, default=70.0)
ap.add_argument("--every", type=float, default=2.5)
ap.add_argument("--throttle", type=float, default=0.0)
ap.add_argument("--idle", type=float, default=0.0)
ap.add_argument("--sim-time", default="")
ap.add_argument("--size", default="1600x900")
ap.add_argument("--scale", type=float, default=0.67)
ap.add_argument("--no-rr", action="store_true")
ap.add_argument("--no-dlss", action="store_true")
ap.add_argument("--no-fog", action="store_true")
ap.add_argument("--fog-half", action="store_true")
ap.add_argument("--clouds", action="store_true")
ap.add_argument("--no-ao", action="store_true")
ap.add_argument("--no-probes", action="store_true")
ap.add_argument("--lamp", action="store_true", help="one small emitter: the full kernel instead of the lean one")
ap.add_argument("--stones", type=int, default=30000)
ap.add_argument("--leaves", type=int, default=5000)
ap.add_argument("--smi", action="store_true", help="board power and clocks from nvidia-smi in every line")
ap.add_argument("--threads", action="store_true", help="CPU use by thread in every line: the main thread, then the "
                                                       "rest by the module each started in")
ap.add_argument("--ao-toggle", default="", help="seconds, comma separated: at each, deferred_ao flips")
ap.add_argument("--passes", default="", help="seconds, comma separated: at each, the render graph's pass table "
                                             "(medians over the next 60 frames) is printed")
ap.add_argument("--snap", default="", help="seconds, comma separated: at each, the frame is read back; the mean "
                                           "absolute difference of each to the first is printed at the end")
ap.add_argument("--save", default="", help="write the view to this picture file when the run ends")
ap.add_argument("--out", default="")
a = ap.parse_args()
if a.tp:
    sys.path.insert(0, a.tp)
import numpy as np
import threepp as tp

if a.tp and not os.path.samefile(os.path.dirname(tp.__file__), os.path.join(a.tp, "threepp")):
    ap.error(f"--tp {a.tp} is not built for this Python: {tp.__file__} would be timed in its place")

W, H = (int(q) for q in a.size.split("x"))
rng = np.random.default_rng(1)
canvas = tp.Canvas("shade_age", width=W, height=H, vsync=False, headless=True)
r = tp.VulkanRenderer(canvas)
r.set_flush_frames(1)

scene = tp.Scene()
scene.background = tp.Color(0x88aacc)
sun = tp.DirectionalLight(0xffffff, 3.0)
sun.position.set(60, 120, 40)
sun.cast_shadow = True
scene.add(sun)
scene.add(tp.AmbientLight(0x8899aa, 0.6))
ground = tp.Mesh(tp.PlaneGeometry(900, 900), tp.MeshStandardMaterial())
ground.rotation.x = -np.pi / 2
scene.add(ground)


def mats(p, yaw, tilt, s):
    n = len(p)
    cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    m = np.zeros((n, 4, 4), np.float32)
    m[:, 0, 0] = cy * s; m[:, 0, 1] = sy * st * s; m[:, 0, 2] = sy * ct * s
    m[:, 1, 1] = ct * s; m[:, 1, 2] = -st * s
    m[:, 2, 0] = -sy * s; m[:, 2, 1] = cy * st * s; m[:, 2, 2] = cy * ct * s
    m[:, :3, 3] = p; m[:, 3, 3] = 1
    return m


def pool(geo, colour, n):
    mat = tp.MeshStandardMaterial()
    mat.color = tp.Color(colour)
    mat.side = tp.Side.Double
    im = tp.InstancedMesh(geo, mat, n)
    im.frustum_culled = False
    scene.add(im)
    return im


N, M = a.stones, a.leaves
stones = pool(tp.SphereGeometry(0.5, 16, 10), 0x777766, N)
sp = np.column_stack([rng.uniform(-300, 300, N), rng.uniform(0, 0.4, N), rng.uniform(-300, 300, N)])
stones.set_matrices(mats(sp, rng.uniform(0, 6.28, N), np.zeros(N), rng.uniform(0.3, 1.2, N)))
K = 10
m = M // K
B = np.array([80.0, 0, 80.0])
home = np.column_stack([rng.normal(0, 14, K * m), rng.uniform(2, 12, K * m), rng.normal(0, 14, K * m)]) + B
q = mats(home, rng.uniform(0, 6.28, K * m), rng.uniform(-0.6, 1.4, K * m), np.ones(K * m))
for k in range(K):
    pool(tp.PlaneGeometry(0.5, 3.0, 4, 24), 0x3a7a2a, m).set_matrices(q[k * m:(k + 1) * m])
if a.lamp:
    lamp = tp.Mesh(tp.SphereGeometry(0.05), tp.MeshStandardMaterial())
    lamp.material.emissive = tp.Color(1, 1, 1)
    lamp.material.emissive_intensity = 0.01
    lamp.position.set(0, 900, 0)
    scene.add(lamp)

cam = tp.PerspectiveCamera(50, W / H, 0.1, 2000)
cam.position.set(*(B + [38, 9, 30]))
cam.look_at(tp.Vector3(*(B + [0, 6, 0])))

r.tone_mapping = tp.ToneMapping.ACESFilmic
r.sun_angular_radius = 0.27
if not a.no_dlss:
    r.dlss = r.dlss_available
    r.render_scale = a.scale
if a.no_rr:
    r.dlss_ray_reconstruction = False
if a.no_ao:
    r.deferred_ao = False
if a.no_probes:
    r.probe_gi = False
else:
    r.probe_cascades = 3
if not a.no_fog:
    r.set_height_fog(density=0.00015, base_y=0.0, falloff=260.0, noise_amount=0.0)
    r.fog_march_steps, r.fog_march_rt_range = 6, 260.0
    r.fog_march_half_res = a.fog_half
if a.clouds:
    r.set_clouds(coverage=0.44, density=1.0, bottom_y=560.0, top_y=1750.0, wind=tp.Vector3(6, 0, 3))
pinned = None
if a.sim_time and a.sim_time != "step":
    pinned = float(a.sim_time)
    r.sim_time = pinned


def smi():
    if not a.smi:
        return ""
    out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,memory.used",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return " | " + out


class Threads:
    """CPU seconds of each thread of this process, and the module its start address lies in (Windows only)."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes as wt
        self.c, self.wt = ctypes, wt
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.nt = ctypes.WinDLL("ntdll")
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self.k32.OpenThread.restype = wt.HANDLE
        self.k32.OpenThread.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        self.k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
        self.k32.GetCurrentProcess.restype = wt.HANDLE
        self.k32.CloseHandle.argtypes = [wt.HANDLE]
        self.k32.GetThreadTimes.argtypes = [wt.HANDLE] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
        self.nt.NtQueryInformationThread.argtypes = [wt.HANDLE, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
        self.psapi.EnumProcessModules.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
        self.psapi.GetModuleInformation.argtypes = [wt.HANDLE, wt.HMODULE, ctypes.c_void_p, wt.DWORD]
        self.psapi.GetModuleBaseNameW.argtypes = [wt.HANDLE, wt.HMODULE, wt.LPWSTR, wt.DWORD]
        self.pid = os.getpid()
        self.main = self.k32.GetCurrentThreadId()
        self.names = {}
        self.last = {}

    def modules(self):
        c, wt = self.c, self.wt
        h = self.k32.GetCurrentProcess()
        arr = (wt.HMODULE * 2048)()
        need = wt.DWORD()
        self.psapi.EnumProcessModules(h, arr, c.sizeof(arr), c.byref(need))
        out = []
        for m in arr[:need.value // c.sizeof(wt.HMODULE)]:
            info = (c.c_void_p * 3)()  # base, size (DWORD, padded), entry
            self.psapi.GetModuleInformation(h, m, info, c.sizeof(info))
            name = c.create_unicode_buffer(260)
            self.psapi.GetModuleBaseNameW(h, m, name, 260)
            out.append((info[0] or 0, (info[1] or 0) & 0xFFFFFFFF, name.value))
        return out

    def sample(self):
        """{thread id: CPU seconds since the last call}, the main thread as 'main'."""
        c, wt = self.c, self.wt

        class TE(c.Structure):
            _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ThreadID", wt.DWORD),
                        ("th32OwnerProcessID", wt.DWORD), ("tpBasePri", wt.LONG), ("tpDeltaPri", wt.LONG),
                        ("dwFlags", wt.DWORD)]
        snap = self.k32.CreateToolhelp32Snapshot(0x4, 0)
        te = TE()
        te.dwSize = c.sizeof(TE)
        now, mods = {}, None
        ok = self.k32.Thread32First(wt.HANDLE(snap), c.byref(te))
        while ok:
            if te.th32OwnerProcessID == self.pid:
                tid = te.th32ThreadID
                h = self.k32.OpenThread(0x0040, False, tid)
                if h:
                    t = [c.c_ulonglong() for _ in range(4)]
                    self.k32.GetThreadTimes(h, *(c.byref(q) for q in t))
                    now[tid] = (t[2].value + t[3].value) * 1e-7
                    if tid not in self.names:
                        addr = c.c_void_p()
                        self.nt.NtQueryInformationThread(h, 9, c.byref(addr), c.sizeof(addr), None)
                        mods = mods or self.modules()
                        a = addr.value or 0
                        self.names[tid] = next((n for b, s, n in mods if b <= a < b + s), "?")
                    self.k32.CloseHandle(h)
            ok = self.k32.Thread32Next(wt.HANDLE(snap), c.byref(te))
        self.k32.CloseHandle(wt.HANDLE(snap))
        d = {tid: v - self.last.get(tid, 0.0) for tid, v in now.items()}
        self.last = now
        return d

    def line(self, dt):
        d = self.sample()
        main = d.pop(self.main, 0.0) / dt
        by = {}
        for tid, v in d.items():
            by[self.names[tid]] = by.get(self.names[tid], 0.0) + v / dt
        top = sorted(by.items(), key=lambda q: -q[1])[:3]
        return f" | cpu main {main:4.2f} " + " ".join(f"{n} {v:4.2f}" for n, v in top if v >= 0.005)


KEYS = ("shade_ms", "gpu_total_ms", "rtao_ms", "raster_gbuf_ms", "taa_ms", "probe_gi_ms", "fog_march_ms",
        "tlas_refit_ms", "cpu_frame_ms")
print(f"shade_age: {W}x{H} scale {r.render_scale:.2f} dlss {r.dlss} rr {r.dlss_ray_reconstruction} ao {r.deferred_ao} "
      f"probes {r.probe_gi} fog {'off' if a.no_fog else ('half' if a.fog_half else 'in shade')} clouds {a.clouds} "
      f"lamp {a.lamp} throttle {a.throttle} ms sim_time {a.sim_time or 'headless clock'}", flush=True)
t = time.perf_counter()
r.render(scene, cam)
print(f"first frame after {time.perf_counter() - t:.1f} s", flush=True)
if a.idle:
    time.sleep(a.idle)

ao_toggles = sorted(float(q) for q in a.ao_toggle.split(",") if q)
pass_at = sorted(float(q) for q in a.passes.split(",") if q)
pass_rows, pass_t = None, 0.0
snap_at = sorted(float(q) for q in a.snap.split(",") if q)
snaps = []
threads = Threads() if a.threads and os.name == "nt" else None
if threads:
    threads.sample()
rows = []
t0 = time.perf_counter()
last, cpu, k0 = t0, time.process_time(), 0
while True:
    now = time.perf_counter()
    if now - t0 >= a.seconds:
        break
    if ao_toggles and now - t0 >= ao_toggles[0]:
        ao_toggles.pop(0)
        r.deferred_ao = not r.deferred_ao
        print(f"{now - t0:5.1f} s frame {len(rows):6d}: deferred_ao -> {r.deferred_ao}", flush=True)
    r.render(scene, cam)
    if pass_at and now - t0 >= pass_at[0]:
        pass_t, pass_rows = pass_at.pop(0), []
    if pass_rows is not None:
        pass_rows.append(r.pass_timings)
        if len(pass_rows) == 60:
            names = [(n, v) for n, v, _ in pass_rows[-1]]
            if all([(n, v) for n, v, _ in q] == names for q in pass_rows):
                med = np.median(np.array([[ms for _, _, ms in q] for q in pass_rows]), 0)
                print(f"passes at {pass_t:.1f} s: " + " ".join(f"{n} {ms:.3f}" for (n, _), ms in zip(names, med) if ms >= 0.005)
                      + f" | sum {med.sum():.3f}", flush=True)
            else:
                print(f"passes at {pass_t:.1f} s: the pass list changed between frames", flush=True)
            pass_rows = None
    if snap_at and now - t0 >= snap_at[0]:
        snaps.append((snap_at.pop(0), np.asarray(r.read_pixels()).astype(np.int16)))
    f = r.frame_timings
    rows.append((time.perf_counter() - t0, *(f[k] for k in KEYS)))
    if a.throttle:
        time.sleep(a.throttle / 1000.0)
    if time.perf_counter() - last >= a.every:
        dt = time.perf_counter() - last
        last = time.perf_counter()
        c = time.process_time()
        med = np.median(np.array(rows[k0:])[:, 1:], 0)
        print(f"{last - t0:5.1f} s frame {len(rows):6d} ({(len(rows) - k0) / dt:5.1f} fps) cores {(c - cpu) / dt:4.2f}: "
              f"shade {med[0]:5.2f} total {med[1]:5.2f} ao {med[2]:4.2f} gbuf {med[3]:4.2f} taa {med[4]:4.2f} "
              f"gi {med[5]:4.2f} fogm {med[6]:4.2f}{threads.line(dt) if threads else ''}{smi()}", flush=True)
        cpu, k0 = c, len(rows)

for ts, img in snaps[1:]:
    diff = np.abs(img - snaps[0][1])
    print(f"snap {ts:.1f} s against {snaps[0][0]:.1f} s: mean abs diff {diff.mean():.4f} of 255, max {int(diff.max())}, "
          f"mean level {img.mean():.3f} against {snaps[0][1].mean():.3f}", flush=True)
d = np.array(rows)
if a.out:
    np.savetxt(a.out, d, delimiter=",", header="t," + ",".join(KEYS), comments="", fmt="%.4f")
# The early level: the median over seconds 3 to 10. The step: the first frame after which no half-second's
# median falls back under early * 1.2.
sec, shade = d[:, 0], d[:, 1]
early = float(np.median(shade[(sec > 3) & (sec < 10)])) if sec[-1] > 10 else float("nan")
late = float(np.median(shade[sec > sec[-1] - 10]))
edges = np.arange(0, sec[-1], 0.5)
med = np.array([np.median(shade[(sec >= e) & (sec < e + 0.5)]) if ((sec >= e) & (sec < e + 0.5)).any() else np.nan
                for e in edges])
high = med > early * 1.2
step = None
for i in range(len(edges)):
    if high[i:].all() and i > 0:
        step = edges[i]
        break
tot, ao = d[:, 2], d[:, 3]
lvl = lambda v: (float(np.median(v[(sec > 3) & (sec < 10)])) if sec[-1] > 10 else float("nan"), float(np.median(v[sec > sec[-1] - 10])))
where = (f"the step is at {step:.1f} s, frame {int(np.searchsorted(sec, step))}" if step is not None and late > early * 1.2
         else "no step")
print(f"RESULT shade {early:.2f} -> {late:.2f} ms (x{late / early:.2f}), frame {lvl(tot)[0]:.2f} -> {lvl(tot)[1]:.2f} ms, "
      f"rtao {lvl(ao)[0]:.3f} -> {lvl(ao)[1]:.3f} ms (seconds 3-10 against the last 10); {where}", flush=True)
if a.save:
    r.save_frame(scene, cam, a.save)
del r
canvas.close()
