"""Run GPU jobs a few at a time on this machine, and never on top of somebody else's.

    python scripts/gpu_run.py [--label NAME] [--timeout SEC] [--wait SEC] [--quick] [--exclusive] -- <command> [args...]
    python scripts/gpu_run.py --status

ONE queue for the whole machine: every repository, worktree and session that renders with threepp
(or renders in Blender) runs this script, and they all wait on the same lock files. The lock folder
does not depend on where this script lives: it is GPU_RUN_LOCK_DIR when set, else ~/.threepp/gpu_run.
From a sibling repository, call it as ../threepp/scripts/gpu_run.py.

* up to GPU_RUN_SLOTS (default 3) ordinary jobs run at once: a headless render is mostly
  single-threaded Python per frame and leaves most of the GPU idle,
* a job that measures time (a benchmark, a frame-time gate) runs ALONE: pass --exclusive, or
  put gate, bench, perf, fps or timing in the label or the command (any case). It waits until
  every running job has finished, and nothing new starts while it waits or runs,
* first come, first served: one queue for everybody; --quick jobs (under two minutes) go to the
  front, an ordinary job that has waited PROMOTE_AFTER_S joins them at its original time,
* OS file locks do the exclusion (released by the OS if the wrapper dies, so no stale locks):
  a running ordinary job holds a SHARED lock on byte 0 of gpu.lock plus one slot file,
  an exclusive job an EXCLUSIVE lock on it,
* before the first job starts on an idle GPU, the GPU is sampled: if another program already
  holds it (a game, a render that does not go through this script) the job is NOT started and
  the wrapper exits with code 75; with our own jobs running, a second or third starts only when
  the GPU has GPU_RUN_MIN_FREE_VRAM_MIB free and the newest job has run GPU_RUN_STAGGER_S seconds,
* a graphics driver that does not answer stops everything: no job is started (code 75) as long as
  the nvidia-smi that found out is still waiting for it, and the driver is not asked again,
* the child runs inside a Windows job object, so it dies with the wrapper (no orphaned
  python/blender processes holding video memory),
* a hard timeout kills a hung job (exit code 124),
* after a job the System log is read: one that crashed the graphics driver ends with code 77,
  whatever its own code was. Nearly always it quit while the GPU was still drawing. The last GPU
  call of a program has to be a read-back (readRGBPixels(), read_pixels()).

--status lists the jobs running and waiting (pid, label, age, command). A job that is not yours
is never killed: look at --status and wait, or report it.

Exit codes: the child's own code, or 75 = not started, the machine is busy or the driver does not
answer (do not retry in a loop, report it), 76 = could not get the lock within --wait seconds,
77 = the job crashed the graphics driver (fix it before it runs again), 124 = timeout.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LOCK_DIR = Path(os.environ["GPU_RUN_LOCK_DIR"]) if os.environ.get("GPU_RUN_LOCK_DIR") \
    else Path.home() / ".threepp" / "gpu_run"
BUSY_MIB = int(os.environ.get("GPU_RUN_BUSY_MIB", "3500"))
BUSY_UTIL = int(os.environ.get("GPU_RUN_BUSY_UTIL", "70"))
MIN_FREE_RAM_MB = int(os.environ.get("GPU_RUN_MIN_FREE_RAM_MB", "1200"))
PROMOTE_AFTER_S = float(os.environ.get("GPU_RUN_PROMOTE_AFTER_S", "240"))  # an ordinary job waits at most this long behind quick jobs
SLOTS = max(1, int(os.environ.get("GPU_RUN_SLOTS", "3")))
STAGGER_S = float(os.environ.get("GPU_RUN_STAGGER_S", "20"))        # a job's video memory grows while it loads
MIN_FREE_VRAM_MIB = int(os.environ.get("GPU_RUN_MIN_FREE_VRAM_MIB", "3000"))
FAKE_GPU = os.environ.get("GPU_RUN_FAKE_GPU", "")  # tests: "used,util,total", "@file" holding that, or "none"
EXCLUSIVE_RE = re.compile(r"gate|bench|perf|fps|timing", re.IGNORECASE)
POLL_S = 0.5
SMI = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,memory.total", "--format=csv,noheader,nounits"]
SMI_ANSWER_S = 20.0  # a healthy driver answers in well under a second
FAULT_TAIL_S = 3.0  # driver errors this close to a job's end are that job's, also when others ran beside it
_INFO = ""  # what this job is (label, then the command), written into its ticket and marker for --status

if os.name == "nt":
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    _k32.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                wintypes.DWORD, ctypes.POINTER(_OVERLAPPED)]
    _k32.UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.POINTER(_OVERLAPPED)]


def _proc_started(pid: int) -> float | None:
    """When a running process was created (unix seconds), None when no such process runs."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return 0.0
        except OSError:
            return None
    handle = _k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not _k32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
            return None
        created, ex, kern, user = (ctypes.c_ulonglong() for _ in range(4))
        if not _k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(ex), ctypes.byref(kern),
                                    ctypes.byref(user)):
            return 0.0
        return (created.value - 116444736000000000) / 1e7  # FILETIME (1601, 100 ns) -> unix seconds
    finally:
        _k32.CloseHandle(handle)


def _owner_alive(ticket: Path) -> bool | None:
    """Is the wrapper that wrote this ticket (or running marker) still there?

    A ticket names its owner's pid. A pid can be reused once its owner died: a process created
    after the ticket was written cannot have written it. None = the file vanished meanwhile.
    That holds for this process's own pid too: a dead wrapper's ticket or marker carrying the pid
    this process was given is stale, and treating it as ours would queue us behind our own ghost."""
    try:
        pid = int(ticket.stem.split("_")[1])
    except (IndexError, ValueError):
        return False
    started = _proc_started(pid) if pid > 0 else None
    if started is None:
        return False
    try:
        written = ticket.stat().st_mtime  # a rename (promotion) keeps it
    except OSError:
        return None
    return started <= written + 2.0


def _my_turn(ticket: Path) -> bool:
    """First come, first served: true when no older ticket of a live waiter exists.

    Running jobs' markers ('!run_<pid>_<slot>.ticket', '!excl_<pid>.ticket') sort first; they
    are not waiters and are skipped (the locks decide whether there is room)."""
    for other in sorted(ticket.parent.glob("*.ticket")):
        if other == ticket:
            return True
        alive = _owner_alive(other)
        if alive is None:
            return False  # the queue changed under us (a start, a promotion): look again next round
        if other.name.startswith("!"):
            if not alive:
                other.unlink(missing_ok=True)  # its job died without cleaning up
            continue
        if alive:
            return False
        other.unlink(missing_ok=True)  # its waiter died
    return True


def _running_markers(queue: Path) -> list[Path]:
    """Markers of the wrapper jobs running now (other than this one); dead ones are removed."""
    mine = os.getpid()
    out = []
    for m in queue.glob("!*.ticket"):
        alive = _owner_alive(m)
        if alive is False:
            m.unlink(missing_ok=True)
        elif alive and int(m.stem.split("_")[1]) != mine:
            out.append(m)
    return out


def _lock(fh, exclusive: bool) -> bool:
    """Non-blocking lock of byte 0: exclusive or shared."""
    if os.name == "nt":
        import msvcrt

        ov = _OVERLAPPED()
        flags = 0x1 | (0x2 if exclusive else 0)  # LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK
        return bool(_k32.LockFileEx(msvcrt.get_osfhandle(fh.fileno()), flags, 0, 1, 0, ctypes.byref(ov)))
    import fcntl

    try:
        fcntl.flock(fh.fileno(), (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh) -> None:
    if os.name == "nt":
        import msvcrt

        ov = _OVERLAPPED()
        _k32.UnlockFileEx(msvcrt.get_osfhandle(fh.fileno()), 0, 1, 0, ctypes.byref(ov))
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class _Run:
    """What a started job holds: its slot (None = exclusive), its marker in the queue, and whether
    another wrapper job was running when it took its slot (then the GPU load is ours, not foreign)."""

    def __init__(self, slot: int | None, slot_fh, marker: Path | None, alone: bool = True):
        self.slot, self.slot_fh, self.marker, self.alone = slot, slot_fh, marker, alone


def _take_slot() -> tuple[int, object] | None:
    for k in range(1, SLOTS + 1):
        sfh = open(LOCK_DIR / f"gpu_slot{k}.lock", "a+b")
        if _lock(sfh, exclusive=True):
            return k, sfh
        sfh.close()
    return None


def _room_for_another(others: list[Path], state: dict) -> bool:
    """With our own jobs running: has the newest one loaded, and is there video memory left?"""
    try:
        newest = max(m.stat().st_mtime for m in others)
    except (OSError, ValueError):
        return False
    if time.time() - newest < STAGGER_S:
        return False
    now = time.monotonic()
    if now < state.get("retry_at", 0.0):
        return False
    s = _gpu_sample()
    if s is None or s[2] <= 0 or s[2] - s[0] >= MIN_FREE_VRAM_MIB:
        return True
    state["retry_at"] = now + 5.0  # do not run nvidia-smi on every poll
    return False


def _try_start(fh, queue: Path, exclusive: bool, state: dict) -> _Run | None:
    pid = os.getpid()
    if exclusive:
        if not _lock(fh, exclusive=True):
            return None  # jobs still running: we stay at the head, so nothing new starts
        marker = queue / f"!excl_{pid}.ticket"
        marker.write_text(_INFO, encoding="utf-8")
        return _Run(None, None, marker)
    if not _lock(fh, exclusive=False):
        return None  # an exclusive job runs
    got = _take_slot()
    if got is None:
        _unlock(fh)
        return None
    others = _running_markers(queue)
    if others and not _room_for_another(others, state):
        got[1].close()
        _unlock(fh)
        return None
    marker = queue / f"!run_{pid}_{got[0]}.ticket"  # the pid follows the first '_', as in a waiter's ticket
    marker.write_text(_INFO, encoding="utf-8")
    # decided from what ran BEFORE our marker existed: two waiters that both found the queue empty
    # (a quick arrival or a promotion during a listing) must both sample the GPU, not each skip
    # the check because it now sees the other's marker
    return _Run(got[0], got[1], marker, alone=not others)


def _acquire(fh, wait_s: float, lock: str = "gpu", quick: bool = False, exclusive: bool = True) -> _Run | None:
    queue = LOCK_DIR / ("queue" if lock == "gpu" else f"queue_{lock}")
    queue.mkdir(exist_ok=True)
    # a quick job's ticket sorts before every ordinary one: it runs as soon as there is room
    ticket = queue / f"{'0000' if quick else ''}{time.time_ns():020d}_{os.getpid()}.ticket"
    ticket.write_text(_INFO, encoding="utf-8")
    start = time.monotonic()
    deadline = start + wait_s
    promoted = quick
    state: dict = {}
    try:
        while True:
            if not promoted and time.monotonic() - start > PROMOTE_AFTER_S:
                # an ordinary job that has waited this long joins the fast lane at its ORIGINAL
                # time, so it goes ahead of every quick job that arrived after it (no starvation)
                aged = ticket.with_name("0000" + ticket.name)
                try:
                    ticket.rename(aged)
                    ticket = aged
                except OSError:
                    pass
                promoted = True
            if _my_turn(ticket):
                if lock != "gpu":
                    if _lock(fh, exclusive=True):  # the blender lock: one at a time
                        return _Run(None, None, None)
                else:
                    run = _try_start(fh, queue, exclusive, state)
                    if run is not None:
                        return run
            if time.monotonic() >= deadline:
                return None
            time.sleep(POLL_S)
    finally:
        ticket.unlink(missing_ok=True)  # after the marker exists: no gap in the queue


def _release(fh, run: _Run) -> None:
    if run.marker is not None:
        run.marker.unlink(missing_ok=True)
    if run.slot_fh is not None:
        run.slot_fh.close()
    _unlock(fh)


def _log_line(log: Path, line: str) -> None:
    """Append one line to the log. Several jobs can end at the same moment, and an append on Windows
    is a seek to the end and then a write, so two writers can overwrite each other's line: they
    take turns on a lock byte far past the end of the file (never data, so a reader is not
    blocked). Bounded: a writer that cannot get it in 2 s writes anyway."""
    with open(log, "a", encoding="utf-8") as lf:
        if os.name == "nt":
            import msvcrt

            ov = _OVERLAPPED()
            ov.OffsetHigh = 0x40000000  # byte 2**62
            h = msvcrt.get_osfhandle(lf.fileno())
            deadline = time.monotonic() + 2.0
            while not _k32.LockFileEx(h, 0x3, 0, 1, 0, ctypes.byref(ov)) and time.monotonic() < deadline:
                time.sleep(0.005)
        lf.write(line)
        lf.flush()  # before the close that releases the lock


def _resolve_exe(cmd: list[str]) -> list[str]:
    """CreateProcess does not find '.venv/Scripts/python.exe' given relative: make it absolute."""
    exe = Path(cmd[0])
    if exe.is_absolute():
        return cmd
    for cand in (Path.cwd() / exe, (Path.cwd() / exe).with_suffix(".exe")):
        if cand.is_file():
            return [str(cand.resolve())] + cmd[1:]
    if cmd[0] in ("python", "python3", "py"):
        return [sys.executable] + cmd[1:]  # the interpreter running this wrapper (the caller's venv)
    return cmd


class DriverStuck(Exception):
    """The graphics driver does not answer: nothing that renders may start."""

    def __init__(self, since: float):
        super().__init__(
            f"the graphics driver does not answer, nvidia-smi has waited for it since "
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(since))}. Do NOT retry, and do NOT call nvidia-smi: every "
            "call gets stuck as well and cannot be killed. A driver that stays like this needs a restart of the PC. "
            "Report it and leave the restart to the user, who may be working remotely and would be cut off.")


def _stuck_since() -> float | None:
    """Since when (unix seconds) an earlier nvidia-smi has been waiting for the driver, None when none is.

    A hung driver does not let go of a process that asked it something: it cannot even be killed. The
    wrapper that met this left its nvidia-smi waiting and noted it here. As long as that process is
    there the driver is stuck, and asking again would only leave one more behind. It ends by itself
    when the driver does answer, and a restart of the PC takes it away."""
    try:
        pid, started = (LOCK_DIR / "driver_stuck.txt").read_text(encoding="utf-8").split()
        now = _proc_started(int(pid))
        return float(started) if now is not None and abs(now - float(started)) < 1.0 else None
    except (OSError, ValueError):
        return None  # nobody has met a hung driver yet


def _gpu_sample() -> tuple[int, int, int] | None:
    """(video memory used MiB, load %, video memory total MiB), None without nvidia-smi.
    Raises DriverStuck when the driver does not answer."""
    if FAKE_GPU:
        try:
            text = Path(FAKE_GPU[1:]).read_text() if FAKE_GPU.startswith("@") else FAKE_GPU
            used, util, total = (int(x.strip()) for x in text.strip().split(","))
            return used, util, total
        except Exception:
            return None
    since = _stuck_since()
    if since is not None:
        raise DriverStuck(since)
    try:
        # It shares no console and no output with us: if it gets stuck, our caller must not wait for it.
        smi = subprocess.Popen(SMI, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, creationflags=subprocess.DETACHED_PROCESS if os.name == "nt" else 0)
    except OSError:
        return None  # no nvidia-smi: nothing to check against
    try:
        smi.wait(timeout=SMI_ANSWER_S)
    except subprocess.TimeoutExpired:
        # Not subprocess.run(timeout=...): it kills the process and then waits for its end, which never comes.
        started = _proc_started(smi.pid)
        if started:
            (LOCK_DIR / "driver_stuck.txt").write_text(f"{smi.pid} {started}", encoding="utf-8")
        raise DriverStuck(started or time.time()) from None
    try:
        used, util, total = (int(x.strip()) for x in smi.stdout.read().strip().splitlines()[0].split(","))
        return used, util, total
    except (IndexError, ValueError):
        return None


def _driver_errors(since: float) -> list[tuple[float, str]] | None:
    """The errors the NVIDIA driver has written into the System log since then (unix seconds), oldest
    first: (when, what). None when the log cannot be read."""
    if os.name != "nt":
        return []
    stamp = datetime.fromtimestamp(since, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    query = f"*[System[Provider[@Name='nvlddmkm'] and (Level=1 or Level=2) and TimeCreated[@SystemTime>='{stamp}']]]"
    try:
        got = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", "/f:xml"], stdin=subprocess.DEVNULL,
                             capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if got.returncode != 0:
        return None
    errors = []
    for event in re.findall(r"<Event .*?</Event>", got.stdout.decode("utf-8", "replace"), re.S):
        when = re.search(r"SystemTime=['\"]([^'\"]+)", event).group(1)
        data = re.findall(r"<Data>(.*?)</Data>", event)  # the device, then the message
        errors.append((datetime.fromisoformat(when[:26] + "+00:00").timestamp(), data[1] if len(data) > 1 else "?"))
    return sorted(errors, key=lambda e: e[0])  # those of one moment stay in the log's order


def _final_code(code: int, began: float, ended: float, shared: bool, label: str, log: Path) -> int:
    """The exit code of a job that has ended: its own, or 77 when it crashed the graphics driver."""
    errors = _driver_errors(began)
    if errors is None:
        print("[gpu_run] the System log cannot be read: a driver fault of this job would go unnoticed", file=sys.stderr)
    if not errors:
        return code
    # the first one is often a bare "Error occurred on GPUID": show one that says what happened
    what = next((text for _, text in errors if not text.startswith("Error occurred")), errors[0][1])
    seen = f"{len(errors)} errors from {time.strftime('%H:%M:%S', time.localtime(errors[0][0]))} on: {what}"
    if shared and errors[-1][0] < ended - FAULT_TAIL_S:
        print(f"[gpu_run] the graphics driver had a fault while this job and another one ran ({seen}). It came well "
              "before this job's end, so the other one is the likely cause: check that this one's output is complete",
              file=sys.stderr)
        return code
    print(f"[gpu_run] DRIVER FAULT: this job crashed the graphics driver ({seen}). Its own exit code was {code}. "
          "The usual cause is a program that quits while the GPU is still drawing: make a read-back its last GPU call "
          "(readRGBPixels(), read_pixels()), then let it end. Do NOT run it again before that is fixed: the driver can "
          "hang for good, and then only a restart of the PC helps.", file=sys.stderr)
    _log_line(log, f"{time.strftime('%Y-%m-%d %H:%M:%S')} {label} DRIVER-FAULT {seen}\n")
    return 77


def _free_ram_mb() -> int | None:
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return int(st.ullAvailPhys // (1024 * 1024))


def _held_by_warm() -> int:
    """Video memory (MiB) that idle `python -m threepp.warm` processes hold for a scene they keep: ours, not foreign.
    They draw only while one of our jobs asks them to."""
    held = 0
    for f in (LOCK_DIR / "warm").glob("warm_*.txt"):
        if not _owner_alive(f):
            f.unlink(missing_ok=True)
            continue
        try:
            held += int(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return held


def _machine_busy(check_gpu: bool = True) -> str | None:
    """Return a reason when somebody else is using the machine, else None."""
    samples = []
    for _ in range(3 if check_gpu else 0):
        s = _gpu_sample()
        if s is None:
            break
        samples.append(s)
        time.sleep(0.05 if FAKE_GPU else 1.0)
    if samples:
        used = min(s[0] for s in samples) - _held_by_warm()
        util = min(s[1] for s in samples)
        if used > BUSY_MIB or util > BUSY_UTIL:
            return (f"GPU is in use by another program (video memory {used} MiB, load {util} %): "
                    "a game, or a render that does not go through gpu_run. Do NOT retry in a loop: "
                    "stop rendering and report this to the orchestrator.")
    deadline = time.monotonic() + 300
    while True:
        free = _free_ram_mb()
        if free is None or free >= MIN_FREE_RAM_MB:
            return None
        if time.monotonic() >= deadline:
            return (f"only {free} MB of RAM is free (need {MIN_FREE_RAM_MB}). Close your other "
                    "processes (a second Blender?) and report if it persists.")
        time.sleep(5.0)


def _job_object():
    """A job object that kills its processes when this wrapper exits (Windows only)."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in
                    ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                     "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        return None
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32, job


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def _status() -> int:
    """Print the jobs running and waiting in every queue; dead entries are skipped."""
    print(f"lock folder: {LOCK_DIR}   (log: {LOCK_DIR / 'gpu.log'})")
    since = _stuck_since()
    if since is not None:
        print(f"NOTHING THAT RENDERS WILL START: {DriverStuck(since)}")
    now = time.time()
    for queue in sorted(LOCK_DIR.glob("queue*")) if LOCK_DIR.exists() else []:
        lock = "gpu" if queue.name == "queue" else queue.name[len("queue_"):]
        running, waiting = [], []
        for t in sorted(queue.glob("*.ticket")):
            if not _owner_alive(t):
                continue
            try:
                info, age = t.read_text(encoding="utf-8").strip(), now - t.stat().st_mtime
            except OSError:
                continue
            parts = t.stem.lstrip("!").split("_")
            if t.name.startswith("!"):
                where = "excl" if parts[0] == "excl" else f"slot {parts[2]}"
                running.append(f"  pid {parts[1]:>6}  {where:<7} {age / 60:6.1f} min  {info or '?'}")
            else:
                quick = " quick" if t.name.startswith("0000") else ""
                waiting.append(f"  pid {parts[1]:>6}{quick:<8}{age / 60:6.1f} min  {info or '?'}")
        print(f"{lock}: {len(running)} running, {len(waiting)} waiting")
        for line in running + waiting:
            print(line)
    return 0


def main() -> int:
    global _INFO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="job", help="who is running this (shown in gpu.log and --status)")
    ap.add_argument("--timeout", type=float, default=900.0, help="kill the job after this many seconds")
    ap.add_argument("--wait", type=float, default=2400.0, help="give up waiting for the lock after this many seconds")
    ap.add_argument("--no-busy-check", action="store_true", help="skip the foreign-GPU-load check (orchestrator only)")
    ap.add_argument("--lock", default="gpu", choices=("gpu", "blender"),
                    help="'gpu' (default): anything that renders. 'blender': a Blender job that only builds and exports "
                         "(no rendering); it may run beside the gpu jobs")
    ap.add_argument("--quick", action="store_true",
                    help="a job of under two minutes (a look-dev sheet, a clip strip): goes to the front of the queue; "
                         "its timeout is capped at 120 s")
    ap.add_argument("--exclusive", action="store_true",
                    help="run ALONE on the GPU (benchmarks, frame-time gates); automatic when the label or the "
                         "command contains gate, bench, perf, fps or timing")
    ap.add_argument("--status", action="store_true", help="list the jobs running and waiting, then exit")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.status:
        return _status()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("no command given after --")
    exclusive = args.lock == "gpu" and (
        args.exclusive or EXCLUSIVE_RE.search(" ".join([args.label] + cmd)) is not None)
    if exclusive and not args.exclusive:
        print("[gpu_run] exclusive: the label or the command names a timing job, it runs alone", file=sys.stderr)
    cmd = _resolve_exe(cmd)
    if args.quick:
        args.timeout = min(args.timeout, 120.0)
    _INFO = f"{args.label}  :: {subprocess.list2cmdline(cmd)}  (in {Path.cwd()})"

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    log = LOCK_DIR / "gpu.log"
    try:
        return _queue_and_run(args, cmd, exclusive, log)
    except DriverStuck as e:
        print(f"[gpu_run] NOT started: {e}", file=sys.stderr)
        _log_line(log, f"{time.strftime('%Y-%m-%d %H:%M:%S')} {args.label} DRIVER-STUCK-REFUSED\n")
        return 75


def _queue_and_run(args: argparse.Namespace, cmd: list[str], exclusive: bool, log: Path) -> int:
    """Wait for the job's turn, run it, and return the wrapper's exit code."""
    since = _stuck_since() if args.lock == "gpu" else None
    if since is not None:
        raise DriverStuck(since)  # before queueing: a job stuck in the driver can hold the queue for a long time
    with open(LOCK_DIR / f"{args.lock}.lock", "a+b") as fh:
        t_wait = time.monotonic()
        run = _acquire(fh, args.wait, args.lock, args.quick, exclusive)
        if run is None:
            print(f"[gpu_run] could not get the GPU lock within {args.wait:.0f} s "
                  f"(see: python {Path(__file__).as_posix()} --status)", file=sys.stderr)
            return 76
        try:
            waited = time.monotonic() - t_wait
            tag = "" if args.lock != "gpu" else (" excl" if run.slot is None else f" slot={run.slot}")
            if not args.no_busy_check:
                # with our own jobs running, their load is not somebody else's: only RAM is checked.
                # Alone = no other job ran when we took our slot, or none runs any more now.
                alone = run.alone or not _running_markers(LOCK_DIR / "queue")
                reason = _machine_busy(check_gpu=args.lock == "gpu" and alone)
                if reason:
                    print(f"[gpu_run] NOT started: {reason}", file=sys.stderr)
                    _log_line(log, f"{time.strftime('%Y-%m-%d %H:%M:%S')} {args.label} BUSY-REFUSED\n")
                    return 75
            elif args.lock == "gpu":
                _gpu_sample()  # whatever the load, nothing may start on a driver that does not answer
            logged = log.stat().st_size if log.exists() else 0
            t0, began = time.monotonic(), time.time()
            proc = subprocess.Popen(cmd)
            job = _job_object()
            if job is not None:
                k32, handle = job
                k32.AssignProcessToJobObject(handle, int(proc._handle))  # noqa: SLF001
            code = 124
            try:
                code = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print(f"[gpu_run] timeout after {args.timeout:.0f} s, killing the job", file=sys.stderr)
                _kill_tree(proc)
            except BaseException:
                _kill_tree(proc)
                raise
            finally:
                _kill_tree(proc)
                if job is not None:
                    k32.CloseHandle(handle)  # kills whatever the job left behind, before the slot frees
                ended = time.time()
                # did another job run beside this one: at its start, at its end, or in between (then it logged its end)?
                shared = not run.alone or bool(_running_markers(LOCK_DIR / "queue")) or (
                    log.exists() and b" ran=" in log.read_bytes()[logged:])
                _log_line(log, f"{time.strftime('%Y-%m-%d %H:%M:%S')} {args.label}{' quick' if args.quick else ''}"
                               f"{'' if args.lock == 'gpu' else ' [' + args.lock + ']'}{tag} waited={waited:.0f}s "
                               f"ran={time.monotonic() - t0:.0f}s exit={code}\n")
        finally:
            _release(fh, run)
    # with the slot free again: the next job need not wait for this
    return _final_code(code, began, ended, shared, args.label, log) if args.lock == "gpu" else code


if __name__ == "__main__":
    sys.exit(main())
