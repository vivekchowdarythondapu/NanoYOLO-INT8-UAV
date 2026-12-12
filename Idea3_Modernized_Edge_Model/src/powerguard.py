"""Power-aware supervisor for Phase 2 trainings (Team 12 / E2L-Next).

Loop until Phase 2 is complete:
  1. spawns `src/resume.py` — idempotent: resumes whatever baseline is
     incomplete (today's power cuts cut yolov8n at epoch 79/150).
  2. while training runs on BATTERY, stops it safely at <=10% charge,
     waiting for the next epoch boundary so no checkpoint is lost
     (hard kill at <=6% so Windows never has to intervene).
  3. the moment AC power returns (or battery is healthy again), restarts it.
  4. crash-loop protection: 3 quick child deaths in a row -> "GIVE UP"
     loudly so the watcher can notify.
  5. singleton lock: safe if this script is started twice (2nd copy exits).

Why it exists: jobs started inside the OpenCode app die with the app/session
(power flickers take the session down). This guard is launched DETACHED
(Win32_Process) and from the Windows Startup folder, so training survives
app closes AND reboots. Logs: logs/powerguard.log (fresh each guard start).
"""

import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
LOG = LOG_DIR / "powerguard.log"
# lock INSIDE the project (any launch context — session, WMI, Startup —
# can write here; %TEMP% is NOT reliable for WMI-created processes)
LOCK = PROJECT_ROOT / ".powerguard.lock"
PYTHON = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
RESUME = PROJECT_ROOT / "src" / "resume.py"
RUNS = [PROJECT_ROOT / "runs" / "train" / "yolov8n",
        PROJECT_ROOT / "runs" / "train" / "yolo11n",
        PROJECT_ROOT / "runs" / "train" / "e2l_next_yolov8n",
        PROJECT_ROOT / "runs" / "train" / "e2l_next_yolo11n"]
TARGET = 150
# phase gate: yolo11n may only start once the user approves it
GATE = PROJECT_ROOT / "runs" / "train" / "yolo11n.start"

POLL = 30          # seconds between power/state checks
BAT_STOP = 10      # stop safely at <=10% while on battery
BAT_HARD = 6       # immediate kill (skip epoch wait) at <=6%
BAT_RESTART = 15   # on battery, only restart above this (avoids stop/start flapping)
FAST_DIE = 90      # child lifetime below this counts as a failed start
MAX_FAST_FAILS = 3


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _note_already_running(pid) -> None:
    # stdout may be None under pythonw - write the note to the log file
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} "
                    f"powerguard: already running (pid {pid}) - exiting\n")
    except OSError:
        pass


def acquire_lock():
    """Singleton via ATOMIC creation (O_EXCL) - fixes the same-second race.

    The old check-then-write version let two guards started in the same
    second BOTH pass the exists()/alive() check and both spawn training
    (happened at the 18:52 boot: two guards, two trainings on one GPU).
    O_CREAT|O_EXCL lets exactly one process create the file; the loser
    reads the winner's pid and exits.
    """
    for _ in range(4):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode())
            finally:
                os.close(fd)
            return
        except FileExistsError:
            try:
                pid = int(LOCK.read_text().strip())
            except (ValueError, OSError):
                pid = None
            if pid is None:
                time.sleep(1)      # owner is mid-write - re-read next loop
                continue
            if pid != os.getpid() and pid_alive(pid):
                _note_already_running(pid)
                sys.exit(0)
            try:
                LOCK.unlink()      # stale pid - take over on next loop
            except OSError:
                pass
    # could not win the lock: exiting is safer than double-training
    _note_already_running("unknown")
    sys.exit(0)


def release_lock():
    try:
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
    except OSError:
        pass


def pid_alive(pid: int) -> bool:
    """Windows-safe liveness check (os.kill(pid, 0) would TERMINATE on Win)."""
    STILL_ACTIVE = 259
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)  # SYNCHRONIZE
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == STILL_ACTIVE


class _SYSTEMPOWERSTATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),        # 0=off 1=on 255=unknown
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),  # 0..100 255=unknown
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint),
        ("BatteryFullLifeTime", ctypes.c_uint),
    ]


def power_state():
    """-> (ac_online: bool, battery_percent: int)

    Uses kernel32 GetSystemPowerStatus directly: NO subprocess, therefore
    no console window flashing every poll (the old powershell call spawned
    a visible console every 30 s because the guard runs under pythonw).
    """
    try:
        sps = _SYSTEMPOWERSTATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
            ac = sps.ACLineStatus != 0        # fail-open on 255 unknown
            bat = 100 if sps.BatteryLifePercent == 255 else sps.BatteryLifePercent
            return ac, bat
    except Exception:
        pass
    return True, 100  # fail-open: assume AC if we cannot tell


def epochs_done(run_dir: Path) -> int:
    p = run_dir / "results.csv"
    if not p.exists():
        return 0
    try:
        with open(p, newline="", encoding="utf-8") as f:
            import csv
            return max(sum(1 for _ in csv.reader(f)) - 1, 0)
    except OSError:
        return 0


def all_done() -> bool:
    return all(epochs_done(r) >= TARGET for r in RUNS)


def waiting_for_gate() -> bool:
    """yolov8n finished, yolo11n not approved yet -> hold (do not spawn)."""
    return (epochs_done(RUNS[0]) >= TARGET
            and epochs_done(RUNS[1]) < TARGET
            and not GATE.exists())


def newest_result_mtime() -> float:
    return max((r / "results.csv").stat().st_mtime
               for r in RUNS if (r / "results.csv").exists())


def kill_tree(child) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)],
                   capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)


def safe_stop(child) -> None:
    """Stop at the next epoch boundary (checkpoints already written)."""
    base = newest_result_mtime()
    t0 = time.time()
    while time.time() - t0 < 300:            # max 5 min wait
        _, bat = power_state()
        if bat <= BAT_HARD:
            log(f"battery {bat}% <= {BAT_HARD}% - stopping immediately")
            break
        if child.poll() is not None:         # finished on its own meanwhile
            log("child exited by itself while waiting - nothing to stop")
            return
        if newest_result_mtime() > base:
            log("epoch boundary reached - checkpoint written, stopping now")
            time.sleep(6)                    # let last.pt/best.pt writes land
            return
        time.sleep(3)
    log(f"safely stopping training (pid {child.pid})")
    kill_tree(child)
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def set_priority(pid: int) -> None:
    """Run training at AboveNormal priority.

    Empirically decisive: with default (Normal) priority the dataloader
    workers get starved by background load (OneDrive, screen capture) and
    epochs take ~8-10 min; AboveNormal brings it back to ~1.5 min/epoch.
    Child processes (dataloader workers) inherit this class.
    """
    try:
        PROCESS_SET_INFORMATION = 0x0200
        PROCESS_QUERY_INFORMATION = 0x0100
        ABOVE_NORMAL = 0x00008000
        k = ctypes.windll.kernel32
        h = k.OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION,
                          False, pid)
        if h:
            k.SetPriorityClass(h, ABOVE_NORMAL)
            k.CloseHandle(h)
    except Exception:
        pass


def spawn():
    LOG_DIR.mkdir(exist_ok=True)
    out = open(LOG_DIR / "resume.log", "ab", buffering=0)
    try:
        child = subprocess.Popen(
            [str(PYTHON), str(RESUME)],
            cwd=str(PROJECT_ROOT),
            stdout=out,
            stderr=subprocess.STDOUT,
            # no visible console for training OR its dataloader workers
            # (verified by probe_test.py: parent + worker both hwnd=0)
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    finally:
        out.close()
    set_priority(child.pid)
    return child


def main() -> None:
    acquire_lock()
    try:
        # fresh log per guard run (keeps the watcher's marker matching simple)
        try:
            if LOG.exists():
                LOG.replace(LOG.with_suffix(".prev.log"))
        except OSError:
            pass
        log(f"=== powerguard started (pid {os.getpid()}) ===")

        child = None
        spawn_t = 0.0
        intentional = False
        fast_fails = 0
        waiting_logged = None

        while True:
            if all_done():
                log(f"ALL DONE - all models reached {TARGET} epochs")
                break

            if waiting_for_gate():
                log("[WAITING] yolov8n complete (150/150) - yolo11n is gated, "
                    "waiting for the user's 'start' command")
                while waiting_for_gate() and not all_done():
                    time.sleep(POLL)
                if all_done():
                    continue
                log("[GATE OPEN] user approved yolo11n - starting it now")
                # fall through to spawn below

            ac, bat = power_state()

            if child is not None and child.poll() is None:
                # training alive -------------------------------------------------
                if not ac and bat <= BAT_STOP:
                    log(f"AC off and battery {bat}% <= {BAT_STOP}% - safe stop")
                    intentional = True
                    safe_stop(child)
                    continue
                time.sleep(POLL)
                continue

            # training not running --------------------------------------------
            if child is not None:
                code = child.returncode
                age = time.time() - spawn_t
                if intentional:
                    intentional = False
                    fast_fails = 0
                    log(f"training stopped intentionally (exit {code})")
                elif age < FAST_DIE:
                    fast_fails += 1
                    log(f"child died after only {age:.0f}s (exit {code}) "
                        f"- failure {fast_fails}/{MAX_FAST_FAILS}")
                    if fast_fails >= MAX_FAST_FAILS:
                        log("GIVE UP - 3 fast failures, check logs/resume.log")
                        break
                else:
                    fast_fails = 0
                    log(f"training ended after {age / 60:.0f} min (exit {code}) "
                        "- will restart if incomplete")
                child = None
                if all_done():
                    continue  # loop top announces ALL DONE
                continue
            # no child at all ----------------------------------------------------
            if not ac and bat <= BAT_RESTART:
                state = f"wait-ac-{bat // 5}"  # log ~once per 5% band
                if state != waiting_logged:
                    log(f"AC off, battery {bat}% - waiting for power "
                        f"(restart above {BAT_RESTART}%)")
                    waiting_logged = state
                time.sleep(POLL)
                continue
            waiting_logged = None

            child = spawn()
            spawn_t = time.time()
            log(f"started src/resume.py (pid {child.pid}) | "
                f"AC={'on' if ac else 'off'}, battery {bat}%, "
                f"progress: yolov8n {epochs_done(RUNS[0])}/{TARGET}, "
                f"yolo11n {epochs_done(RUNS[1])}/{TARGET}, "
                f"e2l_next {epochs_done(RUNS[2])}/{TARGET}, "
                f"e2l_next11 {epochs_done(RUNS[3])}/{TARGET}")
            time.sleep(10)
    finally:
        release_lock()
        log("=== powerguard exiting ===")


if __name__ == "__main__":
    try:
        LOG_DIR.mkdir(exist_ok=True)
        # pythonw has no std streams - route stray prints away from the log
        # file (log() writes to the file directly; sharing one target would
        # duplicate every line)
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = sys.stdout
        main()
    except BaseException:
        # never die silently (pythonw has no console) - always leave a trace
        try:
            import traceback
            LOG_DIR.mkdir(exist_ok=True)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write("=== UNHANDLED EXCEPTION ===\n" + traceback.format_exc())
        except Exception:
            pass
        raise
