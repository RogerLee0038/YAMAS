import os
cpu_lim = 2
os.environ ['OMP_NUM_THREADS'] = str(cpu_lim)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_lim)
os.environ ['MKL_NUM_THREADS'] = str(cpu_lim)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_lim)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_lim)
import psutil
import signal
import sys
import time
from datetime import datetime

num_hours = 1 #20
#num_hours = 15
#num_hours = 20
#num_hours = 20
#num_hours = 120
#num_hours = 20
#num_hours = 120

def stop_process_group(proc, grace_seconds=5):
    # A separate session keeps this experiment's workers out of the caller's group.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def handle_stop(signum, frame):
    raise SystemExit(128 + signum)


def main():
    stop_signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous_handlers = {sig: signal.signal(sig, handle_stop) for sig in stop_signals}
    proc = None
    start_time = datetime.now()
    try:
        proc = psutil.Popen(["bash", "scripts/DTLZ_full.sh"], start_new_session=True)
        with open("pid.txt", "w") as handler:
            handler.write(str(proc.pid) + "\n")
        with open("time.txt", "w") as handler:
            handler.write(f"Start time: {start_time} {start_time.timestamp()}\n")
        try:
            returncode = proc.wait(timeout=3600 * num_hours)
            return returncode if returncode >= 0 else 128 - returncode
        except psutil.TimeoutExpired:
            with open("time.txt", "a") as handler:
                handler.write(f"Timed out after {num_hours} hour(s)\n")
            return 124
    finally:
        # Repeated stop signals must not interrupt cleanup halfway through.
        for sig in stop_signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if proc is not None:
                stop_process_group(proc)
        finally:
            end_time = datetime.now()
            try:
                with open("time.txt", "a") as handler:
                    handler.write(f"End time: {end_time} {end_time.timestamp()}\n")
                    handler.write(f"Run time: {end_time - start_time}\n")
            finally:
                for sig, previous in previous_handlers.items():
                    signal.signal(sig, previous)


if __name__ == "__main__":
    sys.exit(main())
