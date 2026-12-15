import os
import psutil
import shutil
import time
import signal

def cleanup_process_group(proc, timeout=5):
    # The experiment owns a separate session, including its nested workers.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait(timeout=timeout)
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        proc.poll()  # Reap the direct child even if workers remain.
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
    proc.wait(timeout=timeout)

def handle_termination(signum, frame):
    raise InterruptedError("runone_rand.py received SIGTERM")

def monitor_experiment(proc, finish_timeout=60):
    finish_deadline = None
    while True:
        returncode = proc.poll()
        if returncode is not None:
            if returncode != 0:
                raise RuntimeError(f"Experiment exited with code {returncode}; see results/run.log")
            if not os.path.exists("finish"):
                raise RuntimeError("Experiment exited without finish; see results/run.log")
            return
        if os.path.exists("finish"):
            if finish_deadline is None:
                finish_deadline = time.monotonic() + finish_timeout
            if time.monotonic() >= finish_deadline:
                raise TimeoutError(f"Experiment did not exit within {finish_timeout} seconds after finish")
        time.sleep(1)

def copy_files(old_path, new_path):
    file_list = os.listdir(old_path)
    for file_name in file_list:
        full_name = os.path.join(old_path, file_name)
        shutil.copy(full_name, new_path)

PO_SRC = "../.."
if os.path.exists("results"):
    shutil.rmtree("results")
os.makedirs("results")
# copy_files(os.path.join(PO_SRC,"scripts"), "results")
shutil.copy("conf.toml", "results")
cur_dir = os.getcwd()
os.chdir("results")
with open("run.log", "w") as out_file:
    previous_sigterm = signal.signal(signal.SIGTERM, handle_termination)
    proc = None
    try:
        proc = psutil.Popen(
            ["python3", os.path.join(PO_SRC, "scripts_ckt_moo_loop", "run_circuit_moo_rand.py")],
            stdout=out_file, stderr=out_file, start_new_session=True,
        )
        monitor_experiment(proc)
        print("run_circuit_moo_rand.py done in runone_rand.py")
    finally:
        try:
            if proc is not None:
                cleanup_process_group(proc)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
os.chdir(cur_dir)
# for file_name in os.listdir("workspace"):
#     full_name = os.path.join("workspace", file_name)
#     if not full_name.endswith(".py") and os.path.isfile(full_name):
#         shutil.copy(full_name, "results")
#copy_files(os.path.join(PO_SRC,"auxi"), "results")
