import os
cpu_lim = 2
os.environ ['OMP_NUM_THREADS'] = str(cpu_lim)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_lim)
os.environ ['MKL_NUM_THREADS'] = str(cpu_lim)  
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_lim)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_lim)
import psutil
from datetime import datetime

num_hours = 30
#num_hours = 20
#num_hours = 40

proc = psutil.Popen(["python", "runxp_rand.py"])
with open("pid_rand.txt", "w") as handler:
    handler.write(str(proc.pid)+"\n")
start_time = datetime.now()
start_timestamp = start_time.timestamp()
with open("time_rand.txt", "w") as handler:
    handler.write(f"Start time: {start_time} {start_timestamp}\n")
    #handler.write(f"Start timestamp: {start_timestamp}\n")

try:
    proc.wait(timeout=3600*num_hours)
except psutil.TimeoutExpired:
    # proc.terminate()
    for subproc in proc.children(recursive=True):
        try:
            subproc.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        proc.kill()
    except psutil.NoSuchProcess:
        pass
    with open("time_rand.txt","a") as handler:
        handler.write(f"killed after {num_hours} hour(s)")

end_time = datetime.now()
end_timestamp = end_time.timestamp()
with open("time_rand.txt","a") as handler:
    handler.write(f"End time: {end_time} {end_timestamp}\n")
    #handler.write(f"End timestamp: {end_timestamp}\n")
    handler.write(f"Run time: {end_time - start_time}\n")
