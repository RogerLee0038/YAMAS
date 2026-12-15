import os
import shutil
import sys
sys.path.append(os.getenv("A2WARE_HOME") + "/Auxi")
import adc_eval
import pyspectre.functional as ps
from run_spectre import measure_bs_power
import numpy as np
import matplotlib
from matplotlib import pyplot as plt

def first_cross(xs, ys, th=0, direc='fall'):
    if direc == 'fall':
        ib = ys[(ys.shift(1) > th) & (ys <= th)].index[0]
        ia = ib - 1
    elif direc == 'rise':
        ib = ys[(ys.shift(1) < th) & (ys >= th)].index[0]
        ia = ib - 1
    else:
        raise NotImplementedError("The 'direc' flag must be 'fall' or 'rise'")
    xa = xs[ia]
    xb = xs[ib]
    ya = ys[ia]
    yb = ys[ib]
    #ya + (p - xa) / (xb - xa) * (yb - ya) = th
    return (th - ya) / (yb - ya) * (xb - xa) + xa, ib

netlist  = 'ngspice_inputs/netlist/BSandGBO/BS.scs'

# Start Interactive session
session  = ps.start_session(
                            netlist, 
                            includes=None, 
                            log_path="./test_spectre.log",
                            additional_spectre_args = ["+aps"]
                            )

# Retrieve simulation analyses defined in the netlist
analyses = ps.list_analyses(session)
print("analyses:", analyses)

# Simulate and parse results
results  = ps.run_all(session)
results_list = list(results.values())
tran_results = results_list[0]
print("tran results:", tran_results, flush=True)

# net2 is the actual DC supply node driven by V1BS (dc=par_vdd).
# Integration timing defaults are hardcoded in measure_bs_power to match BS.scs.
vdd = float(tran_results["net2"].iloc[0])
power = measure_bs_power(tran_results, vdd)
print(f"power = {power:.9g} W ({power * 1e6:.6f} uW)", flush=True)

outs = tran_results["out"]
ts = tran_results["time"]
numPoints = 128
tsample = 20e-9
analogs = []
for i in range(numPoints):
    timePoint = 128e-9 + tsample * i
    #index = ts[ts==timePoint].index
    index = (ts - timePoint).abs().idxmin()
    print("timePoint:", timePoint, flush=True)
    print("timeSample:", ts[index], flush=True)
    print("index:", index, flush=True)
    v_val = outs[index]
    analogs.append(v_val)
# Coherent sampling: fin/fs * numPoints = 53. Automatic leak is 0/1/2.
# All windows analyze the same samples; DC removal is enabled by default.
for window in ("rectangular", "hann", "blackman"):
    _, _, stats = adc_eval.spectrum.analyze(
        analogs,
        numPoints,
        fs=1 / tsample,
        harmonics=10,
        window=window,
        leak=None,
        remove_dc=True,
        no_plot=True,
        yaxis="power",
        single_sided=True,
        fscale="MHz",
    )
    print(
        f"window={window}, leak={stats['analysis']['leak']}, "
        f"SNDR={stats['sndr']['dBc']:.6f} dB, "
        f"ENOB={stats['enob']['bits']:.6f} bit",
        flush=True,
    )

# Set netlist parameters
#ps.set_parameters(session, {'W_ap': 2.0e-6, 'W_main': 1.0e-6})

# Simulate
#results  = ps.run_all(session)
#print("results 2:", list(results.values())[1]["VOUTD"])

# End Interactive session
outdir = session.raw_file.split(".")[0]
print("outdir:", outdir)

ps.stop_session(session)
