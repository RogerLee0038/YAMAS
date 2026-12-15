import os
import sys
sys.path.append(os.getenv("A2WARE_HOME") + "/Auxi")
import adc_eval
import pyspectre.functional as ps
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

netlist  = 'ngspice_inputs/netlist/PreCom/PreCom_noise.scs'
#includes = ['path/to/pdk/libs']

# Start Interactive session
session  = ps.start_session(
                            netlist, 
                            includes=None, 
                            log_path="./test_spectre.log",
                            additional_spectre_args = ["++aps"],
                            timeout=300
                            )

# Retrieve simulation analyses defined in the netlist
analyses = ps.list_analyses(session)
print("analyses:", analyses)

# Get values for parameters defined in the netlist
#params  = ps.get_parameters(session, ['W_ap', 'W_main'])
#print("params:", params)

#ps.set_parameters(session, {'L_ap': 4e-07, 'L_ap_dda': 4e-07,}) 

# Simulate and parse results
results  = ps.run_all(session)
results_list = list(results.values())
tran_results = results_list[0]
print("tran results:", tran_results, flush=True)


power = - np.average(tran_results["V0:p"][tran_results["time"]>=1e-8]) * 1.2
print("power:", power, flush=True)

vouts = tran_results["out"][tran_results["time"]>=1e-8]
noise = np.average(tran_results)
print("noise:", noise, flush=True)


#for k in tran_results.keys():
#    print(k, flush=True)
#current_v1bs = tran_results["V1BS:p"]
#power_bs = - current_v1bs.mean() * 2.5
#print("power_bs:", power_bs)

# Set netlist parameters
#ps.set_parameters(session, {'W_ap': 2.0e-6, 'W_main': 1.0e-6})

# Simulate
#results  = ps.run_all(session)
#print("results 2:", list(results.values())[1]["VOUTD"])

# End Interactive session
ps.stop_session(session)
