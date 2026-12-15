import os
import sys
sys.path.append(os.getenv("A2WARE_HOME") + "/Auxi")
import adc_eval
import pyspectre.functional as ps
import numpy as np
import matplotlib
from matplotlib import pyplot as plt

def first_cross(xs, ys, th=0, direc='fall'):
    find_flag = True
    if direc == 'fall':
        try:
            ib = ys[(ys.shift(1) > th) & (ys <= th)].index[0]
            ia = ib - 1
        except Exception as e:
            #print(ys[:20])
            #print(ys[-20:])
            print(direc, th)
            print("in first_cross", repr(e), flush=True)
            find_flag = False
    elif direc == 'rise':
        try:
            ib = ys[(ys.shift(1) < th) & (ys >= th)].index[0]
            ia = ib - 1
        except Exception as e:
            #print(ys[:20])
            #print(ys[-20:])
            print(direc, th)
            print("in first_cross", repr(e), flush=True)
            find_flag = False
    else:
        raise NotImplementedError("The 'direc' flag must be 'fall' or 'rise'")
    if find_flag:
        xa = xs[ia]
        xb = xs[ib]
        ya = ys[ia]
        yb = ys[ib]
        #ya + (p - xa) / (xb - xa) * (yb - ya) = th
        return (th - ya) / (yb - ya) * (xb - xa) + xa, ib
    else:
        return 'fail', None

netlist  = 'ngspice_inputs/netlist/PreCom/PreCom_offset.scs'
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


ts = tran_results["time"]
#print("ts:", ts)
vnet = tran_results["net10"]
outb = tran_results["outb"]
out = tran_results["out"]
outDiff = outb - out
#print("outDiff:", outDiff, flush=True)
plt.plot(ts, vnet)
plt.plot(ts, outDiff)
t1, index1 = first_cross(ts[(ts>=2e-7) & (ts<=2.05e-6)], outDiff[(ts>=2e-7) & (ts<=2.05e-6)], 0, direc='rise')
t2, index2 = first_cross(ts[ts>2.05e-6], outDiff[ts>2.05e-6], 0, direc='fall')
print("t1:", t1)
print("index1:", index1)
print("t2:", t2)
print("index2:", index2, flush=True)
offsetr = vnet[index1-1] + (t1 - ts[index1-1]) / (ts[index1] - ts[index1-1]) * (vnet[index1] - vnet[index1-1])
offsetf = vnet[index2-1] + (t2 - ts[index2-1]) / (ts[index2] - ts[index2-1]) * (vnet[index2] - vnet[index2-1])
print("offsetr:", offsetr)
print("offsetf:", offsetf, flush=True)

offset = (offsetr + offsetf) / 2
print("offset:", offset, flush=True)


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
plt.show()
