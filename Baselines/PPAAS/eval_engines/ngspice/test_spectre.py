import os
import shutil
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

#netlist  = 'ngspice_inputs/netlist/BSandGBO/BSandGBO.scs'
netlist  = 'ngspice_inputs/netlist/GBO_auxi3/GBO_ideal.scs'
#netlist  = 'ngspice_inputs/netlist/PreAmp/PreAmp.scs'
#includes = ['path/to/pdk/libs']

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

# Get values for parameters defined in the netlist
#params  = ps.get_parameters(session, ['W_ap', 'W_main'])
#print("params:", params)
mc_params  = ps.list_analysis_parameters(session, "mc1")
print("mc_params:", mc_params)
mc_parameters = ps.get_analysis_parameter(session, "mc1", "seed")
print("mc_parameters before set:", mc_parameters)
#ps.set_analysis_parameter(session, "mc1", "firstrun", "value", "234")
#mc_parameters = ps.get_analysis_parameter(session, "mc1", "firstrun")
#print("mc_parameters after set:", mc_parameters)

#ps.set_parameters(session, {'L_ap': 4e-07, 'L_ap_dda': 4e-07,}) 

# Simulate and parse results
results  = ps.run_all(session)
#results  = ps.run_analysis(session, "mc1")
results_list = list(results.values())
dc_results = results_list[0]
ac_results = results_list[1]
tran_results = results_list[2]
#tranBS_results = results_list[3]
#noise_results = results_list[2]
#print("tranBS results:", tranBS_results, flush=True)
#print("dc results:", dc_results, flush=True)
#print("ac results:", ac_results, flush=True)
#print("noise results:", noise_results, flush=True)

'''
vos = dc_results["back1"][0] - dc_results["back2"][0]
power = - dc_results["V0:p"][0] * 1.2
print("vos:", vos)
print("power:", power)

'''
print("results 1:")
#power = dc_results["I13:1"][0] * 2.5
zpower = - dc_results["V0:p"][0] * 2.5
print("zpower:", zpower)

#vout_diff = ac_results["net05"] - ac_results["net04"]
vout_diff = ac_results["VOUTD"]
gains = 20 * np.log10(np.abs(vout_diff))
phases = np.angle(vout_diff)
phases = np.degrees(np.unwrap(phases))
freqs = np.abs(ac_results["freq"])
index_1 = (freqs - 1.).abs().idxmin()
gain = gains[index_1]
print("first 10 gains:", gains[:10])
print("last 10 gains:", gains[-10:])
gbw, index_2 = first_cross(freqs, gains)
pmt = phases[index_2-1] + (gbw - freqs[index_2-1]) / (freqs[index_2] - freqs[index_2-1]) * (phases[index_2] - phases[index_2-1])
print("freqs around gbw:", freqs[index_2-5:index_2+5])
print("gains around gbw:", gains[index_2-5:index_2+5])
pm0 = phases[0]
pm = 180 - (pm0 - pmt)
print("gain:", gain)
print("gbw:", gbw)
print("pm:", pm)
#plt.plot(freqs, gains)
#plt.xscale("log")
#plt.show()

'''
vouts = noise_results
irn = np.sqrt(np.trapz(noise_results["in"] ** 2, noise_results["freq"]))
print("irn:", irn, flush=True)

'''
vouts = tran_results["VOUTD"]
ts = tran_results["time"]
t1, _ = first_cross(ts, vouts, th=-2, direc='rise')
t2, _ = first_cross(ts, vouts, th=2, direc='rise')
t3, _ = first_cross(ts, vouts, th=2, direc='fall')
t4, _ = first_cross(ts, vouts, th=-2, direc='fall')
srr = 4e-6 / (t2 - t1)
srf = 4e-6 / (t4 - t3)
print("srr:", srr)
print("srf:", srf)

'''
#outs = tran_results["out"]
outs = tran_results["VOUT1"] - tran_results["VOUT2"]
ts = tran_results["time"]
numPoints = 256
tsample = 20e-9
analogs = []
for i in range(numPoints):
    timePoint = 189e-9 + tsample * i
    #index = ts[ts==timePoint].index
    index = (ts - timePoint).abs().idxmin()
    print("timePoint:", timePoint, flush=True)
    print("timeSample:", ts[index], flush=True)
    print("index:", index, flush=True)
    v_val = outs[index]
    analogs.append(v_val)
_, _, stats = adc_eval.spectrum.analyze( 
                analogs, 
                numPoints, 
                fs = 1/tsample,
                #dr = 1,
                harmonics = 10, 
                leak = 2,
                window = 'blackman',
                no_plot = True,
                yaxis = 'power',
                single_sided = True,
                fscale = "MHz"
              )
sinad_py=stats['sndr']['dBc']
enob_py=stats['enob']['bits']
print("sinad_py:", sinad_py)
print("enob_py:", enob_py, flush=True)
'''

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
outdir = session.raw_file.split(".")[0]
if os.path.exists(outdir+"/spectre.dc"):
    shutil.copy(outdir+"/spectre.dc", "./spectre.dc")
ps.stop_session(session)
