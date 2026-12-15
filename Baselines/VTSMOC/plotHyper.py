import numpy as np
from pymoo.indicators.hv import Hypervolume
import pickle
import matplotlib
from matplotlib import pyplot as plt
import os
cpu_lim = 2
os.environ ['OMP_NUM_THREADS'] = str(cpu_lim)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_lim)
os.environ ['MKL_NUM_THREADS'] = str(cpu_lim)  
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_lim)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_lim)

all_data = np.atleast_2d(np.loadtxt("pareto.txt"))
sims = all_data[:,1]
F_all = all_data[:,2:]
print(F_all)
#cma
#approx_ideal = np.array([-1.e+04,  1.e-03, -1.e+02,  1.e-07, -1.e+07, -2.e+00])
#approx_nadir = np.array([-1.e+03,  1.e-02, -1.e+01,  1.e-06, -1.e+06, -2.e-01])
#two_stage
#approx_ideal = np.array([-5.e+02,  1.e-03, -1.e+02,  2.e-06, -2.e+07, -5.e-01])
#approx_nadir = np.array([-5.e+01,  1.e-02, -1.e+01,  20.e-06, -1.e+06, -5.e-02])
#ldo
#approx_ideal = np.array([ 2.5e+02, -2.5e+01, -1.5e+01, -1.0e-02, -2.0e+01, -1.5e+01, -2.0e+01, -1.0e+02, -1.0e+02])
#approx_nadir = np.array([ 2.5e+03, -2.5e+00, -1.5e+00, -1.0e-03, -2.0e+00, -1.5e+00, -2.0e+00, -1.0e+01, -1.0e+01])
#gbo
#approx_ideal = np.array([-1.1e+02, -10.e+08, -1.e+02,  10.e-03, -20.e+02])
#approx_nadir = np.array([-9.e+01, -10.e+07, -1.e+01,  50.e-02, -20.e+01])
#sh
#approx_ideal = np.array([20.e-03, -80.])
#approx_nadir = np.array([100.e-02, -50.])
#dtlz
approx_ideal = np.array([200.]*6)
approx_nadir = np.array([2000.]*6)
F_all = np.clip(F_all, approx_ideal, approx_nadir)

metric = Hypervolume(ref_point= np.array([1.1]*6),
                     norm_ref_point=False,
                     zero_to_one=True,
                     ideal=approx_ideal,
                     nadir=approx_nadir)

hv1 = [metric.do(F_all[:i]) for i in range(1,len(F_all),1)]
#hv2 = [metric.do(_F) for _F in hist_F2]
print("hv:", hv1)

plt.figure(figsize=(7, 5))
plt.plot(range(1,len(F_all),1), hv1,  color='blue', lw=0.7, label="VTSMOS")
#plt.plot(range(len(hist_F2)), hv2,  color='red', lw=0.7, label="HiMOSS")
plt.title("Convergence")
plt.xlabel("Iterations")
plt.ylabel("Hypervolume")
plt.legend()
plt.show()
