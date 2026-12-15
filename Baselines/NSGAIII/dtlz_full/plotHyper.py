import numpy as np
from pymoo.indicators.hv import Hypervolume
from pymoo.util.nds.fast_non_dominated_sort import fast_non_dominated_sort
import pickle
import matplotlib
from matplotlib import pyplot as plt
from tqdm import tqdm
import os
cpu_lim = 2
os.environ ['OMP_NUM_THREADS'] = str(cpu_lim)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_lim)
os.environ ['MKL_NUM_THREADS'] = str(cpu_lim)  
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_lim)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_lim)
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

def select_representatives(X, n_select=150, random_state=0):
    """
    From X (N, D), cluster into n_select groups and
    select one representative per cluster (closest to center).
    """
    assert X.ndim == 2
    assert X.shape[0] >= n_select

    kmeans = KMeans(
        n_clusters=n_select,
        random_state=random_state,
        n_init=10
    )
    labels = kmeans.fit_predict(X)

    # ??? cluster ????????
    closest, _ = pairwise_distances_argmin_min(
        kmeans.cluster_centers_, X
    )

    selected_X = X[closest]
    return selected_X, closest

with open("time.txt") as handler:
    start_timestamp = float(handler.readlines()[0].split()[-1])
    start_time = datetime.fromtimestamp(start_timestamp)
    print("start time", start_time)
all_data = np.loadtxt("paretoFdtlz.txt")
times = all_data[:,0]
sims = all_data[:,1]
F_all = all_data[:4000,2:]
print(F_all)
#approx_ideal = np.array([-5.5e+03,  3.0e-03, -9.0e+01,  1.5e-07, -6.0e+06, -1.6e+00])
#approx_nadir = np.array([-5.5e+02,  3.0e-02, -9.0e+00,  1.5e-06, -6.0e+05, -1.6e-01])
#approx_ideal = np.array([-1.e+04,  1.e-03, -1.e+02,  1.e-07, -1.e+07, -2.e+00])
#cma
#approx_ideal = np.array([-1.e+04,  1.e-03, -1.e+02,  1.e-07, -10.e+06, -2.e+00])
#approx_nadir = np.array([-1.e+03,  1.e-02, -1.e+01,  1.e-06, -1e+06, -2.e-01])
#two_stage
#approx_ideal = np.array([-5.e+02,  1.e-03, -1.e+02,  2.e-06, -1.e+07, -5.e-01])
#approx_nadir = np.array([-5.e+01,  1.e-02, -1.e+01,  20.e-06, -1.e+06, -5.e-02])
#ldo
#approx_ideal = np.array([ 2.5e+02, -2.5e+01, -1.5e+01, -1.0e-02, -2.0e+01, -1.5e+01, -2.0e+01, -1.0e+02, -1.0e+02])
#approx_nadir = np.array([ 2.5e+03, -2.5e+00, -1.5e+00, -1.0e-03, -2.0e+00, -1.5e+00, -2.0e+00, -1.0e+01, -1.0e+01])
#gbo
approx_ideal = np.array([-1.2e+02, -4.e+08, -1.e+02,  10.e-03, -4.e+02])
approx_nadir = np.array([-6.e+01, -4.e+07, -1.e+01,  10.e-02, -4.e+01])
#dtlz
#approx_ideal = np.array([3.] + [0.]*5)
approx_ideal = np.array([200.]*6)
#approx_nadir = np.array([2000.]*6)
#approx_nadir = np.array([10.]*6)
approx_nadir = np.array([2000.]*6)
#approx_nadir = np.array([3*i for i in range(1,6+1)])
#approx_nadir = np.array([1,1,2,4,8,16])
F_all = np.clip(F_all, approx_ideal, approx_nadir)
print(approx_ideal<approx_nadir)
F_all = np.clip(F_all, approx_ideal, approx_nadir)

metric = Hypervolume(ref_point= np.array([1.1]*6),
                     norm_ref_point=False,
                     zero_to_one=True,
                     ideal=approx_ideal,
                     nadir=approx_nadir)

hv1 = []
times_x = []
sims_x = []
current_pareto = []
for i in tqdm(range(1,len(F_all),100)):
    new_pareto_indice = fast_non_dominated_sort(F_all[i:i+100])[0]
    new_pareto = F_all[np.array(new_pareto_indice)+i]
    print("len current_pareto", len(current_pareto))
    if not len(current_pareto):
        current_pareto = new_pareto
    else:
        current_pareto = np.vstack([current_pareto, new_pareto])
    current_pareto = current_pareto[fast_non_dominated_sort(current_pareto)[0]]
    print("len current_pareto", len(current_pareto))
    timestamp = times[i]
    current_time = datetime.fromtimestamp(timestamp)
    print("current time", current_time)
    delta_time = current_time - start_time
    print("delta time", delta_time)
    if len(current_pareto)>400:
        print("select representatives ...", flush=True)
        temp_pareto, _ = select_representatives(current_pareto, n_select=400)
        print("done selecting", flush=True)
    else:
        temp_pareto = current_pareto
    current_hv = metric.do(temp_pareto)
    print("current hv", current_hv)
    hv1.append(current_hv)
    sims_x.append(sims[i])
#hv2 = [metric.do(_F) for _F in hist_F2]

plt.figure(figsize=(7, 5))
plt.plot(sims_x, hv1,  color='blue', lw=0.7, label="NSGAIII")
#plt.plot(range(len(hist_F2)), hv2,  color='red', lw=0.7, label="HiMOSS")
plt.title("Convergence")
plt.xlabel("Iterations")
plt.ylabel("Hypervolume")
plt.legend()
plt.show()
