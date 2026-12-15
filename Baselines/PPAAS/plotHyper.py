import numpy as np
from pymoo.indicators.hv import Hypervolume
from pymoo.util.nds.fast_non_dominated_sort import fast_non_dominated_sort
import pickle
import matplotlib
from matplotlib import pyplot as plt
from tqdm import tqdm
from datetime import datetime
import os
cpu_lim = 1
os.environ ['OMP_NUM_THREADS'] = str(cpu_lim)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_lim)
os.environ ['MKL_NUM_THREADS'] = str(cpu_lim)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_lim)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_lim)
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

def unique_rows_keep_first(a):
    _, idx = np.unique(a[:,2:], axis=0, return_index=True)
    idx = np.sort(idx)   # keep original order
    return a[idx]

with_eval = False

with open(f"./time.txt") as handler:
    lines = handler.readlines()
    start_timestamp = float(lines[0].split()[-1])
    start_time = datetime.fromtimestamp(start_timestamp)
    if with_eval:
        end_timestamp = float(lines[1].split()[-1])
        end_time = datetime.fromtimestamp(end_timestamp)

if with_eval:
    with open(f"./time_eval.txt") as handler:
        eval_start_timestamp = float(handler.readlines()[0].split()[-1])
        eval_start_time = datetime.fromtimestamp(eval_start_timestamp)
        #print("start time", start_time)
F_mask = np.array([False]*6)
#F_mask = np.array([True,False,True,False,True,True])
#F_mask = np.array([False,True,True,True,True,True,True,True,True])
#F_mask = np.array([True,True,True,False,True])
#F_mask = np.array([True,True,True,False,True])
#F_mask = np.array([False,True])
#F_mask = np.array([True,True,False,False,False])

all_data = np.loadtxt(f"./wandb_results/pareto_fronts.txt")
all_data = unique_rows_keep_first(all_data)
times = all_data[:,0]
sims = all_data[:,1]
F_all = all_data[:,2:]
F_all[:,F_mask] *= -1

if with_eval:
    eval_all_data = np.atleast_2d(np.loadtxt(f"./wandb_results_eval/pareto_fronts.txt"))
    eval_all_data = unique_rows_keep_first(eval_all_data)
    eval_times = eval_all_data[:,0]
    eval_sims = eval_all_data[:,1]
    eval_F_all = eval_all_data[:,-2:]
    eval_F_all[:,F_mask] *= -1
else:
    eval_F_all = []
#print(F_all)
#approx_ideal = np.array([-5.5e+03,  3.0e-03, -9.0e+01,  1.5e-07, -6.0e+06, -1.6e+00])
#approx_nadir = np.array([-5.5e+02,  3.0e-02, -9.0e+00,  1.5e-06, -6.0e+05, -1.6e-01])
#cma
approx_ideal = np.array([-1.e+04,  1.e-03, -1.e+02,  1.e-07, -1.e+07, -2.e+00])
approx_nadir = np.array([-1.e+03,  1.e-02, -1.e+01,  1.e-06, -1.e+06, -2.e-01])
#ldo
approx_ideal = np.array([ 2.5e+02, -2.5e+01, -1.5e+01, -1.0e-02, -2.0e+01, -1.5e+01, -2.0e+01, -1.0e+02, -1.0e+02])
approx_nadir = np.array([ 2.5e+03, -2.5e+00, -1.5e+00, -1.0e-03, -2.0e+00, -1.5e+00, -2.0e+00, -1.0e+01, -1.0e+01])
#gbo
approx_ideal = np.array([-1.1e+02, -10.e+08, -1.e+02,  1.e-02, -20.e+02])
approx_nadir = np.array([-9.e+01, -10.e+07, -1.e+01,  5.e-01, -2.e+02])
#dtlz
approx_ideal = np.array([200.] * 6)
approx_nadir = np.array([2000.] * 6)
#sh
#approx_ideal = np.array([2.e-02, -80.])
#approx_nadir = np.array([1., -50.])
#pre_amp
#approx_ideal = np.array([-20., -10.e+09, 100e-6, 0.0001, 100e-6])
#approx_nadir = np.array([-10., -10.e+08, 1000e-6, 0.005, 1000e-6])

F_all = np.clip(F_all, approx_ideal, approx_nadir)
if with_eval:
    eval_F_all = np.clip(eval_F_all, approx_ideal, approx_nadir)

metric = Hypervolume(ref_point= np.array([1.1]*6),
                     norm_ref_point=False,
                     zero_to_one=True,
                     ideal=approx_ideal,
                     nadir=approx_nadir)
hv1 = []
times_x = []
sims_x = []
current_pareto = []
step_length = max(1, 10 ** (len(str(len(F_all)+len(eval_F_all))) - 2))
print("total number of points:", len(F_all)+len(eval_F_all))
print("step length:", step_length, flush=True)
for i in tqdm(range(0,len(F_all), step_length)):
    print("current index:", i + step_length)
    new_pareto_indice = fast_non_dominated_sort(F_all[i:i+step_length])[0]
    new_pareto = F_all[np.array(new_pareto_indice)+i]
    #print("len current_pareto", len(current_pareto))
    if not len(current_pareto):
        current_pareto = new_pareto
    else:
        current_pareto = np.vstack([current_pareto, new_pareto])
    current_pareto = current_pareto[fast_non_dominated_sort(current_pareto)[0]]
    print("len current_pareto", len(current_pareto))
    timestamp = times[i]
    current_time = datetime.fromtimestamp(timestamp)
    print("current time", current_time)
    print("start time", start_time)
    delta_time = current_time - start_time
    print("delta time", delta_time)
    times_x.append(delta_time.total_seconds())
    if len(current_pareto)>150:
        print("select representatives ...", flush=True)
        temp_pareto, _ = select_representatives(current_pareto, n_select=100)
        print("done selecting", flush=True)
    else:
        temp_pareto = current_pareto
    current_hv = metric.do(temp_pareto)
    print("current hv", current_hv)
    hv1.append(current_hv)
    print("total_sims:", sims[i], flush=True)
    sims_x.append(sims[i])

if with_eval:
    for i in tqdm(range(0,len(eval_F_all), step_length)):
        print("current index:", i + step_length)
        new_pareto_indice = fast_non_dominated_sort(eval_F_all[i:i+step_length])[0]
        new_pareto = eval_F_all[np.array(new_pareto_indice)+i]
        #print("len current_pareto", len(current_pareto))
        if not len(current_pareto):
            current_pareto = new_pareto
        else:
            current_pareto = np.vstack([current_pareto, new_pareto])
        current_pareto = current_pareto[fast_non_dominated_sort(current_pareto)[0]]
        print("len current_pareto", len(current_pareto))
        timestamp = eval_times[i]
        current_time = datetime.fromtimestamp(timestamp)
        print("current time", current_time)
        print("eval start time", eval_start_time)
        print("start time", start_time)
        print("end time", end_time)
        delta_time = (current_time - eval_start_time) + (end_time - start_time)
        print("delta time", delta_time)
        times_x.append(delta_time.total_seconds())
        current_hv = metric.do(current_pareto)
        print("current hv", current_hv)
        hv1.append(current_hv)
        total_sims = eval_sims[i] + sims[-1]
        print("total_sims:", total_sims)
        sims_x.append(total_sims)

plt.figure(figsize=(7, 5))
plt.plot(range(len(sims_x)), hv1,  color='blue', lw=0.7, label="PPAAS")
#plt.plot(range(len(hist_F2)), hv2,  color='red', lw=0.7, label="HiMOSS")
plt.title("Convergence")
plt.xlabel("Iterations")
plt.ylabel("Hypervolume")
plt.legend()
plt.show()
