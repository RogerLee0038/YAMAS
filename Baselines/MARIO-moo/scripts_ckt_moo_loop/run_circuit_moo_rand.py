import sys
import os
import multiprocessing as mp
# We must import this explicitly, it is not imported by the top-level
# multiprocessing module.
import multiprocessing.pool
import numpy as np
#from mbobyqa import fun_mbobyqa
#from mlbfgsb import fun_mlbfgsb
from mpycma import fun_mpycma
#from mpycma_noise import fun_mpycma_noise
#from mDE import fun_mDE
#from mABBO import fun_mABBO
#from mShiwa import fun_mShiwa
#from mturbo import fun_mturbo
from mturbo_at import fun_mturbo_at
#from mOnePlusOne import fun_mOnePlusOne
#from mPSO import fun_mPSO
#from mRandomSearch import fun_mRandomSearch
#from mTBPSA import fun_mTBPSA
#from mneldermead import fun_mneldermead
#from mpyneldermead import fun_mpyneldermead
#from mDIRECT import fun_mDIRECT
#from mVTS import fun_mVTS
#from mpyVTS import fun_mpyVTS
from mpybobyqa import fun_mpybobyqa
from feedback_moo import fun_feedback
from utils import transform, retransform
import tomli
import copy
import pickle
import time
sys.path.append(os.getenv("A2WARE_HOME")+"/Benchmarks")
from find_target import find_target
from test_ckt_PPAAS_noise import ckt_loop, CKT

class NoDaemonProcess(mp.Process):
    # make 'daemon' attribute always return False
    @property
    def daemon(self):
        return False
    @daemon.setter
    def daemon(self, val):
        pass

# We sub-class multiprocessing.pool.Pool instead of multiprocessing.Pool
# because the latter is only a wrapper function, not a proper class.
class NoDaemonProcessPool(mp.pool.Pool):
    def Process(self, *args, **kwds):
        proc = super(NoDaemonProcessPool, self).Process(*args, **kwds)
        proc.__class__ = NoDaemonProcess
        return proc

def process_run(func, args):
    result = func(*args)
    print("{} says that {} done".format(
        mp.current_process().name,
        func.__name__)
    )
    return result

def process_runstar(args):
    return process_run(*args)

if __name__ == '__main__':
    start_time = time.time()
    with open("conf.toml", "rb") as f:
        toml_dict = tomli.load(f)
    algo_list = toml_dict["algorithm"]["algo_list"]
    num_worker_list = toml_dict["algorithm"]["num_worker_list"]
    together = toml_dict["algorithm"]["together"]
    seed = toml_dict["algorithm"]["seed"]
    func_name = toml_dict['target']["func_name"]
    #in_dim = toml_dict['target']["in_dim"]
    func_sleep = toml_dict['target']["func_sleep"]
    ref_dir = toml_dict['target']["ref_dir"]
    # rotation = toml_dict['target']["rotation"]
    # n_blocks = toml_dict['target']["n_blocks"]
    # uv_factor = toml_dict['target']["uv_factor"]
    pareto_file = toml_dict['target']['pareto_file']
    assert pareto_file != "None"
    #inits_file = toml_dict['target']['inits_file']
    inits = []

    obj_func = ckt_loop
    in_dim = int(func_name.split('-')[-1])
    func_name = func_name.split('-')[0]
    num_corners = int(func_name.split('_')[-1])
    print(f"func_name: {func_name}, in_dim: {in_dim}, num_corners: {num_corners}", flush=True)
    np.random.seed(seed)
    # rand_init = obj_func.init
    # rand_init = np.random.random(in_dim)
    rand_init = np.ones(in_dim) * 0.5
    # rand_init = obj_func.init
    # here real means 0 to 1
    bounds_lower = np.array([0] * in_dim)
    bounds_upper = np.array([1] * in_dim)
    #x_real = transform(rand_init, bounds_lower, bounds_upper)
    #ref_start = obj_func(x_real)
    ref_start = 1e30

    budget_factor = toml_dict['strategy']["budget_factor"]
    pass_percent = toml_dict['strategy']["pass_percent"]
    pass_divide = toml_dict['strategy']["pass_divide"]
    update_num_workers = toml_dict['strategy']["update_num_workers"]
    using_portfolio = toml_dict['strategy']["using_portfolio"]


    databases = []
    #results = []
    algo_num = len(algo_list)
    tot_num_workers = sum(num_worker_list)
    budget = (in_dim + 1) * budget_factor
    timebound = budget * func_sleep * 3
    assert timebound > 0
    # If func_sleep above is very large, then processes are approximately syncronized 
    # Now set func_sleep_ckt to 0 for circuits
    func_sleep_ckt = 0
    if algo_num == 1: # together makes no sense
        raise
    elif not together:
        raise
    else:
        algo_name = "Plus".join(algo_list) + "_".join([str(i) for i in num_worker_list])
        seed_list = [seed+i for i in range(algo_num)]
        pipe_list = [mp.Pipe() for _ in range(algo_num)]
        pconn_list = [pipe[0] for pipe in pipe_list]
        cconn_list = [pipe[1] for pipe in pipe_list]
        unique_algo_list = ["{}_{}".format(index, algo) for index, algo in enumerate(algo_list)]
        opt_list = zip(algo_list, seed_list, num_worker_list, cconn_list, unique_algo_list)

        PROCESSES = algo_num + 1
        print('Creating pool with %d processes\n' % PROCESSES)
        TASKS = [
                    (
                        globals()["fun_"+opt[0]], 
                        ( 
                         rand_init, 
                         in_dim, 
                         bounds_lower, 
                         bounds_upper, 
                         func_sleep_ckt, 
                         budget, 
                         opt[1], 
                         opt[2], 
                         inits, 
                         opt[3],
                         None)
                    ) 
                    for opt in opt_list
                ] + \
                [
                    (
                        fun_feedback, 
                        (obj_func, func_name, ref_dir, num_corners, unique_algo_list, num_worker_list, pconn_list, in_dim, budget, pass_percent, pass_divide, seed, rand_init, ref_start, func_sleep, update_num_workers, using_portfolio)
                    )
                ]
        print('Ordered results using pool.map() --- will block till complete:')
        pool = NoDaemonProcessPool(PROCESSES)
        try:
            databases.extend(pool.map(process_runstar, TASKS))
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
        best_one, best_record = databases[-1]
    end_time = time.time()
    elapsed_time = end_time - start_time

    for index, (algo, num_workers) in enumerate(zip(algo_list, num_worker_list)):
        with open("database_{}_{}_{}.pkl".format(index, algo, num_workers), "wb") as f:
            pickle.dump(databases[index], f)

    # Get spec by the best_one
    ckt = CKT(yaml_file=func_name+'.yaml', num_process=10, parallel=True)
    try:
        specs = ckt.evaluate(best_record['candidate_value'], corner=-1)
    finally:
        ckt.close()
    print("best x:", best_record['candidate_value'])
    print("specs:", specs)
    spec, _ = find_target(specs, np.max(specs, axis=0), np.min(specs, axis=0))
    if not os.path.exists(pareto_file):
        pareto_fronts = np.array([[time.time()] + spec.tolist()])
        np.savetxt(pareto_file, pareto_fronts)
    else:
        new_front = np.array([[time.time()] + spec.tolist()])
        pareto_fronts = np.loadtxt(pareto_file)
        pareto_fronts = np.vstack([pareto_fronts, new_front])
        np.savetxt(pareto_file, pareto_fronts)
    loss =  best_one
    result = {"func_name": func_name + str(in_dim), 
              "dimension": in_dim, 
              "loss": best_one, 
              #"elapsed_budget": budget, 
              "budget_factor": budget_factor, 
              "elapsed_budget": budget*tot_num_workers, 
              "elapsed_time": elapsed_time, 
              "error": "",
              #"pseudotime": "",
              "num_objectives": 1}
    optim_setting = {#"budget": budget, 
                     #"num_workers": 1, 
                     "budget": budget*tot_num_workers,
                     "num_workers": tot_num_workers, 
                     "batch_mode": True, 
                     "optimizer_name": algo_name}
    summary = dict(result, seed=seed)
    #summary.update(obj_func.descriptors)
    summary.update(optim_setting)
    with open("summary.pkl", "wb") as f:
        pickle.dump(summary, f)
    open("finish", "a").close()
    print("run_circuit_moo_rand.py done")
