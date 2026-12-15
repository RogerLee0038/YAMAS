# -*- coding: utf-8 -*-
import numpy as np
import time
import os
from utils import Func, run_funcs
from VTSMOC import VTSMOC
import sys
sys.path.append(os.getenv("A2WARE_HOME")+"/Benchmarks")
from find_target import find_target
from test_ckt_PPAAS_mis import *
from DTLZ import DTLZ_noise


ckt = DTLZ_noise(yaml_file="dtlz3.yaml", parallel=False)
#ckt = CKT(yaml_file="cascode_miller_opamp_gf180_1000.yaml", parallel=False)
#ckt = CKT(yaml_file="ldo_cont_sky130_800.yaml", parallel=False)

dims = ckt.n_var
n_obj = 6
#n_obj = 6
#n_obj = 9

def eval_func_rand(x): 
    np.random.seed(int(time.time() * 1e6) % 2**32 + os.getpid())
    corner = np.random.choice(list(range(1000)))
    #corner = np.random.choice(list(range(1000)))
    #corner = np.random.choice(list(range(800)))
    cur_specs = ckt.evaluate(x, corner=corner)
    print("corner:", corner)
    print("cur_specs:", cur_specs)
    return cur_specs

def eval_func(x): 
    print("eval x:", x, flush=True)
    specs = ckt.evaluate(x, corner=-1)
    '''
    global_mean = np.median(specs, axis=0, keepdims=True)
    global_std = 1.4826 * np.median(np.abs(specs - global_mean), axis=0)
    global_mean = global_mean[0]
    worst_F = global_mean + 1.5 * global_std
    '''
    worst_F, _ = find_target(specs, np.max(specs, axis=0), np.min(specs, axis=0))
    print("worst_F:", worst_F, flush=True)
    return worst_F

ref_max = np.array([6.0]*n_obj)
bound = np.array([np.zeros(dims),np.ones(dims)])

totCnt = 0
randCnt = 150 # =ninits
#randCnt = 150 # =ninits
#randCnt = 200 # =ninits
fullCnt = 100*10 # iteration * batch_size
seed = 550
np.random.seed(seed)
parallel_wks = 10

def ckt_func(x):
    global totCnt

    xs = bound[0] + (bound[1] - bound[0]) * np.atleast_2d(x)  #normalize to [0,1]^d
    ys = []

    if totCnt < randCnt:
        moo_chunk = run_funcs(
            Func(eval_func_rand, 0),
            xs,
            parallel_wks,
        )
    else:
        moo_chunk = run_funcs(
            Func(eval_func, 0),
            xs,
            parallel_wks,
        )

    for moo in moo_chunk:
        totCnt += 1
        y = np.array(moo) 
        ys.append(y) 
        if totCnt > randCnt:
            pareto_F = np.loadtxt("pareto.txt")
            if not len(pareto_F):
                pareto_F = np.array([[time.time(), totCnt] + y.tolist()])
            else: # non-dominated
                pareto_F = np.atleast_2d(pareto_F)
                if not np.any(np.all(pareto_F[:,2:] <= y, axis=1)):
                    new_front = np.array([[time.time(), totCnt] + y.tolist()])
                    print("new_front:", new_front, flush=True)
                    pareto_F = np.vstack([pareto_F, new_front])

            np.savetxt("pareto.txt", pareto_F)
    ys = np.array(ys)
    ys = ckt.clip(ys)
    print("totCnt:", totCnt, flush=True)
    return ys

if os.path.exists('pareto.txt'):
    os.remove('pareto.txt')
open("pareto.txt", "a").close()
    
lb = np.zeros(dims)
ub = np.ones(dims)
iteration = 100

f = ckt_func
n_objs = n_obj
n_cons = 0
# ninits should be larger than comb(H+n_objs-1, n_objs-1)
# but should be less than leaf_size
# set H=4,3,2... in VTSMOC/TreeNode.py
ninits = 150 #dtlz H=4 n_objs=6 150>126 
#ninits = 150 #cma H=4 n_objs=6 150>126 
#ninits = 200 #ldo H=3 n_objs=9 200>165
#n_eqcons = 0
batch_size=10
acq_func = 'PPFI'
expansion_factor = 0.0

optimizer = VTSMOC(
                   lb,              # the lower bound of each problem dimensions
                   ub,              # the upper bound of each problem dimensions
                   dims,          # the problem dimensions
                   f,               # function object to be optimized
                   n_objs,
                   n_cons,
                   #n_eqcons,
                   ninits,      # the number of random samples used in initializations 
                   iteration,    # maximal iteration to evaluate f(x)
                   batch_size,
                   ref_max,
                   leaf_size = 200,  # tree leaf size
                   #leaf_size = 200,  # tree leaf size
                   #leaf_size = 250,  # tree leaf size
                   kernel_type = 'Matern',   # kernel for GP model
                   acq_func = acq_func,
                   expansion_factor = expansion_factor,
                   use_cuda = False,     #train GP on GPU
                   set_greedy = False    # greedy setting
                   )

optimizer.search()

#print(RoverTrajectory(0.9*np.random.randn(dim)))
