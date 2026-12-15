# -*- coding: utf-8 -*-
import numpy as np
import time
import os
from VTSMOC import VTSMOC
import sys
sys.path.append(os.getenv("A2WARE_HOME")+"/Benchmarks")
from test_ckt_PPAAS_mis import ckt_loop
from multiprocessing import Process, Pipe


parallel_wks = 10
workers = []
pipes = []
for i in range(parallel_wks):
    parent_conn, child_conn = Pipe()
    p = Process(target=ckt_loop, args=(child_conn,), kwargs={'yaml_file':'gbo_test_500.yaml', 'parallel':False,})
    p.start()
    workers.append(p)
    pipes.append(parent_conn)

def eval_func_rand(pop_X): # pop_X length popsize % parallel_wks == 0
    global reCnt
    chunks = [pop_X[i:i+parallel_wks] for i in range(0, len(pop_X), parallel_wks)]
    pop_results = []
    for X in chunks:
        np.random.seed((int(time.time() * 1e6)  + os.getpid()) % 2**32)
        corners = [np.random.choice(list(range(500))) for _ in range(parallel_wks)]
        for i,pipe in enumerate(pipes):
           pipe.send((i, X[i], corners[i])) 
        results = [None] * parallel_wks
        for pipe in pipes:
            task_id, cur_specs = pipe.recv()
            results[task_id] = cur_specs
            print("corner:", corners[task_id])
            print("cur_specs:", cur_specs)
        pop_results += results
    return pop_results
def eval_func(pop_X):  # pop_X length popsize % parallel_wks == 0
    chunks = [pop_X[i:i+parallel_wks] for i in range(0, len(pop_X), parallel_wks)]
    pop_results = []
    for X in chunks:
        for i,pipe in enumerate(pipes):
           pipe.send((i, X[i], -1)) 
        results = [None] * parallel_wks
        for pipe in pipes:
            task_id, specs = pipe.recv()
            #print("task_id:", task_id, flush=True)
            #print("specs:", specs, flush=True)
            global_mean = np.median(specs, axis=0, keepdims=True)
            global_std = 1.4826 * np.median(np.abs(specs - global_mean), axis=0)
            global_mean = global_mean[0]
            worst_F = global_mean + 1.5 * global_std
            print("worst_F:", worst_F, flush=True)
            results[task_id] = worst_F
        pop_results += results
    return pop_results



totCnt = 0
randCnt = 120 # ninits
fullCnt = 100*10 #iteration * batch_size
seed = 500
np.random.seed(seed)

def ckt_func(x):
    global totCnt

    xs = bound[0] + (bound[1] - bound[0]) * np.atleast_2d(x)  #normalize to [0,1]^d
    ys = []

    if totCnt < randCnt:
        moo_chunk = eval_func_rand(xs)
    else:
        moo_chunk = eval_func(xs)

    for x, moo in zip(xs, moo_chunk):
        totCnt += 1
        y = np.array(moo) 
        ys.append(y) 
        if totCnt > randCnt:
            pareto_F = np.loadtxt("pareto.txt")
            pareto_X = np.loadtxt("pareto_X_gbo.txt")
            if not len(pareto_F):
                pareto_F = np.array([[time.time(), totCnt] + y.tolist()])
                pareto_X = x
            else: # non-dominated
                pareto_F = np.atleast_2d(pareto_F)
                pareto_X = np.atleast_2d(pareto_X)
                if not np.any(np.all(pareto_F[:,2:] <= y, axis=1)):
                    new_front = np.array([[time.time(), totCnt] + y.tolist()])
                    print("new_front:", new_front, flush=True)
                    pareto_F = np.vstack([pareto_F, new_front])
                    pareto_X = np.vstack([pareto_X, x])

            np.savetxt("pareto.txt", pareto_F)
            np.savetxt("pareto_X_gbo.txt", pareto_X)
    ys = np.array(ys)
    ys = np.clip(ys, [-1.1e+02, -10.0e+08, -1.0e+02, 1.0e-02, -20.0e+02], None)
    #print('ys = ',ys)
    print("totCnt:", totCnt, flush=True)
    return ys


#if os.path.exists('result.csv'):
#    os.remove('result.csv')
if os.path.exists('pareto.txt'):
    os.remove('pareto.txt')
open("pareto.txt", "a").close()
if os.path.exists('pareto_X_gbo.txt'):
    os.remove('pareto_X_gbo.txt')
open("pareto_X_gbo.txt", "a").close()
    


dims = 20
n_obj = 5
ref_max = np.array([6.0]*n_obj)
bound = np.array([np.zeros(dims),np.ones(dims)])
#dims = 200
lb = np.zeros(dims)
ub = np.ones(dims)
iteration = 100

#n_init = 50

#f = DTLZ2
f = ckt_func
n_objs = n_obj
n_cons = 0
# ninits should be larger than comb(H+n_objs-1, n_objs-1)
# but should be less than leaf_size
# set H=4,3,2... in VTSMOC/TreeNode.py
ninits = 120 #gbo H=4 n_objs=5 120>70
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
                   kernel_type = 'Matern',   # kernel for GP model
                   acq_func = acq_func,
                   expansion_factor = expansion_factor,
                   use_cuda = False,     #train GP on GPU
                   set_greedy = False    # greedy setting
                   )

optimizer.search()

for pipe in pipes:
    pipe.send('STOP')
for p in workers:
    p.join()

#print(RoverTrajectory(0.9*np.random.randn(dim)))
