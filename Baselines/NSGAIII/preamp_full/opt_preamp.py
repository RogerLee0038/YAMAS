import numpy as np
import os

from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.evaluator import Evaluator
from pymoo.core.problem import Problem
from pymoo.core.termination import NoTermination
from pymoo.problems.static import StaticProblem
from pymoo.util.ref_dirs import get_reference_directions

#from pymoo.problems.dynamic.df import DF1
import sys
from multiprocessing import Process, Pipe
sys.path.append(os.getenv("A2WARE_HOME")+"/Benchmarks")
from test_ckt_PPAAS_mis import ckt_loop
import pickle
import time
from datetime import datetime

if __name__ == '__main__':
    pop_size = 100
    rand_gen = 0
    full_gen = 15
    seed = 50
    parallel_wks = 10

    #ckt = CKT(yaml_file="gbo_500.yaml", parallel=False)
    workers = []
    pipes = []
    for i in range(parallel_wks):
        parent_conn, child_conn = Pipe()
        p = Process(target=ckt_loop, args=(child_conn,), kwargs={'yaml_file':'pre_amp_500.yaml', 'parallel':False,})
        p.start()
        workers.append(p)
        pipes.append(parent_conn)
    def eval_func_rand(pop_X): # pop_X length popsize % parallel_wks == 0
        global totCnt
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
                print("cur_params_01:", X[task_id])
                print("corner:", corners[task_id])
                print("cur_specs:", cur_specs, flush=True)
            for moo in results:
                totCnt += 1
            pop_results += results
        return pop_results
    def eval_func(pop_X):  # pop_X length popsize % parallel_wks == 0
        global totCnt
        global pareto_F
        global pareto_X
        chunks = [pop_X[i:i+parallel_wks] for i in range(0, len(pop_X), parallel_wks)]
        pop_results = []
        for X in chunks:
            for i,pipe in enumerate(pipes):
               pipe.send((i, X[i], -1)) 
            results = [None] * parallel_wks
            for pipe in pipes:
                task_id, specs = pipe.recv()
                print("cur_params_01:", X[task_id])
                #print("task_id:", task_id, flush=True)
                #print("specs:", specs, flush=True)
                global_mean = np.median(specs, axis=0, keepdims=True)
                global_std = 1.4826 * np.median(np.abs(specs - global_mean), axis=0)
                global_mean = global_mean[0]
                worst_F = global_mean + 1.5 * global_std
                print("global_mean:", global_mean)
                print("global_std:", global_std)
                print("worst_F:", worst_F, flush=True)
                results[task_id] = worst_F

            for rowX, moo in zip(X, results):
                totCnt += 1
                if not len(pareto_F):
                    pareto_F = np.array([[time.time(), totCnt] + moo.tolist()])
                    pareto_X = np.atleast_2d(rowX)
                else: # non-dominated
                    if not np.any(np.all(pareto_F[:,2:] <= moo, axis=1)):
                        new_front = np.array([[time.time(), totCnt] + moo.tolist()])
                        pareto_F = np.vstack([pareto_F, new_front])
                        pareto_X = np.vstack([pareto_X, np.atleast_2d(rowX)])
            np.savetxt("paretoFpreamp.txt", pareto_F)
            np.savetxt("paretoXpreamp.txt", pareto_X)

            pop_results += results

        return pop_results

    problem = Problem(n_var=24, n_obj=5, n_constr=0, xl=np.zeros(24), xu=np.ones(24))
    ref_dirs = get_reference_directions("energy", 5, pop_size, seed=1)

    # create the algorithm object
    algorithm = NSGA3(pop_size=pop_size, ref_dirs=ref_dirs)

    # let the algorithm object never terminate and let the loop control it
    termination = NoTermination()

    # create an algorithm object that never terminates
    algorithm.setup(problem, termination=termination)

    # fix the random seed manually
    np.random.seed(seed)

    # until the algorithm has no terminated
    pareto_F = []
    pareto_X = []
    totCnt = 0
    for n_gen in range(rand_gen + full_gen):
        if n_gen == rand_gen:
            start_time = datetime.now()
        # ask the algorithm for the next solution to be evaluated
        pop = algorithm.ask()

        # get the design space values of the algorithm
        X = pop.get("X")

        if n_gen < rand_gen:
            # implement your evluation
            moo_chunk = eval_func_rand(X)
        else:
            # implement your evluation
            moo_chunk = eval_func(X)

        F = np.array([moo[:5] for moo in moo_chunk])
        #G = np.array([moo["cons"] for moo in moo_chunk])

        #static = StaticProblem(problem, F=F, G=G)
        static = StaticProblem(problem, F=np.clip(F, [-20., -10.e+09, 100e-6, 0.0001, 100e-6], None))
        Evaluator().eval(static, pop)

        # returned the evaluated individuals which have been evaluated or even modified
        algorithm.tell(infills=pop)

        # do same more things, printing, logging, storing or even modifying the algorithm object
        print(algorithm.n_gen)
        if n_gen == rand_gen + full_gen - 1:
            end_time = datetime.now()

    # obtain the result objective from the algorithm
    res = algorithm.result()
    for pipe in pipes:
        pipe.send('STOP')
    for p in workers:
        p.join()
    np.savetxt("resXpreamp.txt", res.X)
    np.savetxt("resFpreamp.txt", res.F)
    #np.savetxt("resPopXgbo.txt", res.pop.get('X'))
    #np.savetxt("resPopFgbo.txt", res.pop.get('F'))

    # calculate a hash to show that all executions end with the same result
    print("hash", res.F.sum())
    print("full evaluation time:", end_time - start_time)

    '''
    from pymoo.visualization.scatter import Scatter
    plot = Scatter(tight_layout=True)
    plot.add(res.F, s=10)
    #plot.add(res.F[0], s=30, color="red")
    plot.show()
    '''
