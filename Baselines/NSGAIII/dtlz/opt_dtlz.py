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
from utils import Func, run_funcs
sys.path.append(os.getenv("A2WARE_HOME")+"/Benchmarks")
from find_target import find_target
from DTLZ import DTLZ_noise
import pickle
from functools import partial
from datetime import datetime
import time

if __name__ == '__main__':
    pop_size = 150
    rand_gen = 3000
    full_gen = 3
    seed = 50
    parallel_wks = 10

    ckt = DTLZ_noise(yaml_file="dtlz3.yaml", n_var=30, n_obj=6, parallel=False)
    def eval_func_rand(x): 
        np.random.seed((int(time.time() * 1e6)  + os.getpid()) % 2**32)
        corner = np.random.choice(list(range(1000)))
        cur_specs = ckt.evaluate(x, corner=corner)
        #print("corner:", corner)
        #print("cur_specs:", cur_specs)
        #worst_F = np.max(cur_specs, axis=0)
        #worst_F = np.mean(cur_specs, axis=0) + 2*np.std(cur_specs, axis=0)
        return cur_specs
    def eval_func(x): 
        specs = ckt.evaluate(x, corner=-1)
        #worst_F = np.max(cur_specs, axis=0)
        #worst_F = np.mean(cur_specs, axis=0) + 2*np.std(cur_specs, axis=0)
        #print("cur_specs:", cur_specs)
        '''
        global_mean = np.median(specs, axis=0, keepdims=True)
        global_std = 1.4826 * np.median(np.abs(specs - global_mean), axis=0)
        global_mean = global_mean[0]
        worst_F = global_mean + 1.5 * global_std
        '''
        worst_F, pass_rate = find_target(specs, np.max(specs, axis=0), np.min(specs, axis=0))
        print("worst_F:", worst_F)
        print("pass_rate:", pass_rate)
        return worst_F

    problem = Problem(n_var=ckt.n_var, n_obj=6, n_constr=0, xl=np.zeros(ckt.n_var), xu=np.ones(ckt.n_var))
    ref_dirs = get_reference_directions("energy", 6, pop_size, seed=1)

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
            moo_chunk = run_funcs(
                Func(eval_func_rand, 0),
                X,
                parallel_wks,
            )
        else:
            # implement your evluation
            moo_chunk = run_funcs(
                Func(eval_func, 0),
                X,
                parallel_wks,
            )

        F = np.array([moo for moo in moo_chunk])
        #G = np.array([moo["cons"] for moo in moo_chunk])
        for moo in moo_chunk:
            totCnt += 1
            if n_gen >= rand_gen:
                print("here0", flush=True)
                if not len(pareto_F):
                    print("here1", flush=True)
                    pareto_F = np.array([[time.time(), totCnt] + moo.tolist()])
                else: # non-dominated
                    print("here2", flush=True)
                    print("pareto_F", pareto_F, flush=True)
                    if not np.any(np.all(pareto_F[:,2:] <= moo, axis=1)):
                        new_front = np.array([[time.time(), totCnt] + moo.tolist()])
                        pareto_F = np.vstack([pareto_F, new_front])
        np.savetxt("paretoFdtlz.txt", pareto_F)

        #static = StaticProblem(problem, F=F, G=G)
        static = StaticProblem(problem, F=ckt.clip(F))
        Evaluator().eval(static, pop)

        # returned the evaluated individuals which have been evaluated or even modified
        algorithm.tell(infills=pop)

        # do same more things, printing, logging, storing or even modifying the algorithm object
        print(algorithm.n_gen)
        if n_gen == rand_gen + full_gen - 1:
            end_time = datetime.now()

    # obtain the result objective from the algorithm
    res = algorithm.result()
    np.savetxt("resXdtlz.txt", res.X)
    np.savetxt("resFdtlz.txt", res.F)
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
