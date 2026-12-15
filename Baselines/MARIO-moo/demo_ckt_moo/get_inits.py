import numpy as np
import os
import sys
sys.path.append("..")
from scripts_ckt_moo.utils import Func, run_funcs
sys.path.append(os.getenv("A2WARE_HOME")+"/Benchmarks")
from test_ckt_PPAAS_mis import *
from DTLZ import DTLZ_noise
import pickle
import time
from datetime import datetime

if __name__ == '__main__':
    use_rand = True
    ckt = DTLZ_noise(yaml_file="dtlz3.yaml")
    #ckt = CKT(yaml_file="cascode_miller_opamp_gf180_1000.yaml")
    #ckt = CKT(yaml_file="ldo_cont_sky130_800.yaml")

    if use_rand:
        all_X = np.random.rand(500,30)
        #all_X = np.random.rand(500,10)
        #all_X = np.random.rand(500,13)
        output_file = "inits_rand.pkl"
        time_file = "time_inits_rand.txt"
        def eval_func_rand(x, index): 
            np.random.seed(int(time.time() * 1e6 + os.getpid()) % 2**32)
            corner = np.random.choice(list(range(1000)))
            #corner = np.random.choice(list(range(1000)))
            #corner = np.random.choice(list(range(800)))
            cur_specs = ckt.evaluate(x, corner=corner)
            print("corner:", corner)
            print("cur_specs:", cur_specs)
            return cur_specs
    else:
        all_X = []
        output_file = "inits.pkl"
        time_file = "time_inits.txt"
        def eval_func(x, index): 
            cur_specs = ckt.evaluate(x, corner=-1)
            worst_F = np.mean(cur_specs, axis=0) + 1.5*np.std(cur_specs, axis=0)
            print("worst_F:", cur_specs)
            return worst_F

    all_F = []
    i = 0
    totCnt = 0
    start_time = datetime.now()
    while(i<len(all_X)):
        X = all_X[i:i+10]
        print(i)
        if use_rand:
            moo_chunk, totCnt = run_funcs(
                Func(eval_func_rand, 0),
                X,
                10,
                totCnt
            )
        else:
            moo_chunk, totCnt = run_funcs(
                Func(eval_func, 0),
                X,
                10,
                totCnt
            )
        all_F.extend([moo for moo in moo_chunk])
        i += 10
    end_time = datetime.now()

    with open(output_file, "wb") as handler:
        pickle.dump([np.array(all_X), np.array(all_F)], handler)
    with open(time_file, "w") as handler:
        handler.write(f"time for inits: {end_time - start_time}\n")

