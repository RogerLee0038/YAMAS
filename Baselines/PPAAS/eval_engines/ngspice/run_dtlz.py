import numpy as np
import os
import sys
sys.path.append(os.getenv("A2WARE_HOME") + "/Benchmarks")
from DTLZ import DTLZ_noise

class run_dtlz(DTLZ_noise):

    def __init__(self, yaml_file='dtlz3.yaml', *args, **kwargs):
        print("init run_dtlz", flush=True)
        super().__init__(yaml_file=yaml_file, scale=0.0)

    def __call__(self, fpath):
        #ckt = DTLZ_noise(yaml_file='dtlz4.yaml')
        #print("fpath:", fpath, flush=True)
        with open(fpath, 'r') as handler:
            lines = handler.readlines()
        xs = []
        for line in lines:
            if line.startswith(".param"):
                x_str = line.strip().split("=")[-1]
                xs.append(float(x_str))
            if line.startswith(".seed"):
                corner_str = line.strip().split()[-1]
                corner = int(corner_str)
                #print("corner_str", corner_str)
                #print("corner", corner, flush=True)
        specs = self.evaluate(np.array(xs), corner=corner)
        result_path = "/".join(fpath.split('/')[:-1]) + "/result"
        with open(result_path, 'w') as handler:
            for i in range(0,6):
                print(f"obj{i+1} = {specs[i]}", file=handler)
        return "done"

    def close(self):
        pass
                
