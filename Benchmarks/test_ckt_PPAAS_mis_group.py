import gymnasium
from gymnasium import spaces
import numpy as np
import random
from collections import OrderedDict
import yaml
import yaml.constructor
import os
import pickle
import pdb
from abc import ABC, abstractmethod
import sys
sys.path.insert(0, os.getenv("A2WARE_HOME")+"/Baselines/PPAAS")
from eval_engines.util.core import *
from eval_engines.ngspice.test_circuit import *
import copy

#way of ordering the way a yaml file is read
class OrderedDictYAMLLoader(yaml.Loader):
    """
    A YAML loader that loads mappings into ordered dictionaries.
    """

    def __init__(self, *args, **kwargs):
        yaml.Loader.__init__(self, *args, **kwargs)

        self.add_constructor(u'tag:yaml.org,2002:map', type(self).construct_yaml_map)
        self.add_constructor(u'tag:yaml.org,2002:omap', type(self).construct_yaml_map)

    def construct_yaml_map(self, node):
        data = OrderedDict()
        yield data
        value = self.construct_mapping(node)
        data.update(value)

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            self.flatten_mapping(node)
        else:
            raise yaml.constructor.ConstructorError(None, None,
                                                    'expected a mapping node, but found %s' % node.id, node.start_mark)

        mapping = OrderedDict()
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            value = self.construct_object(value_node, deep=deep)
            mapping[key] = value
        return mapping

########################################
class CKT():

    def __init__(self, yaml_file="comparator_gf180.yaml", parallel=True, num_process=10, ref_dir=None):
        self.path = os.getenv("A2WARE_HOME") + "/Baselines/PPAAS"
        #CIR_YAML = path+'/eval_engines/ngspice/ngspice_inputs/yaml_files/ldo_sky130.yaml'
        #CIR_YAML = path+'/eval_engines/ngspice/ngspice_inputs/yaml_files/two_stage_opamp_gf180.yaml'
        #CIR_YAML = path+'/eval_engines/ngspice/ngspice_inputs/yaml_files/cascode_miller_opamp_gf180.yaml'
        self.CIR_YAML = self.path + f'/eval_engines/ngspice/ngspice_inputs/yaml_files/{yaml_file}'
        self.ref_dir = ref_dir
        self.parallel = parallel

        with open(self.CIR_YAML, 'r') as f:
            self.yaml_data = yaml.load(f, OrderedDictYAMLLoader)

        
        # param array
        self.params = self.yaml_data['params']
        self.prec_params = self.yaml_data['prec_params']
        self.init_params = self.yaml_data['init_params']
        self.n_var = len(self.params)
        self.params_id = list(self.params.keys())
        self.params_range = list(self.params.values())
        #print(list(params.keys()))
        #print(list(params.values()))

        self.specs = self.yaml_data['target_specs']
        self.specs = OrderedDict(sorted(self.specs.items(), key=lambda k: k[0]))
        self.specs_id = sorted(list(self.specs.keys()))

        self.nadir_point = []
        self.ideal_point = []
        for specid, t_specval in zip(self.specs_id, self.specs.values()):
            specval = [float(v) for v in t_specval]
            if(specid[-3:] == 'min'):
                self.nadir_point.append(specval[0]*-1.0)
                self.ideal_point.append(specval[1]*-1.0)
            elif(specid[-3:] == 'max'):
                self.nadir_point.append(specval[1])
                self.ideal_point.append(specval[0])
            else:
                raise
        self.nadir_point = np.array(self.nadir_point)
        self.ideal_point = np.array(self.ideal_point)
        print("!!!", self.nadir_point)
        print("!!!", self.ideal_point)
        self.zero_point = np.zeros_like(self.ideal_point)
            

        #initialize sim environment
        self.n_corners = 0 
        self.sim_envs = []
        all_netlists = []
        for group in self.yaml_data['dsn_netlist']:
            all_netlists.append(group)
            self.n_corners += 1
        #    for design_netlist in group:
        #        all_netlists.append(design_netlist)
        #        self.sim_envs.append(CircuitClass(yaml_path=self.CIR_YAML, path=self.path, design_netlists=[design_netlist], num_process=num_process, parallel=False))
        #        self.n_corners += 1
        self.full_sim_env = CircuitClass(yaml_path=self.CIR_YAML, path=self.path, design_netlists=all_netlists, num_process=num_process, parallel=self.parallel)
        
    def transform(self, cur_params_01):
        xs = []
        for x_01, x_range in zip(cur_params_01, self.params_range):
            x = x_01 * (x_range[1] - x_range[0]) + x_range[0]
            xs.append(x)
        return np.array(xs)

    def update(self, cur_params, corner=0):
        sim_env = self.full_sim_env

        #print("cur_params: ", cur_params)
        params_dict = OrderedDict(list(zip(self.params_id, cur_params)))
        #print("in update, params_dict", params_dict, flush=True)
        #print("in update, params_dict", params_dict, flush=True)
        states, specs, infos = sim_env.run(params_dict, corner=corner)
        cur_specs = []
        texts = []
        for i, spec in enumerate(specs):
            text = spec.pop("text", "")
            texts.append(text)
            cur_spec = OrderedDict(sorted(spec.items(), key=lambda k:k[0]))
            cur_specs.append(np.array(list(cur_spec.values())))
            #if i==0:
            #    print("cur_spec keys:\n", cur_spec.keys())
            #print(f"number {i} of corners")
            #print("cur_spec values:\n", cur_spec.values())
        return np.array(cur_specs), texts

    def analyze_specs(self, cur_specs, mini=True):
        cur_specs = np.array(cur_specs)
        all_specs = copy.deepcopy(cur_specs)

        if not mini:
            for i in range(len(self.specs_id)):
                if(self.specs_id[i][-3:] == 'min'): # min worse, max is better, -1 for argmax worst
                    cur_specs[:,i] = cur_specs[:,i]*-1.0

        worst_idx = np.argmax(cur_specs, axis=0)
        cur_spec = all_specs[worst_idx, np.arange(len(worst_idx))]
        if len(cur_specs) > 1:
            corner_norm_std = np.sqrt(np.mean((all_specs[1:]/all_specs[0]-1)**2))
            corner_norm_std = np.clip(corner_norm_std, 0, 1)
        else:
            corner_norm_std = 0

        return cur_spec, corner_norm_std

    def evaluate(self, cur_params_01=None, corner=0, mini=True):
        #print("cur_params_01: ", cur_params_01)
        if cur_params_01 is not None:
            if len(cur_params_01.shape) > 1:
                cur_params_01 = cur_params_01[0]
            cur_params = self.transform(cur_params_01)
        else:
            cur_params = self.init_params
        #print("cur_params before round: ", cur_params)
        cur_params = np.array([np.round(cur_params[i], self.prec_params[i]) for i in range(len(cur_params))])
        #print("cur_params after round: ", cur_params)
        cur_specs, texts = self.update(cur_params, corner=corner)
        if mini:
            for i in range(len(self.specs_id)):
                if(self.specs_id[i][-3:] == 'min'): # min for the worst, bigger is better, -1 for minization
                    cur_specs[:, i] = cur_specs[:, i] * -1.0
        #print("cur_specs: ", cur_specs, flush=True)
        if corner < 0:
            return cur_specs
        else:
            assert mini
            worst_index = np.argmax(cur_specs, axis=0)
            best_index = np.argmin(cur_specs, axis=0)
            worst_spec = np.max(cur_specs, axis=0) + 1.5*np.std(cur_specs, axis=0)
            text = "\nParameters:\n" + texts[0]["Parameters"] 
            text += "\nWorst Performances:\n" + " ".join([texts[iw]["Performances"][i] for i,iw in enumerate(worst_index)])
            text += "\nBest Performances:\n" + " ".join([texts[ib]["Performances"][i] for i,ib in enumerate(best_index)])
            return worst_spec, text

    def clip(self, specs):# assuming mini is True
        return np.clip(specs, self.ideal_point, None)

    def __call__(self, cur_params_01, index=0, corner=-1, scalar=True):# assuming mini is True
        if len(cur_params_01.shape) > 1:
            cur_params_01 = cur_params_01[0]
        cur_params = self.transform(cur_params_01)
        cur_specs = self.update(cur_params, corner=corner)

        for i in range(len(self.specs_id)):
            if(self.specs_id[i][-3:] == 'min'): # min for the worst, bigger is better, -1 for minization
                cur_specs[:, i] = cur_specs[:, i] * -1.0

        worst_spec = np.max(cur_specs, axis=0) + 1.5*np.std(cur_specs, axis=0)
        print("worst_spec: ", worst_spec)
        if scalar:
            return self.get_scalar(worst_spec)
        else:
            return worst_spec

    def get_scalar(self, spec):# assuming mini is True
        # Get val according to the ideal, nadir, ref_dir and worst_spec
        assert self.ref_dir is not None
        print("spec: ", spec)
        weights = np.array(self.ref_dir)
        weights = weights / np.sqrt(np.sum(weights**2))
        print("weights: ", weights)
        F = (spec - self.ideal_point) / (self.nadir_point - self.ideal_point)
        F = np.clip(F, self.zero_point, None)
        print("F: ", F)
        d1 = np.dot(F - self.zero_point, weights)
        temp_point = self.zero_point + d1 * weights
        d2 = np.sqrt(np.sum((F - temp_point)**2))
        val = d1 + d2
        print(f"d1: {d1}, d2: {d2}, val: {val}")
        return val

    def close(self):
        self.full_sim_env.close()

def ckt_loop(conn, *args, **kwargs):
    ckt = CKT(*args, **kwargs)
    try:
        while True:
            if os.getppid() == 1:
                print("parent dead", flush=True)
                break
            msg = conn.recv()
            if msg == 'STOP':
                break
            task_id, cur_params_01, corner = msg
            #print("in ckt_loop")
            #print("cur_params_01:", cur_params_01)
            #print("corner:", corner)
            cur_specs = ckt.evaluate(cur_params_01=cur_params_01, corner=corner)
            #print("cur_specs:", cur_specs, flush=True)
            conn.send((task_id, cur_specs))
    except Exception as e:
        print(repr(e), flush=True)
    finally:
        ckt.close()
        conn.close()



if __name__ == "__main__":
    #ckt = CKT(yaml_file="sh_500.yaml", num_process=10, parallel=False)
    #ckt = CKT(yaml_file="pre_amp_500.yaml", num_process=10, parallel=False)
    #ckt = CKT(yaml_file="dtlz3.yaml", num_process=10, parallel=False)
    #ckt = CKT(yaml_file="cascode_miller_opamp_gf180_1000.yaml", num_process=10, parallel=False)
    #ckt = CKT(yaml_file="ldo_cont_sky130_800.yaml", num_process=10, parallel=False)
    ckt = CKT(yaml_file="gbo_test_500.yaml", num_process=10, parallel=False)
    n_var = ckt.n_var
    cur_params_01 = np.array([0.5] * n_var)
    #cma
    #cur_params_01 = np.array([0.        , 1.        , 1.        , 0.53224313, 1.        ,
    #1.        , 1.        , 1.        , 0.        , 0.72496575])
    #ldo
    #cur_params_01 = np.array([0.11100827, 1.        , 1.        , 0.        , 1.        ,
    #0.19207703, 0.40862674, 0.        , 0.        , 1.        ,
    #0.6534157 , 0.17891502, 1. ])
    #gbo
    #cur_params_01 = np.array([0.00199752, 0.05228578, 0.        , 0.        , 0.8       ,
    #0.71715647, 0.32120728, 1.        , 1.        , 1.        ,
    #1.        , 1.        , 0.8281518 , 0.9559664 , 0.9692451 ,
    #0.        , 1.        , 1.        , 1.        , 1.        ])
    #cur_params_01 = np.array([0.        , 0.588911  , 0.        , 0.        , 1.               ,
    # 0.47260156, 0.6918396 , 1.        , 1.        , 1.        ,
    # 1.        , 1.        , 1.        , 1.        , 1.        ,
    # 0.        , 0.8804949 , 1.        , 1.        , 1.        ],)
    #cur_params_01 = np.array([0.        , 1.        , 0.34839892, 0.        , 0.8308298 ,
    #0.6221172 , 0.86990154, 0.74261   , 0.63895774, 1.        ,
    #0.9054188 , 1.        , 1.        , 0.81788254, 0.9207595 ,
    #0.        , 0.98638177, 1.        , 0.8926111 , 0.9038338 ])

    #cur_params_01 = np.array([1, 1, 0, 0, 0, 0])
    start_time = time.time()
    full_cur_specs = ckt.evaluate(cur_params_01=cur_params_01, corner=-1)
    #np.savetxt("cma_init.txt", full_cur_specs)
    #np.savetxt("ldo.txt", full_cur_specs)
    #np.savetxt("gbo1.txt", full_cur_specs)
    end_time = time.time()
    print("full simulation time:", end_time - start_time)
    print("cur_specs", full_cur_specs)
    cur_mean = np.median(full_cur_specs, axis=0, keepdims=True)
    print("cur_spec median", cur_mean)
    cur_std = 1.4826 * np.median(np.abs(full_cur_specs-cur_mean), axis=0)
    print("cur_spec std", cur_std)
    print("worst_F:", cur_mean[0] + 1.5 * cur_std)
    ckt.close()


