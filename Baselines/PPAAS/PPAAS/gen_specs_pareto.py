import numpy as np
import random
import yaml
import os
import IPython
import argparse
from collections import OrderedDict
import pickle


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

#Generate the design specifications and then save to a pickle file
def gen_data(CIR_YAML, env, num_specs, pareto_file):
  with open(CIR_YAML, 'r') as f:
    yaml_data = yaml.load(f, OrderedDictYAMLLoader)
  
  specs_range = yaml_data['target_specs']
  specs_range = OrderedDict(sorted(specs_range.items(), key=lambda k: k[0]))
  specs_range_keys = list(specs_range.keys())
  print("specs keys:", specs_range_keys)
  specs_range_vals = list(specs_range.values())
  print("specs vals:", specs_range_vals)
  specs_mask = []
  for i in range(len(specs_range_keys)):
      if(specs_range_keys[i][-3:] == 'min'):
        specs_mask.append(True)
      else:
        specs_mask.append(False)
  specs_mask = np.array(specs_mask)
  print("specs mask:", specs_mask)
  specs_lists = [[] for _ in range(len(specs_range_keys))]

  if os.path.exists(pareto_file):
      pareto_F = np.loadtxt(pareto_file)[:,2:]
      pareto_F[:, specs_mask] *= -1
  else:
      pareto_F = np.ones((1,len(specs_mask)))
  print("pareto_F:", pareto_F)

  i=0
  while(i < num_specs):
    specs_valid = []
    for spec in specs_range_vals:
        if isinstance(spec[0],int):
            spec_val = random.randint(int(spec[0]),int(spec[1]))
        else:
            spec_val = random.uniform(float(spec[0]),float(spec[1]))
        specs_valid.append(spec_val)
    specs_valid = np.array(specs_valid)
    specs_mini = specs_valid.copy()
    specs_mini[specs_mask] *= -1
    if not np.any(np.all(pareto_F <= specs_mini[np.newaxis,:], axis=1)):
      i += 1
      print("number i:", i)
      print("add specs_valid:", specs_valid)
      for j in range(len(specs_range_keys)):
        specs_lists[j].append(specs_valid[j])
      else:
        pass
    #print("specs_lists:", specs_lists)
  for j, key in enumerate(specs_range_keys):
    specs_range[key] = specs_lists[j]
  with open("./gen_specs/pareto/ngspice_specs_gen_"+env, 'wb') as f:
    pickle.dump(specs_range,f)

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--num_specs', type=str)
  #parser.add_argument('--pareto_file', type=str)
  args = parser.parse_args()
  #CIR_YAML = "eval_engines/ngspice/ngspice_inputs/yaml_files/gym_folded_cascode_opamp_cont_gf180_full_new_2.yaml" 
  #CIR_YAML = "../eval_engines/ngspice/ngspice_inputs/yaml_files/cascode_miller_opamp_gf180_1000.yaml" 
  #CIR_YAML = "../eval_engines/ngspice/ngspice_inputs/yaml_files/ldo_cont_sky130_800.yaml" 
  #CIR_YAML = "../eval_engines/ngspice/ngspice_inputs/yaml_files/gbo_test_500.yaml" 
  CIR_YAML = "../eval_engines/ngspice/ngspice_inputs/yaml_files/sh_500.yaml" 
  #CIR_YAML = "../eval_engines/ngspice/ngspice_inputs/yaml_files/dtlz3.yaml" 
#   CIR_YAML = "eval_engines/ngspice/ngspice_inputs/yaml_files/two_stage_opamp_cont_gf180_full_new_1.yaml"
#   CIR_YAML = "eval_engines/ngspice/ngspice_inputs/yaml_files/comparator_cont_gf180_full_3.yaml" 
#   CIR_YAML = "eval_engines/ngspice/ngspice_inputs/yaml_files/gym_folded_cascode_opamp_cont_gf180_full_new_4.yaml" 
  # CIR_YAML = "eval_engines/ngspice/ngspice_inputs/yaml_files/ldo_cont_sky130_full_easy.yaml"
  
  gen_data(CIR_YAML, f"sh_500_test_{args.num_specs}", int(args.num_specs), pareto_file="../wandb_results/pareto_fronts.txt")

if __name__=="__main__":
  main()
