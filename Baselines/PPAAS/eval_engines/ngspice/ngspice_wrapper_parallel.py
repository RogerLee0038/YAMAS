import re
import numpy as np
import copy
from multiprocessing.dummy import Pool as ThreadPool
import os
import tempfile
import yaml
import shutil
import subprocess
from .myWorkerPool import WorkerPool

class NgSpiceWrapper(object):

    BASE_TMP_DIR = os.path.abspath("./tmp/ckt_da")

    def __init__(self, yaml_path, path, num_process=None, root_dir=None, design_netlists = None, parallel = True, func_cls=None, func_cls_args=(), func_cls_kwargs={}):
        if root_dir == None:
            self.root_dir = NgSpiceWrapper.BASE_TMP_DIR
        else:
            self.root_dir = root_dir
        
        os.makedirs(self.root_dir, exist_ok=True)
        
        with open(yaml_path, 'r') as f:
            simulation_config = yaml.full_load(f)
        self.timeout_seconds = simulation_config.get('simulation', {}).get('timeout_seconds')
        self.timeout_specs = {}
        if self.timeout_seconds is not None:
            self.timeout_seconds = float(self.timeout_seconds)
            if not np.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
                raise ValueError('simulation.timeout_seconds must be positive or null')
            for key, bounds in simulation_config['target_specs'].items():
                name, direction = key.rsplit('_', 1)
                low, high = sorted(map(float, bounds))
                if direction not in ('min', 'max') or not np.isfinite([low, high]).all() or high <= low:
                    raise ValueError(f'Invalid timeout penalty bounds: {key}')
                self.timeout_specs[name] = (high + 9 * (high - low) if direction == 'max'
                                            else low - 9 * (high - low))

        self.base_design_names = []
        self.gen_dirs = []
        self.tmp_lines = []
        if design_netlists is None:
            with open(yaml_path, 'r') as f:
                yaml_data = yaml.full_load(f)
            design_netlists = yaml_data['dsn_netlist']
        
        self.num_process = len(design_netlists) if num_process == None else num_process
        
        for design_netlist in design_netlists:
            design_netlist = path+'/'+design_netlist
            _, dsg_netlist_fname = os.path.split(design_netlist)
            base_design_name = os.path.splitext(dsg_netlist_fname)[0]
            self.base_design_names.append(base_design_name)
            gen_dir = os.path.join(self.root_dir, "designs_" + base_design_name)
            self.gen_dirs.append(gen_dir)
            os.makedirs(gen_dir, exist_ok=True)
            raw_file = open(design_netlist, 'r')
            self.tmp_lines.append(raw_file.readlines())
            raw_file.close()
        self.parallel = parallel
        self.path = path
        self.func_cls = func_cls
        if func_cls is not None:
            if parallel:
                #Start numer self.num_process of subprocesses for evaluation, the initializing and calling details are implemented in the subprocess
                self.worker_pool = WorkerPool(func_cls, self.num_process, *func_cls_args, **func_cls_kwargs)
                self.func = None
            else:
                self.worker_pool = None
                self.func = func_cls(*func_cls_args, **func_cls_kwargs)
        else:
            self.worker_pool = None
            self.func = None

    def get_design_name(self, state, base_design_name):
        fname = base_design_name
        for value in state.values():
            round_value = np.round(float(value), 9)
            fname += "_" + str(round_value)
        return fname

    def create_design(self, state, new_fname, gen_dir, tmp_lines):
        design_folder = tempfile.mkdtemp(prefix=new_fname + "_", dir=gen_dir)

        if self.func_cls is None:
            fpath = os.path.join(design_folder, new_fname + '.cir')
        else:
            fpath = os.path.join(design_folder, new_fname + '.txt') # configuration file, containing '.param' lines
        lines = copy.deepcopy(tmp_lines)
        for line_num, line in enumerate(lines):
            if '.include' in line:
                regex = re.compile("\.include\s*\"(.*?)\"")
                found = regex.search(line)
                if found:
                    pass # do not change the model path
            if '.param' in line:
                for key, value in state.items():
                    regex = re.compile("%s=(\S+)" % (key))
                    found = regex.search(line)
                    if found:
                        new_replacement = "%s=%s" % (key, str(value))
                        lines[line_num] = lines[line_num].replace(found.group(0), new_replacement)
            if 'wrdata' in line:
                regex = re.compile("wrdata\s*(\w+\.\w+)\s*")
                found = regex.search(line)
                if found:
                    replacement = os.path.join(design_folder, found.group(1))
                    lines[line_num] = lines[line_num].replace(found.group(1), replacement)
            if 'write' in line:
                regex = re.compile("write\s*(\w+\.\w+)\s*")
                found = regex.search(line)
                if found:
                    replacement = os.path.join(design_folder, found.group(1))
                    lines[line_num] = lines[line_num].replace(found.group(1), replacement)

        with open(fpath, 'w') as f: # the yaml-related params are changed
            f.writelines(lines)
            f.close()
        return design_folder, fpath

    def simulate(self, fpath):
        info = 0 # this means no error occurred
        #command = "ngspice -b %s >/dev/null 2>&1" %fpath
        #print("command", command, flush=True)
        #exit_code = os.system(command)
        #print("exit_code", exit_code, flush=True)
        #if (exit_code % 256):
        #    raise RuntimeError('program {} failed!'.format(command))
        #    info = 1 # this means an error has occurred
        try:
            subprocess.run(
                ["ngspice", "-b", "-o", os.path.join(os.path.dirname(fpath), "ngspice.log"), fpath],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            # subprocess.run kills and waits for the child before raising.
            print(f'[Simulation timeout] design={fpath} limit={self.timeout_seconds:g}s', flush=True)
            return 1
        return info

    def create_design_and_simulate(self, state, base_design_name, gen_dir, tmp_lines, verbose=False):
        dsn_name = self.get_design_name(state, base_design_name)
        if verbose:
            print(dsn_name)
        design_folder, fpath = self.create_design(state, dsn_name, gen_dir, tmp_lines)
        try:
            info = self.simulate(fpath)
            specs = dict(self.timeout_specs) if info == 1 else self.translate_result(design_folder)
            return state, specs, info
        finally:
            shutil.rmtree(design_folder)



    def run(self, state, corner=-1, verbose=False):
        #print("in run, state:", state, flush=True)
        if corner < 0:
            design_names =  self.base_design_names
            gen_dirs = self.gen_dirs
            tmp_liness = self.tmp_lines
        else:# an all_netlists ckt supports one corner simulation, work with self.parallel false, and multi ckts can be parallelized outside
            design_names = self.base_design_names[corner:corner+1]
            gen_dirs = self.gen_dirs[corner:corner+1]
            tmp_liness = self.tmp_lines[corner:corner+1]
        run_parallel = self.parallel
        if run_parallel:
            if self.func_cls is not None:
                # serial create design
                fpath_list = []
                design_folder_list = []
                for dsn_name, gen_dir, tmp_lines in zip(design_names, gen_dirs, tmp_liness):
                    design_folder, fpath = self.create_design(state, dsn_name, gen_dir, tmp_lines)
                    fpath_list.append(fpath)
                    design_folder_list.append(design_folder)
                # parallel func
                for fpath in fpath_list:
                    self.worker_pool.submit(fpath)
                infos = []
                for _ in range(len(design_names)):
                    infos.append(self.worker_pool.get())
                # serial translate result
                specs = []
                for design_folder in design_folder_list:
                    specs.append(self.translate_result(design_folder))
                    shutil.rmtree(design_folder)
                states = [state for _ in range(len(specs))]
            else:
                pool = ThreadPool(processes=self.num_process)
                arg_list = [(state, dsn_name, gen_dir, tmp_lines, verbose) for (dsn_name, gen_dir, tmp_lines)in zip(design_names, gen_dirs, tmp_liness)]
                results = pool.starmap(self.create_design_and_simulate, arg_list)
                
                states, specs, infos = zip(*results)
        else:
            states = []
            specs = []
            infos = []
            if self.func_cls is not None:
                for (dsn_name, gen_dir, tmp_lines) in zip(design_names, gen_dirs, tmp_liness):
                    design_folder, fpath = self.create_design(state, dsn_name, gen_dir, tmp_lines)
                    info = self.func(fpath)
                    spec = self.translate_result(design_folder)
                    states.append(state)
                    specs.append(spec)
                    infos.append(info)
                    shutil.rmtree(design_folder)
            else:
                for (dsn_name, gen_dir, tmp_lines) in zip(design_names, gen_dirs, tmp_liness):
                    state, spec, info = self.create_design_and_simulate(state, dsn_name, gen_dir, tmp_lines, verbose)
                    states.append(state)
                    specs.append(spec)
                    infos.append(info)
        return states, specs, infos

    def translate_result(self, output_path):
        """
        This method needs to be overwritten according to cicuit needs,
        parsing output, playing with the results to get a cost function, etc.
        The designer should look at his/her netlist and accordingly write this function.

        :param output_path:
        :return:
        """
        result = None
        return result

    def close(self):
        if self.worker_pool is not None:
            self.worker_pool.close()
        if self.func is not None:
            self.func.close()
