import os
import sys
import shutil

start_str = sys.argv[1]
cir_list = []
for file_name in os.listdir():
    if os.path.isfile(file_name) and file_name.startswith(start_str):
        cir_list.append(file_name)
#print(cir_list)

new_dir = start_str
if os.path.exists(new_dir):
    shutil.rmtree(new_dir)
os.makedirs(new_dir)
os.chdir(new_dir)

new_file_names = []
cnt = 0
for base_cir in cir_list:
    temp_names = []
    random_num = 9*10
    if "_tt_" in base_cir:
        random_num = 8*10
    with open("../"+base_cir, "r") as handler:
        lines = handler.readlines()
    sub_dir = ".".join(base_cir.split(".")[:-1])
    os.makedirs(sub_dir)
    cwd = os.getcwd()
    os.chdir(sub_dir)
    for i in range(random_num):
        cnt += 1
        #print([lines[0], f".option seed={i}"])
        #print(lines[1:])
        new_lines = [f".option seed={cnt}\n"] + lines[2:5]
        new_lines[1] = ".param mc_mm_switch=0.1\n"
        new_lines[2] = ".param mc_pr_switch=0\n"
        #temp_path = "/".join(new_lines[3].split("/")[:-2])
        #new_lines[3] =  temp_path + "/parameters/critical.spice\"\n"
        #new_lines.append(temp_path + "/parameters/montecarlo.spice\"\n")
        new_file_name = sub_dir + f"_seed{cnt}.cir"
        with open(new_file_name, "w") as handler:
            handler.writelines(new_lines)
            handler.writelines(lines[5:])
        append_name = "\"eval_engines" + os.path.abspath(new_file_name).split("eval_engines")[-1] + "\",\n"
        temp_names.append(append_name)
    new_file_names.append(temp_names)
    os.chdir(cwd)

with open(start_str+".txt", "w") as handler:
    for temp_names in new_file_names:
        handler.write('[\n')
        handler.writelines(temp_names)
        handler.write('],\n')
