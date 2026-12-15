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
    random_num = 6*10
    if "_tt_" in base_cir:
        random_num = 4*10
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
        new_lines = [lines[0], f".option seed={cnt}\n"] + lines[1:5]
        #new_lines = new_lines + [".lib \"../../../pdk/gf180/ngspice/sm141064.ngspice\" statistical\n"]
        new_lines = new_lines + [".param sw_stat_global=0 sw_stat_mismatch=0.001\n"] + lines[5:]
        new_file_name = sub_dir + f"_seed{cnt}.cir"

        '''
        for index, line in enumerate(new_lines):
            if len(line.split()):
                if line.split()[0] in ("xm11", "xm7", "xm22", "xm21"):
                    new_lines[index] = "*" + new_lines[index]
                if line.split()[0].lower() == "c0" and line.split()[1].lower() == "net063":
                    new_lines[index] = "*" + new_lines[index]
                if line.split()[0] == ".subckt":
                    new_lines[index] = " ".join(line.split()[:-1]) + " net013\n"
                if line.split()[0] == "xm10":
                    new_lines[index] = new_lines[index][:-1] + "*8\n"
        '''

        with open(new_file_name, "w") as handler:
            handler.writelines(new_lines)
        append_name = "\"eval_engines" + os.path.abspath(new_file_name).split("eval_engines")[-1] + "\",\n"
        temp_names.append(append_name)
    new_file_names.append(temp_names)
    os.chdir(cwd)

with open(start_str+".txt", "w") as handler:
    for temp_names in new_file_names:
        handler.write('[\n')
        handler.writelines(temp_names)
        handler.write('],\n')
