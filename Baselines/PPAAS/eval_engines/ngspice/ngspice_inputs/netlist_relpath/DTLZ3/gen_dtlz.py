with open('dtlz_0.txt', 'r') as handler:
    lines = handler.readlines()

for i in range(1000):
    lines[-1] = f".seed {i}"
    with open(f'dtlz_{i}.txt', 'w') as outfile:
        outfile.writelines(lines)
    print(f"\"eval_engines/ngspice/ngspice_inputs/netlist/DTLZ4/dtlz_{i}.txt\",")
