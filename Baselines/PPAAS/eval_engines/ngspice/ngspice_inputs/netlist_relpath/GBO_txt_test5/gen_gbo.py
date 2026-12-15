with open('GBO_nominal_0.txt', 'r') as handler:
    lines = handler.readlines()

for i in range(20):
    lines[-4] = f".param mismatchflag_mos_25=0\n"
    lines[-3] = f".param monteSeed={i+1}\n"
    temp_name = f"GBO_nominal_{i+1}.txt"
    with open(temp_name, 'w') as outfile:
        outfile.writelines(lines)
    print(f"\"eval_engines/ngspice/ngspice_inputs/netlist/GBO_txt_test/{temp_name}\",")

for i in range(20,140):
    lines[-4] = f".param mismatchflag_mos_25=0.005\n"
    lines[-3] = f".param monteSeed={i+1}\n"
    lines[-2] = f".param par_vdd=2.2\n"
    lines[-1] = f".param par_temp=-40"
    temp_name = f"GBO_2.2_m40_{i+1}.txt"
    with open(temp_name, 'w') as outfile:
        outfile.writelines(lines)
    print(f"\"eval_engines/ngspice/ngspice_inputs/netlist/GBO_txt_test/{temp_name}\",")

for i in range(140,260):
    lines[-4] = f".param mismatchflag_mos_25=0.005\n"
    lines[-3] = f".param monteSeed={i+1}\n"
    lines[-2] = f".param par_vdd=2.2\n"
    lines[-1] = f".param par_temp=125"
    temp_name = f"GBO_2.2_125_{i+1}.txt"
    with open(temp_name, 'w') as outfile:
        outfile.writelines(lines)
    print(f"\"eval_engines/ngspice/ngspice_inputs/netlist/GBO_txt_test/{temp_name}\",")

for i in range(260,380):
    lines[-4] = f".param mismatchflag_mos_25=0.005\n"
    lines[-3] = f".param monteSeed={i+1}\n"
    lines[-2] = f".param par_vdd=2.8\n"
    lines[-1] = f".param par_temp=-40"
    temp_name = f"GBO_2.8_m40_{i+1}.txt"
    with open(temp_name, 'w') as outfile:
        outfile.writelines(lines)
    print(f"\"eval_engines/ngspice/ngspice_inputs/netlist/GBO_txt_test/{temp_name}\",")

for i in range(380, 500):
    lines[-4] = f".param mismatchflag_mos_25=0.005\n"
    lines[-3] = f".param monteSeed={i+1}\n"
    lines[-2] = f".param par_vdd=2.8\n"
    lines[-1] = f".param par_temp=125"
    temp_name = f"GBO_2.8_125_{i+1}.txt"
    with open(temp_name, 'w') as outfile:
        outfile.writelines(lines)
    print(f"\"eval_engines/ngspice/ngspice_inputs/netlist/GBO_txt_test/{temp_name}\",")
