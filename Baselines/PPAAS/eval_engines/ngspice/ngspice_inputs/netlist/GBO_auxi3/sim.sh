#!/bin/bash
#scs_file=$1
#spectremdl -batch GBO_ideal.mdl -design ${scs_file} -measure result > run.log
spectre ++aps +mt=4 GBO_ideal.scs
# rm montecarlo in the logFile
#mdl -b GBO_ideal.mdl -d GBO_ideal.scs -r GBO_ideal.raw -m result
