#!/bin/bash
set -euo pipefail

# Standalone checks for the same two-stage flow used by run_spectres: Spectre
# creates PSF first, then MDL only post-processes the existing raw database.
spectre GBO_ideal.scs -64 -format psfbin -raw GBO_ideal.raw \
    =log run.log ++aps
mdl -b GBO_ideal.mdl -r GBO_ideal.raw -m result \
    =log run_mdl.log

spectre GBO_ideal_stb.scs -64 -format psfbin -raw GBO_ideal_stb.raw \
    =log run_stb.log ++aps
mdl -b GBO_ideal_stb.mdl -r GBO_ideal_stb.raw -m result_stb \
    =log run_stb_mdl.log
