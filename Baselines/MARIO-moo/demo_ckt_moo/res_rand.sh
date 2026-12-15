#!/bin/bash
res_num=$1
target_dir=$A2WARE_HOME/Results/dtlz/MARIO_rand
#target_dir=$A2WARE_HOME/Results/cma/MARIO_rand
#target_dir=$A2WARE_HOME/Results/ldo/MARIO_rand
mkdir -p $target_dir/$1
mv pareto_rand.txt $target_dir/$1
mv time_rand.txt $target_dir/$1
mv run_rand.log $target_dir/$1
cp confxp.toml $target_dir/$1
