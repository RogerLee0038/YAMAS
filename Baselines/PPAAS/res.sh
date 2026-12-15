#!/bin/bash
res_num=$1
target_dir=$A2WARE_HOME/Results/dtlz/PPAAS_full
#target_dir=$A2WARE_HOME/Results/cma/PPAAS_rand
#target_dir=$A2WARE_HOME/Results/ldo/PPAAS_rand
#target_dir=$A2WARE_HOME/Results/gbo/PPAAS_rand
#target_dir=$A2WARE_HOME/Results/sh/PPAAS_rand
#target_dir=$A2WARE_HOME/Results/pre_amp/PPAAS_rand
mkdir -p $target_dir/$1
mv wandb_results $target_dir/$1
mv wandb_results_eval $target_dir/$1
mv time.txt $target_dir/$1
mv time_eval.txt $target_dir/$1
mv run.log $target_dir/$1
mv run_eval.log $target_dir/$1
