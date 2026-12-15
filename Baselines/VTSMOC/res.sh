#!/bin/bash
res_num=$1
target_dir=$A2WARE_HOME/Results/dtlz/VTSMOC_full
#target_dir=$A2WARE_HOME/Results/cma/VTSMOC_full
#target_dir=$A2WARE_HOME/Results/ldo/VTSMOC_full
#target_dir=$A2WARE_HOME/Results/gbo/VTSMOC_full
#target_dir=$A2WARE_HOME/Results/sh/VTSMOC_full
mkdir -p $target_dir/$1
mv pareto.txt $target_dir/$1
mv time.txt $target_dir/$1
mv run.log $target_dir/$1
