#!/bin/bash
res_num=$1
target_dir=$A2WARE_HOME/Results/dtlz/NSGAIII_rand
mkdir -p $target_dir/$1
mv paretoFdtlz.txt $target_dir/$1
mv time.txt $target_dir/$1
mv run.log $target_dir/$1
