#!/bin/bash
res_num=$1
target_dir=$A2WARE_HOME/Results/pre_amp/NSGAIII_full
mkdir -p $target_dir/$1
mv paretoFpreamp.txt $target_dir/$1
mv time.txt $target_dir/$1
mv run.log $target_dir/$1
