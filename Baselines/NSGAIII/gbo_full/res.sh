#!/bin/bash
res_num=$1
target_dir=$A2WARE_HOME/Results/sh/NSGAIII_full_gbo
mkdir -p $target_dir/$1
mv paretoFgbo.txt $target_dir/$1
mv time.txt $target_dir/$1
mv run.log $target_dir/$1
