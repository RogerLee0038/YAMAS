#!/bin/bash
export CUDA_VISIBLE_DEVICES=2
mkdir wandb_results_eval
#cp wandb_results/pareto_fronts.txt wandb_results_eval
cd PPAAS
#python gen_specs_pareto.py --num_specs 150
#python gen_specs_pareto.py --num_specs 150
#python gen_specs_pareto.py --num_specs 250
#python gen_specs_pareto.py --num_specs 100
python gen_specs_pareto.py --num_specs 40
cd ..
python run_eval.py > run_eval.log 2>&1
