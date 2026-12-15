entity=rogerlee0038-fudan-university # change this to your entity name
python PPAAS/eval.py --algo HER --env_name LDO --project_name ldo --seed 10 --concat_all_specs False --SoF True --goal_in_obs False \
    --name test  --entity $entity --n_warmup 4 --obj_style softmax --temp 5.0 --conservative True --alpha 0.0  --tt_threshold -1.0 --tt_threshold_2 -3.0 \
    --lookup_style tanh --learning_starts 120 --n_goal 1 --lr 0.003 --gamma 0.8 --goal future \
    --total_timesteps 3000 --eval_freq 30000 --num_eval 250 --pareto_freq 1 --log_interval 3000\
    --yaml ./eval_engines/ngspice/ngspice_inputs/yaml_files/ldo_cont_sky130_800.yaml \
    --eval_yaml ./eval_engines/ngspice/ngspice_inputs/yaml_files/ldo_cont_sky130_800.yaml \
    --eval_spec_path pareto/ngspice_specs_gen_ldo_sky130_test_250
