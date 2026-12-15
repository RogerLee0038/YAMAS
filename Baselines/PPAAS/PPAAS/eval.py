import gymnasium as gym
import csv
import numpy as np
import torch
import torch.nn.functional as F
import click
from stable_baselines3 import SAC, HerReplayBuffer, PPO, DDPG
from stable_baselines3.her.goal_selection_strategy import GoalSelectionStrategy
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CallbackList, BaseCallback
import sys
import os
import time
from typing import Callable
import wandb
from wandb.integration.sb3 import WandbCallback
from types import SimpleNamespace
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))
)
from PPAAS.envs.ngspice_env_goal import ngspice_env_goal
from PPAAS.envs.ngspice_env import ngspice_env_cont
from stable_baselines3.common.utils import set_random_seed
from torch.utils.tensorboard import SummaryWriter


@click.command()
# Stable baseline options.
@click.option(
    "--algo",
    help="Algorithm to use (PPO, HER, DDPG, SAC)",
    type=click.Choice(["HER", "PPO", "DDPG", "SAC"]),
    default="HER",
    required=True,
)
@click.option(
    "--learning_starts",
    help="Number of steps before starting training",
    type=int,
    default=1000,
    required=True,
)
@click.option(
    "--lr", 
    help="Initial learning rate", 
    type=float, default=3e-3, 
    required=True
)
@click.option(
    "--n_goal",
    "n_sample_goal",
    help="Number of sampled goals",
    type=int,
    default=1,
    required=True,
)
@click.option(
    "--goal",
    "goal_selection_strategy",
    help="Goal selection strategy",
    type=click.Choice(["final", "episode", "future"]),
    default="future",
    required=True,
)
@click.option(
    "--gamma", 
    help="Discount factor",
    type=float, 
    default=0.9, 
    required=True
)
@click.option(
    "--tau",
    help="Target smoothing coefficient",
    type=float,
    default=0.005,
    required=True,
)
@click.option("--batch_size", help="Batch size", type=int, default=256, required=False)
@click.option(
    "--total_timesteps",
    help="Total timesteps for training",
    type=int,
    default=12000,
    required=True,
)
@click.option(
    "--seed", help="Random seed (optional)", type=int, default=50, required=True
)

#wandb options
@click.option(
    "--name",
    help="Name of the run",
    type=str,
    default="default_run_name",
    required=True,
)
@click.option(
    "--entity",
    help="Wandb entity name",
    type=str,
    default="your_entity_name",
    required=False,
)
@click.option(
    "--env_name",
    help="Environment to use (TSA, CMA, COMP, LDO)",
    type=str,
    default="COMP",
    required=True,
)
@click.option(
    "--project_name",
    help="Project name for wandb",
    type=str,
    default="comp",
    required=True,
)
#logging & evaluation options
@click.option(
    "--log_interval",
    help="Logging(save model) interval",
    type=int,
    default=1000,
    required=True,
)
@click.option(
    "--eval_yaml",
    "eval_CIR_YAML",
    help="Path to the yaml file for evaluation",
    type=str,
    default="./eval_engines/ngspice/ngspice_inputs/yaml_files/comparator_cont_gf180_full_3.yaml",
    required=True,
)
@click.option(
    "--eval_spec_path",
    help="Path to the pre-fixed target specs file for evaluation",
    type=str,
    default="ngspice_specs_gen_comp_gf180_test_20_2",
    required=True,
)
@click.option(
    "--eval_freq", help="Evaluation frequency", type=int, default=6000, required=False
)
@click.option(
    "--num_eval",
    help="Number of evaluation episodes",
    type=int,
    default=20,
    required=False,
)

#environment options
@click.option(
    "--yaml",
    "CIR_YAML",
    help="Path to the yaml file",
    type=str,
    default="./eval_engines/ngspice/ngspice_inputs/yaml_files/comparator_cont_gf180_full_2.yaml",
    required=True,
)
@click.option(
    "--spec_path",
    help="Path to the pre-fixed target specs file for training",
    type=str,
    default="ngspice_specs_gen_comp_gf180_350_2",
    required=True,
)
@click.option(
    "--generalize",
    help="Generalize the environment",
    type=bool,
    default=True,
    required=False,
)
@click.option(
    "--episode_len", help="Episode length", type=int, default=30, required=False
)
@click.option(
    "--goal_in_obs",
    help="Goal in observation",
    type=bool,
    default=False,
    required=False,
)
@click.option(
    "--done_in_goal", help="Done in goal", type=bool, default=True, required=False
)
@click.option(
    "--corner_selection",
    help="Corner selection strategy",
    type=str,
    default="worst",
    required=False,
)
@click.option(
    "--state_option",
    help="State option",
    type=str,
    default="worst_spec",
    required=False,
)
@click.option(
    "--SoF",
    help="Skip on Fail",
    type=bool,
    default=True,
    required=False,
)
@click.option(
    "--lookup_style",
    help="Lookup style",
    type=click.Choice(["normd", "tanh"]),
    default="tanh",
    required=False,
)
@click.option(
    "--min_threshold",
    help="Minimum threshold",
    type=float,
    default=-6.0,
    required=False,
)
@click.option(
    "--tt_threshold", help="TT threshold", type=float, default=-1.0, required=False
)
@click.option(
    "--tt_threshold_2",
    help="Conservative TT threshold",
    type=float,
    default=-3.0,
    required=False,
)
@click.option("--concat_all_specs", help="Concat all specs", type=bool, default=False, required=False)
@click.option(
    "--conservative",
    help="conservative virtual reward",
    type=bool,
    default=True,
    required=False,
)
@click.option(
    "--alpha",
    help="regularization coefficient to minimize corner variation",
    type=float,
    default=0.1,
    required=False,
)
@click.option(
    "--online_goal",
    help="Sample goal from target range every episode",
    type=bool,
    default=True,
    required=False,
)

#PGDS options
@click.option(
    "--pareto_freq",
    help="Pareto goal sampling frequency",
    type=int,
    default=1,
    required=False,
)
@click.option(
    "--obj_style", help="PGDS sampling strategy", type=str, default="softmax", required=False
)
@click.option(
    "--temp", help="sampling temperature", type=float, default=10.0, required=False
)
@click.option("--n_warmup", help="warmup size", type=int, default=2, required=False)

def main(**kwargs):
    cfg = SimpleNamespace(**kwargs)
    env_config = {key: value for key, value in kwargs.items() if value is not None}
    env_config["run_valid"] = False
    if cfg.algo == "HER":
        env_config["relabel_goal"] = True
    else:
        env_config["relabel_goal"] = False
    # eval env setting
    eval_env_config = env_config.copy()
    eval_env_config["generalize"] = True
    eval_env_config["run_valid"] = True
    eval_env_config["spec_path"] = cfg.eval_spec_path
    eval_env_config["CIR_YAML"] = cfg.eval_CIR_YAML
    eval_env_config["online_goal"] = False

    if cfg.algo == "HER":
        sim_env = ngspice_env_goal
    else:
        sim_env = ngspice_env_cont

    #envs = sim_env(env_config=env_config)
    eval_env = sim_env(env_config=eval_env_config)
    print("eval_env", eval_env)

    seed = cfg.seed
    #envs.action_space.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_random_seed(seed)

    #envs.tt_sim = 0
    #envs.full_sim = 0

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256, 256, 256], qf=[256, 256, 128])
    )

    if cfg.algo == "SAC":
        model = SAC(
            "MlpPolicy",
            eval_env,
            policy_kwargs=policy_kwargs,
            learning_rate=cfg.lr,
            learning_starts=cfg.learning_starts,
            batch_size=cfg.batch_size,
            gamma=cfg.gamma,
            tau=cfg.tau,
            tensorboard_log="./wandb_results_eval/sac/",
            verbose=1,
            seed=seed,
        )
    elif cfg.algo == "HER":
        model = SAC(
            "MultiInputPolicy",
            eval_env,
            policy_kwargs=policy_kwargs,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=cfg.n_sample_goal,
                goal_selection_strategy=cfg.goal_selection_strategy,
                copy_info_dict=True,
            ),
            learning_rate=cfg.lr,
            learning_starts=cfg.learning_starts,
            batch_size=cfg.batch_size,
            gamma=cfg.gamma,
            tau=cfg.tau,
            tensorboard_log="./wandb_results_eval/her/",
            verbose=1,
            seed=seed,
        )
    elif cfg.algo == "DDPG":
        model = DDPG(
            "MlpPolicy",
            eval_env,
            policy_kwargs=policy_kwargs,
            learning_rate=cfg.lr,
            batch_size=cfg.batch_size,
            learning_starts=cfg.learning_starts,
            gamma=cfg.gamma,
            tau=cfg.tau,
            tensorboard_log="./wandb_results_eval/ddpg/",
            verbose=1,
            seed=seed,
        )
    elif cfg.algo == "PPO":
        model = PPO(
            "MlpPolicy",
            eval_env,
            learning_rate=cfg.lr,
            n_steps=360,
            batch_size=120,
            gamma=0.9,
            gae_lambda=0.85,
            tensorboard_log="./wandb_results_eval/ppo/",
            verbose=1,
            seed=seed,
        )

    tb_log_base = (
        f"{cfg.algo}_{cfg.env_name}_{cfg.name}"
    )

    #########load model #######
    model_dir = os.path.join(os.getcwd(), "models", tb_log_base)
    model_zipFile = model_dir + "/model_" + str(cfg.total_timesteps)
    print("model_zipFile: ", model_zipFile)
    model = SAC.load(model_zipFile, env=eval_env)
    #model.load_replay_buffer(model_dir)

    n_eval_episodes=cfg.num_eval
    print("n_eval_episodes", n_eval_episodes)
    traj_len=cfg.episode_len
    print("traj_len", traj_len)

    episode_rewards = np.zeros((n_eval_episodes))
    episode_lens = np.zeros((n_eval_episodes))
    episode_corner_norm_stds = []
    num_success = 0
    eval_env.reset_idx()
    total_sims = 0
    for j in range(n_eval_episodes):
        done = False
        tt_once_done = False
        reward_total = 0
        success_rewards = []
        eval_obs, _info = eval_env.reset()
        print("eval task: ", j + 1, flush=True)
        for i in range(traj_len):
            eval_action, _states = model.predict(
                eval_obs, deterministic=True
            )
            eval_obs, reward, done, truncated, info = eval_env.step(
                eval_action
            )
            reward_total += reward
            cur_specs = info["cur_specs"]
            total_sims += eval_env.tt_corners

            if info["tt_done"]:
                total_sims -= eval_env.tt_corners
                total_sims += eval_env.num_corners
                tt_once_done = True

            if done:
                pareto_file = "./wandb_results_eval/pareto_fronts.txt"
                new_pareto_fronts = info.get("pareto_goal_history")
                if len(new_pareto_fronts):
                    if os.path.exists(pareto_file):
                        pareto_fronts = np.loadtxt(pareto_file)
                        assert len(pareto_fronts)
                        prefix = np.array([[time.time(), total_sims]]*len(new_pareto_fronts))
                        add_fronts = np.hstack([prefix, new_pareto_fronts])
                        pareto_fronts = np.vstack([pareto_fronts, add_fronts])
                    else:
                        prefix = np.array([[time.time(), total_sims]]*len(new_pareto_fronts))
                        pareto_fronts = np.hstack([prefix, new_pareto_fronts])
                    np.savetxt(pareto_file, pareto_fronts)

                success_rewards.append(reward)
                num_success += 1
                episode_rewards[j] = reward_total
                episode_lens[j] = i + 1
                episode_corner_norm_stds.append(info["ep_corner_norm_std"])
                print("target specs: ", _info["target_specs"])
                print("cur specs (succeed): ", cur_specs)
                print("params: ", info["params"])
                print("success: ", num_success, "/", (j + 1))
                print("--------------------------------")
                break

            if i == traj_len - 1:
                episode_rewards[j] = reward_total
                episode_lens[j] = i + 1
                print("target specs: ", _info["target_specs"])
                print("tt once done: ", tt_once_done)
                print("cur specs (failed): ", cur_specs)
                print("params: ", info["params"])
                print("success: ", num_success, "/", (j + 1))
                print("--------------------------------")
                break

    mean_reward = np.mean(episode_rewards)
    mean_len = np.mean(episode_lens)
    if len(episode_corner_norm_stds) == 0:
        mean_corner_norm_std = 1.0
    else:
        mean_corner_norm_std = np.mean(np.array(episode_corner_norm_stds))
    success_rate = num_success / n_eval_episodes
    print("eval/mean_reward", mean_reward)
    print("eval/mean_len", mean_len)
    print("eval/mean_corner_norm_std", mean_corner_norm_std)
    print("eval/success_rate", success_rate)

    del model
    eval_env.close()
    print("Finished evaling" )


# ------------------------------------------------
if __name__ == "__main__":
    main()
# ------------------------------------------------
