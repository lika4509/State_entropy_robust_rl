# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy

import os
import random
import time
from dataclasses import dataclass
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
from normalize import NormalizeObservation
import utils
import argparse
import csv
import re
from pathlib import Path
from lstm_continuous_action_ppo import Agent
from tqdm import tqdm
import pandas as pd
import mujoco_local
import matplotlib.pyplot as plt
def parse_args():
    parser = argparse.ArgumentParser()

    # Algorithm specific argumentsObstaclePusher-v0
    #fill the arguments of the policy you wish to evaluate
    parser.add_argument("--exp_name", default=os.path.basename(__file__)[: -len(".py")], help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=10, help="seed of the experiment")
    parser.add_argument("--torch_deterministic", type=bool, default=True, help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=bool, default=True, help="if toggled, cuda will be enabled by default")
    parser.add_argument("--gamma", type=float, default=0.99, help="the discount factor gamma")
    parser.add_argument("--eval_steps", type=int, default=100, help="the number of steps to run in each environment per update")
    parser.add_argument("--env_id", default="CustomPusher-v1", help="the id of the environment")
    parser.add_argument("--eval_episodes", type=int, default=5, help="the number of evaluation episodes")
    parser.add_argument("--num_envs", type=int, default=1, help="the number of parallel game environments")
    parser.add_argument("--ent_coef", type=float, default=0.0, help="coefficient of the entropy")
    parser.add_argument("--beta", type=float, default=0.0, help="coefficient of the state entropy")
    parser.add_argument("--starting_beta", type=float, default=800.0, help="coefficient of the state entropy warmup")
    parser.add_argument("--test_seeds", type=list, default=[1,2,3,5,6,7,8,9,10,12,13,14,15,16,17,18,19,20], help="the evaluation seeds")
    parser.add_argument("--network_hidden_size", type=int, default=256, help="the size of the hidden layer in the network")
    parser.add_argument("--load_dir", type=str, default="runs_puck_final", help="The trained agent's directory")
    parser.add_argument("--checkpoint_dir", type=Path,
                        help="evaluate one checkpoint directory instead of the legacy sweep")
    parser.add_argument("--results_csv", type=Path,
                        help="also update a combined CSV (single-checkpoint mode)")
    parser.add_argument("--eval_seed", type=int, default=10000,
                        help="first episode seed in single-checkpoint mode; independent of training seed")
    # to be filled in runtime

    args = parser.parse_args()
    if args.eval_episodes <= 0 or args.eval_steps <= 0:
        parser.error("eval_episodes and eval_steps must be positive")
    args.wandb_group_name = f"action_entropy_{args.ent_coef}__state_entropy_{args.beta}_fixed_reset"
    return args



def make_env(env_id, idx, run_name, gamma, control_cost=0,horizon=100,xml_file=None,success_truncation=False):
    def thunk():
        env = gym.make(env_id,reward_control_weight=control_cost,xml_file=xml_file,success_truncation=success_truncation)
        env=gym.wrappers.TimeLimit(env, max_episode_steps=horizon)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        # env = NormalizeObservation(env)
        # env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        # env = NormalizeReward(env, gamma=gamma)
        # env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
       
        
        return env

    return thunk

def normalize_obs(obs, mean, var):
    """Normalizes the observation using the running mean and variance of the observations."""
    epsilon = 1e-8  # small constant to avoid division by zero
    return (obs - mean) / np.sqrt(var + epsilon)


def evaluate_checkpoint(args):
    """Evaluate exactly one episode per reset, in nominal and obstacle tasks."""
    checkpoint = args.checkpoint_dir.resolve()
    match = re.fullmatch(
        r"CustomPusher-v1__(\d+)__alpha_([\d.eE+-]+)_beta_([\d.eE+-]+)"
        r"_starting_beta_([\d.eE+-]+)_entropy_rollouts_(\d+)", checkpoint.name)
    if not match:
        raise ValueError("Expected a checkpoint name produced with --entropy_rollouts")
    seed, ent, beta, start, group = match.groups()
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    with np.load(checkpoint / "agent_normalize.npz", allow_pickle=True) as stats:
        # Saved arrays are [training environment, observation coordinate].
        # Average environments, preserving each observation coordinate.
        mean = np.stack(stats["normalize_mean"]).astype(float).mean(axis=0)
        var = np.stack(stats["normalize_var"]).astype(float).mean(axis=0)
    rows = []
    for wall, xml in [(False, "pusher_v5.xml"), (True, "custom_pusher_red_obstacle.xml")]:
        random.seed(args.eval_seed)
        np.random.seed(args.eval_seed)
        torch.manual_seed(args.eval_seed)
        torch.backends.cudnn.deterministic = args.torch_deterministic
        envs = gym.vector.SyncVectorEnv([make_env(
            "CustomPusher-v1", 0, checkpoint.name, args.gamma,
            xml_file=str(Path(__file__).parent / "mujoco_local" / xml),
            horizon=args.eval_steps, success_truncation=True)])
        try:
            agent = Agent(envs).to(device)
            agent.load_state_dict(torch.load(checkpoint / "agent.pth", map_location=device, weights_only=True))
            agent.eval()
            rewards, distances, successes = [], [], []
            for episode in tqdm(range(args.eval_episodes), desc="wall" if wall else "nominal"):
                obs, _ = envs.reset(seed=args.eval_seed + episode)
                memory = (torch.zeros(1, 1, agent.lstm.hidden_size, device=device),
                          torch.zeros(1, 1, agent.lstm.hidden_size, device=device))
                done = torch.zeros(1, device=device)
                total_reward = 0.0
                for step in range(args.eval_steps):
                    normalized = np.clip(normalize_obs(obs, mean, var), -10, 10)
                    with torch.no_grad():
                        action, _, _, _, memory = agent.get_action_and_value(
                            torch.as_tensor(normalized, dtype=torch.float32, device=device), memory, done)
                    obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
                    total_reward += float(reward[0])
                    if terminated[0] or truncated[0]:
                        # Gymnasium auto-reset puts terminal metrics in final_info.
                        info = infos["final_info"][0]
                        distances.append(float(info["reward_dist"]))
                        successes.append(float(info["success"]))
                        break
                else:
                    raise RuntimeError("Evaluation horizon ended without terminal metrics")
                rewards.append(total_reward)
            rows.append(dict(checkpoint=str(checkpoint), seed=int(seed),
                             entropy_rollouts=int(group), ent_coef=float(ent),
                             beta=float(beta), starting_beta=float(start), wall=wall,
                             eval_seed=args.eval_seed, eval_episodes=args.eval_episodes,
                             eval_steps=args.eval_steps, reward=float(np.mean(rewards)),
                             distance=float(np.mean(distances)), success=float(np.mean(successes))))
            print(f"{checkpoint.name}: wall={wall}, success={np.mean(successes):.3f}")
        finally:
            envs.close()
    for destination in [checkpoint / "evaluation.csv", args.results_csv]:
        if destination is None:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if destination.exists():
            with destination.open(newline="") as source:
                existing = [row for row in csv.DictReader(source)
                            if row["checkpoint"] != str(checkpoint)]
        with destination.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(existing + rows)

if __name__ == "__main__":
    args = parse_args()
    if args.checkpoint_dir:
        evaluate_checkpoint(args)
        raise SystemExit(0)
    args.repeats = args.eval_episodes // args.num_envs
    run_name = f"{args.env_id}__{args.seed}__alpha_{args.ent_coef}__beta_{args.beta}"
 
    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    configs = [{"ent_coef": 0.0, "beta": 0.0,"starting_beta": 0.0},
               {"ent_coef": 0.02, "beta": 0.0,"starting_beta": 0.0},
               {"ent_coef": 0.01, "beta": 160.0,"starting_beta": 800.0}]
   
    
    df = pd.DataFrame(columns=['agent','seed' ,'reward','distance','wall','success'])

    
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    args.reapets = args.eval_episodes // args.num_envs
  
    for wall in [False,True]: #[0.1,0.3,0.5]     
        if wall:
            xml_file = os.path.join(os.path.dirname(__file__), "mujoco_local/custom_pusher_red_obstacle.xml")
        else:
            xml_file = os.path.join(os.path.dirname(__file__), "mujoco_local/pusher_v5.xml")

        envs = gym.vector.SyncVectorEnv(
                        [make_env(args.env_id, i, run_name, args.gamma, xml_file=xml_file,horizon=args.eval_steps,success_truncation=True) for i in range(args.num_envs)]
                    )
        for seed in args.test_seeds:#2,
            for i, conf in tqdm(enumerate(configs)):
                    agent = Agent(envs).to(device)
                    if conf['ent_coef'] == 0.0 and conf['beta'] == 0.0:
                        path = f"{args.load_dir}/CustomPusher-v1__{seed}__alpha_{conf['ent_coef']}_beta_{conf['beta']}_grad_slow"
                    elif conf['ent_coef'] == 0.01 and conf['beta'] == 0.0:
                        path = f"{args.load_dir}/CustomPusher-v1__{seed}__alpha_{conf['ent_coef']}_beta_{conf['beta']}_puck"
                    else:
                        path = f"{args.load_dir}/CustomPusher-v1__{seed}__alpha_{conf['ent_coef']}_beta_{conf['beta']}_grad_semi_slow"
                    # path ="/home/yonatanashlag/robust_ent/Mujoco_robust_ent/runs_puck_final/CustomPusher-v1__5__alpha_0.0_beta_0.0_grad_slow"
                    agent.load_state_dict(torch.load(f"{path}/agent.pth", weights_only=True))
                    normalize = np.load(f"{path}/agent_normalize.npz", allow_pickle=True)
                    norm_mean, norm_var = normalize["normalize_mean"].mean(), normalize["normalize_var"].mean()

                    episode_rewards = []
                    episode_distances = []
                    episode_successes = []
                    for k in range(args.repeats):
                        obss, _ = envs.reset(seed=args.seed+k)
                        obss = torch.Tensor(normalize_obs(obss, norm_mean, norm_var)).to(device)
                        next_lstm_state = (
                            torch.zeros(agent.lstm.num_layers, args.num_envs, agent.lstm.hidden_size).to(device),
                            torch.zeros(agent.lstm.num_layers, args.num_envs, agent.lstm.hidden_size).to(device),
                        ) 
                        dones = torch.zeros(args.num_envs, device=device)
                        step = 0
                        cumulative_rewards = torch.zeros(args.num_envs, device=device)
                        final_distances = torch.zeros(args.num_envs, device=device)
                        successes = torch.zeros(args.num_envs, device=device)
                        mask = torch.ones(args.num_envs, device=device)
                        while step < args.eval_steps:
                            with torch.no_grad():
                                actions, logprob, _, value, next_lstm_state = agent.get_action_and_value(obss, next_lstm_state, dones)

                            obss, rewards, dones, truncations, infos = envs.step(actions.cpu().numpy())
                            obss = torch.Tensor(normalize_obs(obss, norm_mean, norm_var)).to(device)
                            dones = torch.Tensor(dones).to(device)
                            rewards = torch.Tensor(rewards).to(device)

                            cumulative_rewards += rewards * mask

                            for idx, done in enumerate(dones):
                                if done or truncations[idx]:
                                    mask[idx] = 0
                                    if 'final_info' in infos:
                                        final_distances[idx] = infos['final_info'][idx]['reward_dist']
                                        successes[idx] = infos['final_info'][idx]['success']
                                    else:
                                        final_distances[idx] = infos['reward_dist'][idx]
                                        successes[idx] = infos['success'][idx]
                                

                            step += 1

                        episode_rewards.append(cumulative_rewards.mean().item())
                        episode_distances.append(final_distances.mean().item())
                        episode_successes.append(successes.mean().item())


                    avg_reward = np.mean(episode_rewards)
                    avg_distance = np.mean(episode_distances)
                    avg_success = np.mean(episode_successes)
                    df.loc[len(df)] = [f"beta:{conf['beta']}_alpha:{conf['ent_coef']}", seed, avg_reward, avg_distance,wall,avg_success]


    os.makedirs(args.load_dir, exist_ok=True)
    df.to_csv(os.path.join(args.load_dir, 'pusher_wall_alpha.csv'), index=False)
   
    #print average success rate for wall and no wall:
    wall_success = df[df['wall'] == True]['success'].mean()
    no_wall_success = df[df['wall'] == False]['success'].mean()
    print(f"Agent:alpha_{conf['ent_coef']}_beta_{conf['beta']}_starting_beta_{conf['starting_beta']}")
    print(f"Average success rate with wall: {wall_success}")
    print(f"Average success rate nominal Environment: {no_wall_success}")
