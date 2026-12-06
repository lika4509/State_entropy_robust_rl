import sys
import os
import argparse
import time
import datetime
import uuid
import json
from pathlib import Path
import torch
import torch_ac
import tensorboardX

import csv
import wandb
import gym
import utils
from model import ACModel
from utils.custom_env import EmptyEnv

import numpy as np
from torch_ac.utils.penv import ParallelEnv
from tqdm import tqdm


EVAL_MODE_SPECS = {
    # Original perturbations. Keep these definitions unchanged.
    "wall": {"blocked": 1},
    "elbow": {"blocked": 2},
    "random_blocks": {"blocked": 3},
    "reward_shift": {"blocked": 4},
    # Stronger perturbations.
    "wall_random": {"blocked": 5},
    "random_blocks_dense": {"blocked": 6},
    "random_blocks_10": {"blocked": 6, "num_blocks": 10},
    "random_blocks_15": {"blocked": 6, "num_blocks": 15},
    "random_blocks_20": {"blocked": 6, "num_blocks": 20},
    "reward_corners": {"blocked": 7},
    "rooms": {"blocked": 8},
    "maze_small": {"blocked": 9},
}


# Go up two directories from the script location (to VCSE_A2C)

parser = argparse.ArgumentParser()
#MiniGrid-CrossRoads-v0
#MiniGrid-SimpleCrossingS9N1-v0
## General parameters
parser.add_argument("--algo",default='a2c',
                    help="algorithm to use: a2c | ppo (REQUIRED)")
parser.add_argument("--env", default='MiniGrid-EmptyEnv-v0',
                    help="name of the environment to train on (REQUIRED)")
parser.add_argument("--model", default=None,
                    help="model subfolder name (default: environment, seed, beta and entropy coefficient)")
parser.add_argument("--resume", action="store_true",
                    help="resume --model in an existing storage directory and W&B project")
parser.add_argument("--seed", type=int, default=57,
                    help="random seed (default: 1)")
parser.add_argument("--log-interval", type=int, default=1,
                    help="number of updates between two logs (default: 1)")
parser.add_argument("--save-interval", type=int, default=10,
                    help="number of updates between two saves (default: 10, 0 means no saving)")
parser.add_argument("--procs", type=int, default=8,
                    help="number of processes (default: 16)")
parser.add_argument("--frames", type=int, default=3*10**6,
                    help="number of frames of training (default: 1e7)")
parser.add_argument("--episodes", type=int, default=100,
                    help="number of evaluation episodes per worker (default: 100)")
parser.add_argument("--eval-modes", default="wall,elbow,random_blocks,reward_shift",
                    help="comma-separated evaluation modes (default: original four)")
parser.add_argument("--num-blocks", type=int, default=15,
                    help="number of blocks for random_blocks_dense (default: 15)")

## Parameters for main algorithm
parser.add_argument("--epochs", type=int, default=4,
                    help="number of epochs for PPO (default: 4)")
parser.add_argument("--batch-size", type=int, default=256,
                    help="batch size for PPO (default: 256)")
parser.add_argument("--frames-per-proc", type=int, default=100,
                    help="number of frames per process before update (default: 5 for A2C and 128 for PPO)")
parser.add_argument("--discount", type=float, default=0.99,
                    help="discount factor (default: 0.99)")
parser.add_argument("--lr", type=float, default=0.001,
                    help="learning rate (default: 0.001)")
parser.add_argument("--gae-lambda", type=float, default=0.95,
                    help="lambda coefficient in GAE formula (default: 0.95, 1 means no gae)")
parser.add_argument("--entropy-coef", type=float, default=0.01,
                    help="entropy term coefficient (default: 0.01)")
parser.add_argument("--ent-coef-decay", action=argparse.BooleanOptionalAction, default=False,
                    help="decay the ent_coef through training (default: False)")
parser.add_argument("--value-loss-coef", type=float, default=0.5,
                    help="value loss term coefficient (default: 0.5)")
parser.add_argument("--max-grad-norm", type=float, default=0.5,
                    help="maximum norm of gradient (default: 0.5)")
parser.add_argument("--optim-eps", type=float, default=1e-8,
                    help="Adam and RMSprop optimizer epsilon (default: 1e-8)")
parser.add_argument("--optim-alpha", type=float, default=0.99,
                    help="RMSprop optimizer alpha (default: 0.99)")
parser.add_argument("--clip-eps", type=float, default=0.2,
                    help="clipping epsilon for PPO (default: 0.2)")
parser.add_argument("--recurrence", type=int, default=1,
                    help="number of time-steps gradient is backpropagated (default: 1). If > 1, a LSTM is added to the model to have memory.")
parser.add_argument("--text", action="store_true", default=False,
                    help="add a GRU to the model to handle text input")


parser.add_argument("--use_entropy_reward", action="store_true", default=True)
parser.add_argument("--use_value_condition", action="store_true", default=False)
parser.add_argument("--beta", type=float, default=0.05)
parser.add_argument("--use_batch", action="store_true", default=True)


def resolve_eval_tasks(raw_modes, default_num_blocks):
    tasks = []
    seen = set()
    for name in (part.strip() for part in raw_modes.split(",")):
        if not name or name in seen:
            continue
        seen.add(name)
        spec = EVAL_MODE_SPECS.get(name)
        if spec is None:
            valid = ", ".join(sorted(EVAL_MODE_SPECS))
            parser.error(f"Unknown eval mode '{name}'. Valid modes: {valid}")
        env_kwargs = {key: value for key, value in spec.items() if key != "blocked"}
        if spec["blocked"] == 6 and "num_blocks" not in env_kwargs:
            env_kwargs["num_blocks"] = default_num_blocks
        tasks.append((name, spec["blocked"], env_kwargs))
    if not tasks:
        parser.error("--eval-modes must contain at least one mode")
    return tasks


args = parser.parse_args()
args.eval_tasks = resolve_eval_tasks(args.eval_modes, args.num_blocks)
args.wandb_group = f"beta:{args.beta}_alpha:{args.entropy_coef}"
args.mem = args.recurrence > 1

# Set run dir

experiment_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
default_model_name = f"{args.env}_seed{args.seed}_beta_{args.beta}alpha_{args.entropy_coef}"
if args.resume and not (os.environ.get("RL_STORAGE") and os.environ.get("WANDB_PROJECT")):
    parser.error("--resume requires RL_STORAGE and WANDB_PROJECT")
args.wandb_project = os.environ.get("WANDB_PROJECT") or f"RobustEnt_Minigrid_{experiment_id}"
storage_dir = os.environ.get("RL_STORAGE")
if not storage_dir:
    storage_dir = Path(__file__).resolve().parent / "utils" / f"STORAGE_{experiment_id}"
args.storage_dir = str(Path(storage_dir).expanduser().resolve())
os.environ["RL_STORAGE"] = args.storage_dir
model_name = args.model or default_model_name
if Path(model_name).name != model_name or model_name in (".", ".."):
    parser.error("--model must be a directory name, without path separators")
model_dir = utils.get_model_dir(model_name)
if args.resume:
    if not Path(model_dir, "status.pt").is_file():
        parser.error(f"No checkpoint to resume in {model_dir}")
else:
    Path(args.storage_dir).mkdir(parents=True, exist_ok=True)
    try:
        Path(model_dir).mkdir()
    except FileExistsError:
        parser.error(f"Model directory already exists: {model_dir}. Choose another name or use --resume.")
print(f"W&B project: {args.wandb_project}\nModel directory: {model_dir}", flush=True)
metadata_path = Path(model_dir) / "experiment.json"
wandb_run_id = uuid.uuid4().hex
if args.resume:
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["wandb_project"] != args.wandb_project:
            parser.error("Resume project differs from the project recorded in experiment.json")
        wandb_run_id = metadata["wandb_run_id"]
    else:
        # Checkpoints from the original implementation used the model name as their W&B ID.
        wandb_run_id = model_name
metadata_path.write_text(json.dumps({
    "wandb_project": args.wandb_project,
    "wandb_run_id": wandb_run_id,
    "model_dir": model_dir,
    "config": vars(args),
}, indent=2) + "\n")
#wandb:
# A rejected/unreachable login must not kill training: wandb is a logger here,
# and every metric still goes to log.csv and TensorBoard.
wandb_kwargs = dict(entity=os.environ.get("WANDB_ENTITY", "johnny1-university-of-zurich"),
                    project=args.wandb_project, name=model_name, id=wandb_run_id,
                    group=args.wandb_group,
                    resume="allow" if args.resume else "never")
try:
    wandb.init(**wandb_kwargs, mode=os.environ.get("WANDB_MODE", "online"))
except wandb.errors.Error as e:
    print(f"wandb: init failed ({type(e).__name__}: {e}); continuing with logging disabled.")
    print("wandb: credentials come from WANDB_API_KEY first, then ~/.netrc. "
          "Verify with: wandb login --relogin, or unset a stale WANDB_API_KEY.")
    wandb.init(**wandb_kwargs, mode="disabled")
#make sure that the configs is uploaded to wandb:
# allow_val_change is needed when resuming an eval run with a different mode
# selection, e.g. appending rooms/maze_small to an existing strong-eval run.
wandb.config.update(vars(args), allow_val_change=True)

# Load loggers and Tensorboard writer

txt_logger = utils.get_txt_logger(model_dir)
csv_file, csv_logger = utils.get_csv_logger(model_dir)
tb_writer = tensorboardX.SummaryWriter(model_dir)
#sync wanbd with tensorboard
#wandb.tensorboard.patch(tb_writer)

# Log command and all script arguments

txt_logger.info("{}\n".format(" ".join(sys.argv)))
txt_logger.info("{}\n".format(args))

# Set seed for all randomness sources

utils.seed(args.seed)

# Set device

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
txt_logger.info(f"Device: {device}\n")

# Load environments

envs = []
for i in range(args.procs):
    envs.append(utils.make_env(args.env, args.seed + 10000 * i))
txt_logger.info("Environments loaded\n")

# Load training status

try:
    status = utils.get_status(model_dir)
except OSError:
    status = {"num_frames": 0, "update": 0}
txt_logger.info("Training status loaded\n")

# Load observations preprocessor
obs_space, preprocess_obss = utils.get_obss_preprocessor(envs[0].observation_space)
if "vocab" in status:
    preprocess_obss.vocab.load_vocab(status["vocab"])
txt_logger.info("Observations preprocessor loaded")

# Load model

acmodel = ACModel(obs_space, envs[0].action_space, args.mem, args.text)
if "model_state" in status:
    acmodel.load_state_dict(status["model_state"])
acmodel.to(device)
txt_logger.info("Model loaded\n")
txt_logger.info("{}\n".format(acmodel))

# Load algo

if args.algo == "a2c":
    algo = torch_ac.A2CAlgo(envs, acmodel, device, args.frames_per_proc, args.discount, args.lr, args.gae_lambda,
                            args.entropy_coef, args.value_loss_coef, args.max_grad_norm, args.recurrence,
                            args.optim_alpha, args.optim_eps, preprocess_obss, 
                            use_entropy_reward=args.use_entropy_reward,use_value_condition=args.use_value_condition)
elif args.algo == "ppo":
    algo = torch_ac.PPOAlgo(envs, acmodel, device, args.frames_per_proc, args.discount, args.lr, args.gae_lambda,
                            args.entropy_coef, args.value_loss_coef, args.max_grad_norm, args.recurrence,
                            args.optim_eps, args.clip_eps, args.epochs, args.batch_size, preprocess_obss)
else:
    raise ValueError("Incorrect algorithm name: {}".format(args.algo))

if "optimizer_state" in status:
    algo.optimizer.load_state_dict(status["optimizer_state"])
txt_logger.info("Optimizer loaded\n")

# Train model

num_frames = status["num_frames"]
update = status["update"]
start_time = time.time()
if algo.use_true_pos:
    algo.replay_buffer = np.zeros((10000, 6))
else:
    algo.replay_buffer = np.zeros((10000, 64))
algo.idx = 0
algo.full = False
ent_coef = args.entropy_coef
algo.beta = args.beta
algo.use_batch = args.use_batch
args.num_updates = int(args.frames / args.frames_per_proc / args.procs)
while num_frames < args.frames:
    # Update model parameters

    update_start_time = time.time()
    exps, logs1 = algo.collect_experiences()
    if args.use_entropy_reward:
        for i in range(len(exps.obs)):
            # store low-dimensional features from random encoder
            if algo.use_true_pos:
                algo.replay_buffer[algo.idx] = exps.agent_pos[i].detach().cpu().numpy()
            else:
                algo.replay_buffer[algo.idx] = algo.random_encoder(exps.obs[i].image.unsqueeze(0).transpose(1, 3).transpose(2, 3))[0,:,0,0].detach().cpu().numpy()
            algo.idx = (algo.idx + 1) % algo.replay_buffer.shape[0]
            algo.full = algo.full or algo.idx == 0

    logs2 = algo.update_parameters(exps)
    logs = {**logs1, **logs2}
    update_end_time = time.time()

    num_frames += logs["num_frames"]
    update += 1
    #lenearily interpolate to zero the self.entropy_coef:
    if args.ent_coef_decay:
        frac = 1.0 - (update - 1.0) / args.num_updates
        ent_now = frac * args.entropy_coef
        algo.entropy_coef = ent_now



    # Print logs

    if update % args.log_interval == 0:
        fps = logs["num_frames"]/(update_end_time - update_start_time)
        duration = int(time.time() - start_time)
        return_per_episode = utils.synthesize(logs["return_per_episode"])
        rreturn_per_episode = utils.synthesize(logs["reshaped_return_per_episode"])
        num_frames_per_episode = utils.synthesize(logs["num_frames_per_episode"])

        header = ["update", "frames", "FPS", "duration"]
        data = [update, num_frames, fps, duration]
        header += ["rreturn_" + key for key in rreturn_per_episode.keys()]
        data += rreturn_per_episode.values()
        header += ["num_frames_" + key for key in num_frames_per_episode.keys()]
        data += num_frames_per_episode.values()
        header += ["entropy", "value", "policy_loss", "value_loss", "grad_norm"]
        data += [logs["entropy"], logs["value"], logs["policy_loss"], logs["value_loss"], logs["grad_norm"]]

        txt_logger.info(
            "U {} | F {:06} | FPS {:04.0f} | D {} | rR:μσmM {:.2f} {:.2f} {:.2f} {:.2f} | F:μσmM {:.1f} {:.1f} {} {} | H {:.3f} | V {:.3f} | pL {:.3f} | vL {:.3f} | ∇ {:.3f}"
            .format(*data))
        

        header += ["return_" + key for key in return_per_episode.keys()]
        data += return_per_episode.values()
        #log the data to wandb:
        wandb.log({header[i]:data[i] for i in range(len(header))})
        if status["num_frames"] == 0:
            csv_logger.writerow(header)
        csv_logger.writerow(data)
        csv_file.flush()

        for field, value in zip(header, data):
            tb_writer.add_scalar(field, value, num_frames)

    # Save status

    if (args.save_interval > 0 and update % args.save_interval == 0):
        status = {"num_frames": num_frames, "update": update,
                  "model_state": acmodel.state_dict(), "optimizer_state": algo.optimizer.state_dict()}
        if hasattr(preprocess_obss, "vocab"):
            status["vocab"] = preprocess_obss.vocab.vocab
        utils.save_status(status, model_dir)
        txt_logger.info("Status saved")

# Evaluate model robustness on the perturbed environments
#create test environments:

agent = utils.Agent(envs[0].observation_space, envs[0].action_space, model_dir,
                device=device, argmax=False, num_envs=args.procs,
                use_memory=False, use_text=False)
agent.acmodel=algo.acmodel

# Eval results also go to two CSV files in the model directory, next to log.csv:
#   eval.csv           one summary row per mode
#   eval_episodes.csv  one row per evaluated episode (enough to rebuild the
#                      success-vs-step-budget curves logged to W&B)
# Rows are appended, so resuming with more modes adds to the same files.
EVAL_CSV_COLUMNS = ["mode", "episodes", "return_mean", "return_std", "success_rate",
                    "length_mean", "timeout_rate", "seed", "beta", "entropy_coef",
                    "checkpoint_frames"]
EVAL_EPISODE_CSV_COLUMNS = ["mode", "worker", "episode", "return", "length", "success",
                            "timeout", "seed", "beta", "entropy_coef", "checkpoint_frames"]

def append_csv_rows(path, columns, rows):
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(columns)
        writer.writerows(rows)

eval_csv_path = Path(model_dir) / "eval.csv"
eval_episode_csv_path = Path(model_dir) / "eval_episodes.csv"
run_columns = [args.seed, args.beta, args.entropy_coef, num_frames]

for label, blocked, env_kwargs in tqdm(args.eval_tasks): #different blocked modes
    test_envs = [
        utils.make_env(args.env, 1000 * blocked + j, blocked=blocked, **env_kwargs)
        for j in range(args.procs)
    ]
    test_env = ParallelEnv(test_envs)

    # Run agent. Each worker completes `args.episodes` episodes; layouts are
    # reproducible because EmptyEnv derives them from the environment seed and
    # the number of resets.
    obss = test_env.reset()
    episode_returns = torch.zeros(args.procs, device=device)
    episode_lengths = torch.zeros(args.procs, device=device)
    completed = [0] * args.procs
    returns = []
    lengths = []
    successes = []
    timeouts = []
    workers = []
    worker_episodes = []

    while min(completed) < args.episodes:
        actions = agent.get_actions(obss)
        obss, rewards, dones, infos = test_env.step(actions)
        agent.analyze_feedbacks(rewards, dones)

        episode_returns += torch.tensor(rewards, device=device, dtype=torch.float)
        episode_lengths += torch.ones(args.procs, device=device)

        for i, done in enumerate(dones):
            if done:
                if completed[i] < args.episodes:
                    length = episode_lengths[i].item()
                    success = bool(infos[i].get("success", rewards[i] > 0))
                    returns.append(episode_returns[i].item())
                    lengths.append(length)
                    successes.append(float(success))
                    timeouts.append(float(not success and length >= test_envs[i].unwrapped.max_steps))
                    workers.append(i)
                    worker_episodes.append(completed[i])
                    completed[i] += 1
                episode_returns[i] = 0
                episode_lengths[i] = 0

    test_env.close()

    return_mean = float(np.mean(returns))
    return_std = float(np.std(returns))
    success_rate = float(np.mean(successes))
    length_mean = float(np.mean(lengths))
    timeout_rate = float(np.mean(timeouts))
    txt_logger.info(
        "Eval {} | episodes {} | return {:.3f} ± {:.3f} | success {:.3f} | length {:.1f} | timeout {:.3f}"
        .format(label, len(returns), return_mean, return_std, success_rate, length_mean, timeout_rate))
    append_csv_rows(eval_csv_path, EVAL_CSV_COLUMNS, [[
        label, len(returns), return_mean, return_std, success_rate,
        length_mean, timeout_rate, *run_columns,
    ]])
    append_csv_rows(eval_episode_csv_path, EVAL_EPISODE_CSV_COLUMNS, [
        [label, worker, episode, ret, int(length), int(success), int(timeout), *run_columns]
        for worker, episode, ret, length, success, timeout
        in zip(workers, worker_episodes, returns, lengths, successes, timeouts)
    ])

    # Log success rate as a function of the episode step budget, matching the
    # original evaluation curves: for each budget i, the fraction of episodes
    # that reach the goal within i steps.
    max_steps = int(test_envs[0].unwrapped.max_steps)
    step_metric = f"{label}_eval_step"
    success_metric = f"Evaluation/{label}_success_rate"
    wandb.define_metric(step_metric, hidden=True)
    wandb.define_metric(success_metric, step_metric=step_metric)
    for step_budget in range(1, max_steps):
        successes_within_budget = sum(
            1 for success, length in zip(successes, lengths)
            if success and length <= step_budget
        )
        wandb.log({
            success_metric: successes_within_budget / len(successes),
            step_metric: step_budget,
        })

    




