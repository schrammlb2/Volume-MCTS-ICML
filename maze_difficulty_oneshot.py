"""Maze-difficulty sweep for one-shot (open-loop) planners.

Sweeps maze sizes from 2 to maze_env.max_size, running each algorithm without
replanning: the agent plans once and executes the returned action sequence.

Usage:
    # Untrained VolumeMCTS on Dubins car (default):
    python maze_difficulty_oneshot.py --config-name run_one_shot_2

    # Untrained OpenLoopAlphaZero:
    python maze_difficulty_oneshot.py --config-name run_open_loop_continuous

    # With training (stores tree data and calls agent.train):
    python maze_difficulty_oneshot.py --config-name run_one_shot_2 +train=true

    # Geometric maze instead of Dubins:
    python maze_difficulty_oneshot.py --config-name run_one_shot_2 'maze_env=geometric'
"""
from copy import deepcopy
from datetime import datetime
import numpy as np
from tqdm import trange
import hydra
from omegaconf import DictConfig, OmegaConf

from alphazero.agent.losses import A0CLossTuned, A0CLoss
from alphazero.helpers import check_space, store_actions
from rl.make_game import make_game
from utils.logger import Logger

import gymnasium as gym


mean = lambda lst: sum(lst) / len(lst)


@hydra.main(config_path="config", config_name="run_one_shot_2")
def run_agent(cfg: DictConfig):
    env_cfg = cfg.maze_env
    env_base = env_cfg.env_base
    max_size = env_cfg.max_size
    max_episode_length = env_cfg.max_episode_length
    n_rollouts_per_step = env_cfg.n_rollouts_per_step
    n_runs = env_cfg.n_runs
    train = cfg.get("train", False)

    method = cfg.get("name", "one_shot")
    print(f"Running {method} on {env_base}, train={train}")
    filename_suffix = "_with_training" if train else ""
    logger = Logger(["maze_size", "R"], filename=method + filename_suffix, env_name=env_base)

    R_max = -np.inf
    best_actions = None
    actions_list = []
    buffer = hydra.utils.instantiate(cfg.buffer)

    pbar = trange(2, max_size)
    for maze_size in pbar:
        t_total = 0
        for training_run in range(3):
            full_episode_returns = []
            full_success_log = []
            cfg.game = f"{env_base}-{maze_size}"
            Env = make_game(cfg.game)

            np.random.seed(cfg.seed)

            state_dim, _ = check_space(Env.observation_space)
            action_dim, action_discrete = check_space(Env.action_space)
            assert not action_discrete, "Using continuous agent for a discrete action space!"

            cfg.policy.representation_dim = state_dim[0]
            cfg.policy.action_dim = action_dim[0]
            cfg.policy.action_bound = float(Env.action_space.high[0])
            cfg.max_episode_length = max_episode_length
            cfg.mcts.n_rollouts = n_rollouts_per_step * max_episode_length

            lo = [float(i) for i in Env.observation_space.low]
            hi = [float(i) for i in Env.observation_space.high]
            cfg.mcts.observation_bounds = lo, hi

            n_episode_runs = n_runs * 2 if train else n_runs
            episode_returns = []
            success_log = []
            agent = hydra.utils.instantiate(cfg.agent)
            for run_number in range(n_episode_runs):
                if hasattr(Env, 'reset') and callable(Env.reset):
                    reset_result = Env.reset()
                    state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
                R = 0.0

                agent.reset_mcts(root_state=state)
                agent.epoch = maze_size
                action_buffer, dict_list = agent.act(Env=Env)
                t_total += agent.n_rollouts

                if train:
                    for tree_dict in dict_list:
                        buffer.store(tree_dict)

                for t in range(max_episode_length):
                    if action_buffer == []:
                        action = Env.action_space.sample() * 0
                    else:
                        action = action_buffer[0]
                        action_buffer = action_buffer[1:]

                    action = action.reshape(-1)
                    state, step_reward, terminal, info = Env.step(action)
                    actions_list.append(action)
                    R += step_reward

                    if terminal or t == max_episode_length - 1:
                        R += step_reward * (max_episode_length - 1 - t)
                        if R_max < R:
                            best_actions = deepcopy(actions_list)
                            R_max = R
                            store_actions(cfg.game, best_actions)
                        actions_list.clear()
                        break
                    else:
                        agent.reset_mcts(root_state=state)

                if not train or run_number >= n_episode_runs // 2:
                    episode_returns.append(R)
                    success_log.append(1 if R > 0 else 0)

                if train:
                    agent.train(buffer)

            mean_r = mean(episode_returns)
            mean_success = mean(success_log)
            full_episode_returns.append(mean_r)
            full_success_log.append(mean_success)
            logger.log({"maze_size": maze_size, "R": mean_r, "success": mean_success})

        R = mean(full_episode_returns)
        success = mean(full_success_log)
        pbar.set_description(f"{maze_size=}, {R=}, {success=}, {t_total=}")

    logger.process("maze_size")
    logger.show()
    return episode_returns


if __name__ == "__main__":
    run_agent()
