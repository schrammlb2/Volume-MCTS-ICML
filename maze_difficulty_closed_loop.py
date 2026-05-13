"""Maze-difficulty sweep for closed-loop (replanning) planners.

Sweeps maze sizes from 2 to maze_env.max_size. The agent replans at every
environment step. MCTSCountBased (NGU) additionally maintains a growing
KD-tree exploration bonus across steps.

Usage:
    # MCTSContinuous (AlphaZero baseline):
    python maze_difficulty_closed_loop.py --config-name run_continuous

    # MCTSCountBased (AlphaZero + CBE / NGU):
    python maze_difficulty_closed_loop.py --config-name run_never_give_up

    # With training:
    python maze_difficulty_closed_loop.py --config-name run_never_give_up +train=true

    # Geometric maze:
    python maze_difficulty_closed_loop.py --config-name run_continuous 'maze_env=geometric'
"""
from copy import deepcopy
from datetime import datetime
import numpy as np
from tqdm import trange
import hydra
from omegaconf import DictConfig

from alphazero.agent.losses import A0CLossTuned, A0CLoss
from alphazero.helpers import check_space, store_actions
from alphazero.search.kd_tree import KDTree
from rl.make_game import make_game
from utils.logger import Logger

import gymnasium as gym


mean = lambda lst: sum(lst) / len(lst)


@hydra.main(config_path="config", config_name="run_continuous")
def run_agent(cfg: DictConfig):
    env_cfg = cfg.maze_env
    env_base = env_cfg.env_base
    max_size = env_cfg.max_size
    max_episode_length = env_cfg.max_episode_length
    n_rollouts_per_step = env_cfg.n_rollouts_per_step
    n_runs = env_cfg.n_runs
    train = cfg.get("train", False)
    use_kd_tree = cfg.get("use_kd_tree", False)

    method = cfg.get("name", "continuous")
    print(f"Running {method} on {env_base}, train={train}, use_kd_tree={use_kd_tree}")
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
            cfg.mcts.n_rollouts = n_rollouts_per_step

            episode_returns = []
            success_log = []
            if train:
                buffer.clear()
            agent = hydra.utils.instantiate(cfg.agent)
            for run_number in range(n_runs):
                reset_result = Env.reset()
                state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
                R = 0.0

                if use_kd_tree:
                    kd_tree = KDTree()
                    kd_tree.add(state.tolist(), None)
                    agent.epoch = run_number + 1
                    agent.set_kd_tree(kd_tree)

                agent.reset_mcts(root_state=state)

                for t in range(max_episode_length):
                    action, s, actions, counts, Qs, V = agent.act(Env=Env)
                    if len(actions.shape) == 1:
                        actions = actions.reshape(-1, 1)
                    if train:
                        buffer.store((s, actions, counts, Qs, V))

                    state, step_reward, terminal, _ = Env.step(action)
                    if use_kd_tree:
                        kd_tree.add(state.tolist(), None)

                    t_total += agent.n_rollouts
                    R += step_reward

                    if terminal or t == max_episode_length - 1:
                        if R_max < R:
                            R_max = R
                        break
                    else:
                        agent.reset_mcts(root_state=state)
                        if use_kd_tree:
                            agent.set_kd_tree(kd_tree)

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
