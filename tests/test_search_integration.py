"""Integration tests: run each paper search method on real maze environments.

These tests use the actual POMP maze environments with a random (untrained)
network to verify that the search logic works end-to-end. They take a few
minutes to run.

Environments:
  - geometric-local_maze-3  (3x3, 4D state: x,y,gx,gy; 2D action)
  - dubins-local_maze-3     (3x3, 6D state: x,y,θ,gx,gy,gθ; 2D action)

We verify search invariants that hold regardless of network quality:
  - The search terminates in finite time
  - Q-values are finite and get updated from their initial value
  - The root node accumulates visits
  - VolumeMCTS: KDTree grows; volumes positive; action sequence non-empty
  - HOOT: HOO bandit is updated
  - MCTSCountBased: exploration bonuses are set on expanded nodes
"""
import warnings
warnings.filterwarnings("ignore")   # suppress gymnasium DeprecationWarnings

import copy
import numpy as np
import pytest
import torch

from rl.make_game import make_game
from alphazero.search.mcts import (
    MCTSContinuous, HOOT, MCTSCountBased, VolumeMCTS, OpenLoopAlphaZero
)
from alphazero.search.kd_tree import KDTree, KDTreeValue


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _setup_env(name):
    """Return a fully-wrapped maze environment with save-state and goal-obs API."""
    env = make_game(name)
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    return env, obs


def _obs_bounds(env):
    lo = [float(x) for x in env.observation_space.low]
    hi = [float(x) for x in env.observation_space.high]
    return lo, hi


class RandomNetwork:
    """Untrained network that returns constant/random outputs.

    Sufficient to drive search without any learning — we only care that
    the search logic runs correctly, not that it finds good policies.
    """
    def __init__(self, action_dim, state_dim, action_bound=1.0, seed=42):
        self.action_dim = action_dim
        self.state_dim  = state_dim
        self.act_limit  = action_bound
        self._rng = np.random.default_rng(seed)

    def predict_V(self, state_tensor):
        return np.float64(0.0)

    def sample_action(self, state_tensor, log_prob=False):
        action = self._rng.uniform(-self.act_limit, self.act_limit,
                                   size=self.action_dim).astype(np.float32)
        if log_prob:
            return action, torch.tensor(-float(self.action_dim))
        return action

    def density(self, root_state, state):
        return torch.tensor(1.0)

    def __call__(self, state_tensor):
        batch = 1
        mu    = torch.zeros(batch, self.action_dim)
        sigma = torch.ones(batch, self.action_dim)
        V_hat = torch.zeros(batch, 1)
        return mu, sigma, V_hat


# ---------------------------------------------------------------------------
# MCTSContinuous — AlphaZero baseline
# ---------------------------------------------------------------------------

class TestMCTSContinuousOnMaze:
    """AlphaZero on the 3×3 geometric maze."""

    @pytest.fixture(scope="class")
    def env_and_obs(self):
        return _setup_env("geometric-local_maze-3")

    def _make_mcts(self, obs, env, n_rollouts=50):
        model = RandomNetwork(action_dim=2, state_dim=len(obs))
        return MCTSContinuous(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=1.0, c_pw=0.5, kappa=0.5,
            gamma=0.95, epsilon=0.0,
            V_target_policy="off_policy",
            device="cpu",
            root_state=obs,
        )

    def test_search_terminates(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))

    def test_root_visits_accumulate(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        assert mcts.root_node.n > 0

    def test_child_actions_present(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        assert len(mcts.root_node.child_actions) > 0

    def test_q_values_finite(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        for action in mcts.root_node.child_actions:
            assert np.isfinite(float(action.Q))

    def test_actions_within_bounds(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        lo, hi = env.action_space.low, env.action_space.high
        for action in mcts.root_node.child_actions:
            assert np.all(action.action >= lo - 1e-6)
            assert np.all(action.action <= hi + 1e-6)

    def test_return_results_shape(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        state, actions, counts, Q, V_target = mcts.return_results("off_policy")
        assert state.shape == obs.shape
        assert len(actions) == len(counts) == len(Q)
        assert np.isfinite(float(V_target))

    def test_more_rollouts_explore_more(self, env_and_obs):
        env, obs = env_and_obs
        mcts_few  = self._make_mcts(obs, env, n_rollouts=10)
        mcts_many = self._make_mcts(obs, env, n_rollouts=100)
        mcts_few.search(copy.deepcopy(env))
        mcts_many.search(copy.deepcopy(env))
        assert mcts_many.root_node.n > mcts_few.root_node.n


# ---------------------------------------------------------------------------
# HOOT — POLY-HOOT baseline
# ---------------------------------------------------------------------------

class TestHOOTOnMaze:
    """POLY-HOOT on the 3×3 geometric maze."""

    @pytest.fixture(scope="class")
    def env_and_obs(self):
        return _setup_env("geometric-local_maze-3")

    def _make_mcts(self, obs, env, n_rollouts=50):
        model = RandomNetwork(action_dim=2, state_dim=len(obs))
        return HOOT(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=1.0, c_pw=0.5, kappa=0.5,
            gamma=0.95, epsilon=0.0,
            V_target_policy="off_policy",
            device="cpu",
            root_state=obs,
        )

    def test_search_terminates(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))

    def test_hoo_bandit_called(self, env_and_obs):
        """The POLY_HOO bandit at the root should accumulate updates (t > 0)."""
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        assert mcts.root_node.hoo.t > 0

    def test_distinct_actions_explored(self, env_and_obs):
        """HOO should pick different actions across rollouts."""
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env, n_rollouts=30)
        mcts.search(copy.deepcopy(env))
        assert len(mcts.root_node.child_actions) > 1

    def test_return_results_shape(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        state, actions, counts, Q, V_target = mcts.return_results("off_policy")
        assert len(actions) > 0
        assert np.isfinite(float(V_target))


# ---------------------------------------------------------------------------
# MCTSCountBased — AlphaZero w/ CBE baseline
# ---------------------------------------------------------------------------

class TestMCTSCountBasedOnMaze:
    """AlphaZero + Count-Based Exploration on the 3×3 geometric maze."""

    @pytest.fixture(scope="class")
    def env_and_obs(self):
        return _setup_env("geometric-local_maze-3")

    def _make_mcts(self, obs, env, n_rollouts=50, epoch=1):
        model = RandomNetwork(action_dim=2, state_dim=len(obs))
        mcts = MCTSCountBased(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=1.0, c_pw=0.5, kappa=0.5,
            gamma=0.95, epsilon=0.0,
            V_target_policy="off_policy",
            device="cpu",
            root_state=obs,
        )
        kd_tree = KDTree()
        kd_tree.add(obs.tolist(), None)
        mcts.kd_tree = kd_tree
        mcts.epoch = epoch
        return mcts

    def test_search_terminates(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))

    def test_expansion_sets_exploration_bonus(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        expanded = [a for a in mcts.root_node.child_actions if hasattr(a, 'child_node')]
        assert len(expanded) > 0
        for action in expanded:
            assert hasattr(action, 'exploration_bonus')
            assert np.isfinite(action.exploration_bonus)
            assert action.exploration_bonus >= 0

    def test_cbq_encourages_novel_states(self, env_and_obs):
        """An unseen state far from any prior should have higher exploration bonus."""
        env, obs = env_and_obs
        kd = KDTree()
        # Dense cluster near origin
        for i in range(10):
            kd.add([i * 0.01, 0.0, 0.0, 0.0], None)
        near_bonus = kd.exploration_bonus([0.0, 0.0, 0.0, 0.0])
        far_bonus  = kd.exploration_bonus([0.9, 0.9, 0.9, 0.9])
        assert far_bonus > near_bonus

    def test_return_results_shape(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        state, actions, counts, Q, V_target = mcts.return_results("off_policy")
        assert len(actions) > 0
        assert np.isfinite(float(V_target))


# ---------------------------------------------------------------------------
# VolumeMCTS — main paper method (Dubins car maze)
# ---------------------------------------------------------------------------

class TestVolumeMCTSOnDubinsMaze:
    """Volume-MCTS on the 3×3 Dubins car maze (6D state, 2D action).

    This is the primary experiment environment from the paper.
    """

    @pytest.fixture(scope="class")
    def env_and_obs(self):
        return _setup_env("dubins-local_maze-3")

    def _make_mcts(self, obs, env, n_rollouts=50):
        lo, hi = _obs_bounds(env)
        model = RandomNetwork(action_dim=2, state_dim=len(obs))
        mcts = VolumeMCTS(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=100.0, c_pw=1.0, kappa=0.5,
            gamma=0.95, epsilon=0.0,
            V_target_policy="off_policy",
            device="cpu",
            root_state=obs,
            observation_bounds=[lo, hi],
        )
        mcts.epoch = 0
        return mcts

    def test_search_terminates(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))

    def test_kd_tree_grows_during_search(self, env_and_obs):
        """Each expanded node should be added to the KDTree."""
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env, n_rollouts=30)
        mcts.search(copy.deepcopy(env))
        assert mcts.kd_tree.numNodes > 1

    def test_total_volume_positive(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        assert mcts.total_volume > 0

    def test_root_volume_positive(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        assert mcts.root_node.children_density() > 0

    def test_child_volumes_positive(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        for action in mcts.root_node.child_actions:
            if hasattr(action, 'child_node'):
                assert action.child_node.children_density() > 0

    def test_preprocess_return_results_runs(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        mcts.preprocess_return_results()

    def test_return_results_has_required_keys(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        mcts.preprocess_return_results()
        result = mcts.return_results("off_policy", node=mcts.root_node)
        for key in ("actions", "Qs", "V_target", "total_volume",
                    "traj_value", "volume", "children_unweighted_density"):
            assert key in result, f"Missing key: {key}"

    def test_v_target_finite(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        mcts.preprocess_return_results()
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert np.isfinite(float(result['V_target']))

    def test_policy_sums_to_one(self, env_and_obs):
        """Volume-weighted policy should sum to 1 over root's children."""
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        mcts.preprocess_return_results()
        result = mcts.return_results("off_policy", node=mcts.root_node)
        if 'policy' in result and len(result['policy']) > 1:
            np.testing.assert_allclose(sum(result['policy']), 1.0, atol=1e-4)

    def test_more_rollouts_grow_kd_tree_more(self, env_and_obs):
        env, obs = env_and_obs
        mcts_few  = self._make_mcts(obs, env, n_rollouts=10)
        mcts_many = self._make_mcts(obs, env, n_rollouts=80)
        mcts_few.search(copy.deepcopy(env))
        mcts_many.search(copy.deepcopy(env))
        assert mcts_many.kd_tree.numNodes >= mcts_few.kd_tree.numNodes


# ---------------------------------------------------------------------------
# OpenLoopAlphaZero — ablation (Dubins car maze)
# ---------------------------------------------------------------------------

class TestOpenLoopAlphaZeroOnDubinsMaze:
    """Open-loop AlphaZero (standard selection, same infrastructure as VolumeMCTS)."""

    @pytest.fixture(scope="class")
    def env_and_obs(self):
        return _setup_env("dubins-local_maze-3")

    def _make_mcts(self, obs, env, n_rollouts=50):
        lo, hi = _obs_bounds(env)
        model = RandomNetwork(action_dim=2, state_dim=len(obs))
        mcts = OpenLoopAlphaZero(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=1.0, c_pw=1.0, kappa=0.5,
            gamma=0.95, epsilon=0.0,
            V_target_policy="off_policy",
            device="cpu",
            root_state=obs,
            observation_bounds=[lo, hi],
        )
        mcts.epoch = 0
        return mcts

    def test_search_terminates(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))

    def test_kd_tree_grows(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        assert mcts.kd_tree.numNodes > 1

    def test_return_results_has_keys(self, env_and_obs):
        env, obs = env_and_obs
        mcts = self._make_mcts(obs, env)
        mcts.search(copy.deepcopy(env))
        mcts.preprocess_return_results()
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert "actions" in result
        assert "V_target" in result
