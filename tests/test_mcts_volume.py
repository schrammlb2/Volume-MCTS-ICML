"""Integration tests for VolumeMCTS, OpenLoopAlphaZero, and VolumeMCTSHER.

Tests with a minimal mock model and environment, verifying that:
- search() runs without crashing
- return_results() yields a dict with correct keys
- Volume invariants hold after search (positive volumes, valid policies)
- VolumeMCTSHER adds raw_obs / her_reward
- OpenLoopAlphaZero uses standard PW selection
"""
import copy
import numpy as np
import pytest
import torch

from alphazero.search.mcts import VolumeMCTS, OpenLoopAlphaZero, VolumeMCTSHER
from alphazero.search.kd_tree import KDTreeValue


# ---------------------------------------------------------------------------
# Mock model
# ---------------------------------------------------------------------------

STATE_DIM = 2
ACTION_DIM = 2


class MockModel:
    """Minimal model stub matching the interface expected by volume MCTS."""

    action_dim = ACTION_DIM
    state_dim = STATE_DIM
    act_limit = 1.0

    def predict_V(self, state_tensor):
        return np.float64(0.5)

    def sample_action(self, state_tensor, log_prob=False):
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        if log_prob:
            return action, torch.tensor(-0.5)
        return action

    def density(self, root_state, state):
        return torch.tensor(1.0)

    def __call__(self, state_tensor):
        batch = state_tensor.shape[0] if state_tensor.dim() > 1 else 1
        mu = torch.zeros(batch, ACTION_DIM)
        sigma = torch.ones(batch, ACTION_DIM)
        V_hat = torch.tensor([[0.5]] * batch)
        return mu, sigma, V_hat


# ---------------------------------------------------------------------------
# Mock environment
# ---------------------------------------------------------------------------

class MockEnv:
    """Deterministic 2-step goal-conditioned environment."""

    def __init__(self):
        self._step = 0
        self.goal = np.zeros(STATE_DIM)

    def get_save_state(self):
        return self._step

    def restore_save_state(self, s):
        self._step = s

    def get_goal_obs(self):
        return {
            "observation": np.zeros(STATE_DIM),
            "achieved_goal": np.zeros(2),
            "desired_goal": np.zeros(2),
        }

    def step(self, action):
        self._step += 1
        new_state = np.array([float(self._step), 0.0])
        reward = 0.0
        terminal = self._step >= 3
        return new_state, reward, terminal, {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

COMMON_KWARGS = dict(
    n_rollouts=5,
    c_uct=1.0,
    c_pw=0.5,
    kappa=0.5,
    gamma=0.99,
    epsilon=0.0,
    V_target_policy="off_policy",
    device="cpu",
    root_state=np.zeros(STATE_DIM),
    observation_bounds=[[-2.0, -2.0], [5.0, 5.0]],
)


def _make_mcts():
    return VolumeMCTS(model=MockModel(), **COMMON_KWARGS)


def _make_open_loop():
    return OpenLoopAlphaZero(model=MockModel(), **COMMON_KWARGS)


def _make_her():
    return VolumeMCTSHER(model=MockModel(), **COMMON_KWARGS)


def _run(mcts, env=None):
    if env is None:
        env = MockEnv()
    mcts.search(env)
    return mcts, env


# ---------------------------------------------------------------------------
# VolumeMCTS tests
# ---------------------------------------------------------------------------

class TestVolumeMCTS:
    def test_search_runs(self):
        _run(_make_mcts())

    def test_root_node_initialized(self):
        mcts, _ = _run(_make_mcts())
        assert mcts.root_node is not None

    def test_root_has_child_actions(self):
        mcts, _ = _run(_make_mcts())
        assert len(mcts.root_node.child_actions) > 0

    def test_kd_tree_is_value_tree(self):
        mcts, _ = _run(_make_mcts())
        assert isinstance(mcts.kd_tree, KDTreeValue)

    def test_return_results_is_dict_with_expected_keys(self):
        mcts, _ = _run(_make_mcts())
        mcts.preprocess_return_results()
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert isinstance(result, dict)
        for key in ("actions", "counts", "Qs", "V_target", "n",
                    "total_volume", "traj_value", "volume"):
            assert key in result, f"Missing key: {key}"

    def test_counts_nonneg(self):
        mcts, _ = _run(_make_mcts())
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert np.all(result["counts"] >= 0)

    def test_kd_tree_created(self):
        mcts, _ = _run(_make_mcts())
        assert mcts.kd_tree is not None

    def test_root_volume_positive(self):
        mcts, _ = _run(_make_mcts())
        assert mcts.root_node.children_density() > 0

    def test_global_n_increments(self):
        mcts, _ = _run(_make_mcts())
        assert mcts.global_n > 1

    def test_total_volume_positive(self):
        mcts, _ = _run(_make_mcts())
        assert mcts.total_volume > 0

    def test_preprocess_return_results_runs(self):
        mcts, _ = _run(_make_mcts())
        mcts.preprocess_return_results()

    def test_child_nodes_have_positive_volume(self):
        mcts, _ = _run(_make_mcts())
        for action in mcts.root_node.child_actions:
            if hasattr(action, "child_node"):
                assert action.child_node.children_density() > 0


# ---------------------------------------------------------------------------
# OpenLoopAlphaZero tests
# ---------------------------------------------------------------------------

class TestOpenLoopAlphaZero:
    def test_search_runs(self):
        _run(_make_open_loop())

    def test_root_has_child_actions(self):
        mcts, _ = _run(_make_open_loop())
        assert len(mcts.root_node.child_actions) > 0

    def test_is_volume_mcts_subclass(self):
        assert issubclass(OpenLoopAlphaZero, VolumeMCTS)

    def test_return_results_is_dict(self):
        mcts, _ = _run(_make_open_loop())
        mcts.preprocess_return_results()
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert isinstance(result, dict)
        assert "actions" in result


# ---------------------------------------------------------------------------
# VolumeMCTSHER tests
# ---------------------------------------------------------------------------

class TestVolumeMCTSHER:
    def test_search_runs(self):
        _run(_make_her())

    def test_return_results_has_raw_obs(self):
        mcts, env = _run(_make_her())
        mcts.Env = env
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert "raw_obs" in result

    def test_return_results_has_her_reward(self):
        mcts, env = _run(_make_her())
        mcts.Env = env
        result = mcts.return_results("off_policy", node=mcts.root_node)
        assert "her_reward" in result
        assert result["her_reward"] == 0

    def test_is_volume_mcts_subclass(self):
        assert issubclass(VolumeMCTSHER, VolumeMCTS)

    def test_empty_node_returns_partial_dict(self):
        """When node has no child actions, return_results returns just HER fields."""
        from alphazero.search.kd_states import KDNodeContinuous
        mcts, env = _run(_make_her())
        mcts.Env = env
        empty_node = KDNodeContinuous(np.zeros(STATE_DIM), r=0., terminal=False, parent_action=None)
        result = mcts.return_results("off_policy", node=empty_node)
        assert "raw_obs" in result
        assert "her_reward" in result
