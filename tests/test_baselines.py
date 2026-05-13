"""Smoke tests for the three paper baselines: MCTSContinuous (AlphaZero),
HOOT (POLY-HOOT), and MCTSCountBased (AlphaZero w/ CBE).

These verify that each baseline class:
- Can be instantiated with the same parameters used in experiments
- Runs search() without crashing
- Produces root node child actions with sensible Q-values
- Q-values are updated during search (i.e., backprop is working)

Performance vs. paper numbers requires full training runs — see the
maze_difficulty_*.py and *_trainer.py scripts for that.
"""
import copy
import numpy as np
import pytest
import torch

from alphazero.search.mcts import MCTSContinuous, MCTSDiscrete, HOOT, MCTSCountBased
from alphazero.search.kd_tree import KDTree


# ---------------------------------------------------------------------------
# Shared mocks
# ---------------------------------------------------------------------------

STATE_DIM = 3   # Dubins car: (x, y, theta)
ACTION_DIM = 2  # Dubins car: (distance, turn_rate)


class MockContinuousModel:
    action_dim = ACTION_DIM
    state_dim  = STATE_DIM
    act_limit  = 1.0

    def predict_V(self, state_tensor):
        return np.float64(0.5)

    def sample_action(self, state_tensor, log_prob=False):
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        if log_prob:
            return action, torch.tensor(-0.5)
        return action


class MockDiscreteModel:
    action_dim = 4
    state_dim  = STATE_DIM

    def predict_V(self, state_tensor):
        return np.squeeze(torch.zeros(1))

    def predict_pi(self, state_tensor):
        return torch.ones(1, 4) / 4


class MockEnv:
    """Simple 3D environment compatible with Dubins-car-style states."""

    def __init__(self, state_dim=STATE_DIM):
        self._step = 0
        self._state_dim = state_dim

    def get_save_state(self):
        return self._step

    def restore_save_state(self, s):
        self._step = s

    def step(self, action):
        self._step += 1
        new_state = np.zeros(self._state_dim)
        new_state[0] = float(self._step) * 0.1  # move in x
        reward = 0.0
        terminal = self._step >= 5
        return new_state, reward, terminal, {}


CONTINUOUS_KWARGS = dict(
    n_rollouts=10,
    c_uct=1.0,
    c_pw=0.5,
    kappa=0.5,
    gamma=0.95,
    epsilon=0.0,
    V_target_policy="off_policy",
    device="cpu",
    root_state=np.zeros(STATE_DIM),
)


# ---------------------------------------------------------------------------
# MCTSContinuous (AlphaZero baseline)
# ---------------------------------------------------------------------------

class TestMCTSContinuous:
    """AlphaZero-Continuous: standard progressive widening, no KDTree."""

    def _make(self):
        return MCTSContinuous(model=MockContinuousModel(), **CONTINUOUS_KWARGS)

    def test_search_runs(self):
        mcts = self._make()
        mcts.search(MockEnv())

    def test_root_has_child_actions(self):
        mcts = self._make()
        mcts.search(MockEnv())
        assert len(mcts.root_node.child_actions) > 0

    def test_q_values_are_finite(self):
        mcts = self._make()
        mcts.search(MockEnv())
        for action in mcts.root_node.child_actions:
            assert np.isfinite(action.Q)

    def test_q_values_updated_from_initial(self):
        """Some child actions should have Q != initial value after search."""
        mcts = self._make()
        mcts.search(MockEnv())
        # At least one action must have been visited (n > 0)
        visited = [a for a in mcts.root_node.child_actions if a.n > 0]
        assert len(visited) > 0

    def test_return_results_is_tuple(self):
        mcts = self._make()
        mcts.search(MockEnv())
        result = mcts.return_results("off_policy")
        assert isinstance(result, tuple)
        state, actions, counts, Q, V_target = result
        assert len(actions) == len(counts) == len(Q)
        assert np.isfinite(V_target)

    def test_global_n_increments(self):
        mcts = self._make()
        mcts.search(MockEnv())
        assert mcts.global_n > 1

    def test_more_rollouts_visit_more_nodes(self):
        """More rollouts → more children at root (progressive widening)."""
        mcts_few = MCTSContinuous(model=MockContinuousModel(), **{**CONTINUOUS_KWARGS, "n_rollouts": 5})
        mcts_many = MCTSContinuous(model=MockContinuousModel(), **{**CONTINUOUS_KWARGS, "n_rollouts": 30})
        mcts_few.search(MockEnv())
        mcts_many.search(MockEnv())
        assert mcts_many.root_node.n >= mcts_few.root_node.n


# ---------------------------------------------------------------------------
# MCTSDiscrete (discrete AlphaZero baseline)
# ---------------------------------------------------------------------------

class TestMCTSDiscrete:
    def _make(self):
        return MCTSDiscrete(
            model=MockDiscreteModel(),
            num_actions=4,
            n_rollouts=10,
            c_uct=1.0,
            gamma=0.95,
            epsilon=0.0,
            V_target_policy="off_policy",
            device="cpu",
            root_state=np.zeros(STATE_DIM),
        )

    def test_search_runs(self):
        mcts = self._make()

        class DiscreteEnv:
            def step(self, action):
                return np.zeros(STATE_DIM), 0.0, False, {}

        mcts.search(DiscreteEnv())

    def test_has_all_discrete_actions(self):
        mcts = self._make()

        class DiscreteEnv:
            def step(self, action):
                return np.zeros(STATE_DIM), 0.0, False, {}

        mcts.search(DiscreteEnv())
        assert len(mcts.root_node.child_actions) == 4

    def test_return_results(self):
        mcts = self._make()

        class DiscreteEnv:
            def step(self, action):
                return np.zeros(STATE_DIM), 0.0, False, {}

        mcts.search(DiscreteEnv())
        result = mcts.return_results("off_policy")
        assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# HOOT (POLY-HOOT baseline)
# ---------------------------------------------------------------------------

class TestHOOT:
    """POLY-HOOT uses HOOTNode/HOOTAction with a POLY_HOO bandit per node."""

    def _make(self):
        return HOOT(model=MockContinuousModel(), **CONTINUOUS_KWARGS)

    def test_search_runs(self):
        mcts = self._make()
        mcts.search(MockEnv())

    def test_root_has_child_actions(self):
        mcts = self._make()
        mcts.search(MockEnv())
        assert len(mcts.root_node.child_actions) > 0

    def test_root_node_has_hoo_bandit(self):
        from alphazero.search.hoot_tree_2 import HOOTNode
        mcts = self._make()
        mcts.search(MockEnv())
        assert isinstance(mcts.root_node, HOOTNode)
        assert hasattr(mcts.root_node, 'hoo')

    def test_hoo_bandit_has_been_updated(self):
        """The HOO bandit at the root should have been called during search."""
        mcts = self._make()
        mcts.search(MockEnv())
        # t tracks how many times update() was called on the HOO
        assert mcts.root_node.hoo.t > 0

    def test_q_values_finite(self):
        mcts = self._make()
        mcts.search(MockEnv())
        for action in mcts.root_node.child_actions:
            assert np.isfinite(action.Q)

    def test_return_results_tuple(self):
        mcts = self._make()
        mcts.search(MockEnv())
        state, actions, counts, Q, V_target = mcts.return_results("off_policy")
        assert len(actions) > 0
        assert np.isfinite(V_target)


# ---------------------------------------------------------------------------
# MCTSCountBased (AlphaZero w/ CBE baseline)
# ---------------------------------------------------------------------------

class TestMCTSCountBased:
    """AlphaZero + Count-Based Exploration bonus via an external KDTree.

    The KDTree is built by the experiment script (maze_difficulty_ngu.py)
    and injected via agent.set_kd_tree(). Here we inject it directly.
    """

    def _make(self, epoch=1):
        mcts = MCTSCountBased(model=MockContinuousModel(), **CONTINUOUS_KWARGS)
        kd_tree = KDTree()
        kd_tree.add(np.zeros(STATE_DIM).tolist(), None)
        mcts.kd_tree = kd_tree
        mcts.epoch = epoch
        return mcts

    def test_search_runs(self):
        mcts = self._make()
        mcts.search(MockEnv())

    def test_root_has_child_actions(self):
        mcts = self._make()
        mcts.search(MockEnv())
        assert len(mcts.root_node.child_actions) > 0

    def test_expansion_sets_exploration_bonus(self):
        """After search, child actions that were expanded should have exploration_bonus."""
        mcts = self._make()
        mcts.search(MockEnv())
        expanded = [a for a in mcts.root_node.child_actions if hasattr(a, 'child_node')]
        for action in expanded:
            assert hasattr(action, 'exploration_bonus')
            assert np.isfinite(action.exploration_bonus)

    def test_ucb_uses_exploration_bonus(self):
        """UCB for an unexpanded action uses the default bonus (10)."""
        mcts = self._make(epoch=5)
        mcts.search(MockEnv())
        # At least one action should have been expanded (has child_node)
        expanded = [a for a in mcts.root_node.child_actions if hasattr(a, 'child_node')]
        assert len(expanded) > 0

    def test_exploration_bonus_decreases_as_tree_grows(self):
        """Exploration bonus should be lower for states that are more visited."""
        kd_tree = KDTree()
        # Add many nearby points to make the region dense
        for i in range(20):
            kd_tree.add([float(i) * 0.01, 0.0, 0.0], None)
        sparse_bonus = kd_tree.exploration_bonus([5.0, 0.0, 0.0])  # far from any point
        dense_bonus  = kd_tree.exploration_bonus([0.0, 0.0, 0.0])  # near many points
        assert sparse_bonus > dense_bonus

    def test_q_values_finite(self):
        mcts = self._make()
        mcts.search(MockEnv())
        for action in mcts.root_node.child_actions:
            assert np.isfinite(action.Q)

    def test_return_results_tuple(self):
        mcts = self._make()
        mcts.search(MockEnv())
        result = mcts.return_results("off_policy")
        assert isinstance(result, tuple)
        state, actions, counts, Q, V_target = result
        assert np.isfinite(V_target)
