"""Tests for policy_calculator.py.

Tests the core policy calculation functions used by volume MCTS variants.
"""
import numpy as np
import pytest

from alphazero.policy_calculator import (
    calculate_policy,
    calculate_policy_with_volume_2,
)
from alphazero.search.states import ActionContinuous, NodeContinuous
from alphazero.search.kd_states import KDNodeContinuous, KDActionContinuous


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_action(Q, parent_node):
    """Build a minimal KDActionContinuous with the given Q-value.

    Q must be a numpy scalar so that single_prob(action, alpha).reshape(-1)
    works inside calculate_policy* — matching what the network produces at runtime.
    """
    action = KDActionContinuous(
        action=np.array([0.0]),
        parent_node=parent_node,
        Q_init=np.float64(Q),
        log_prob=0.0,
    )
    return action


def _make_kd_node_with_volume(state, volume):
    """Create a KDNodeContinuous with a single local volume and no children."""
    node = KDNodeContinuous(state, r=0.0, terminal=False, parent_action=None)
    lo = state - 0.5
    hi = state + 0.5
    node.set_new_local_volume(lo, hi, volume)
    return node


def _attach_child_node(action, state, volume):
    """Expand action by adding a child KDNode."""
    child = action.add_child_node(state, r=0.0, terminal=False)
    lo = state - 0.5
    hi = state + 0.5
    child.set_new_volume(lo, hi, volume)
    return child


# ---------------------------------------------------------------------------
# calculate_policy
# ---------------------------------------------------------------------------

class TestCalculatePolicy:
    def test_single_action_returns_one(self):
        node = _make_kd_node_with_volume(np.array([0.0]), 0.5)
        action = _make_action(1.0, node)
        node.child_actions.append(action)
        policy = calculate_policy([action], lam=1.0)
        assert policy.shape == (1,)
        np.testing.assert_allclose(policy, [1.0])

    def test_policy_sums_to_one(self):
        node = _make_kd_node_with_volume(np.array([0.0]), 1.0)
        actions = [_make_action(float(i), node) for i in range(5)]
        node.child_actions.extend(actions)
        policy = calculate_policy(actions, lam=1.0)
        assert policy.shape == (5,)
        np.testing.assert_allclose(policy.sum(), 1.0, atol=1e-6)

    def test_policy_all_nonneg(self):
        node = _make_kd_node_with_volume(np.array([0.0]), 1.0)
        actions = [_make_action(float(i) * 0.5, node) for i in range(4)]
        node.child_actions.extend(actions)
        policy = calculate_policy(actions, lam=0.5)
        assert np.all(policy >= 0)

    def test_higher_q_gets_more_weight(self):
        """Action with higher Q should receive higher probability."""
        node = _make_kd_node_with_volume(np.array([0.0]), 1.0)
        a_low = _make_action(0.0, node)
        a_high = _make_action(5.0, node)
        node.child_actions.extend([a_low, a_high])
        policy = calculate_policy([a_low, a_high], lam=1.0)
        assert policy[1] > policy[0]

    def test_equal_q_gives_equal_weights(self):
        node = _make_kd_node_with_volume(np.array([0.0]), 1.0)
        actions = [_make_action(1.0, node) for _ in range(3)]
        node.child_actions.extend(actions)
        policy = calculate_policy(actions, lam=1.0)
        np.testing.assert_allclose(policy[0], policy[1], atol=1e-6)
        np.testing.assert_allclose(policy[1], policy[2], atol=1e-6)


# ---------------------------------------------------------------------------
# calculate_policy_with_volume_2
# ---------------------------------------------------------------------------

class TestCalculatePolicyWithVolume2:
    def _setup_node_with_children(self, n_children=3, base_volume=0.5):
        """Build a KDNode with n_children KDActionContinuous children, each
        pointing to a child KDNode with volume assigned."""
        root = _make_kd_node_with_volume(np.array([0.0]), base_volume)
        root.n = 10
        root.prob = 1.0
        root.base_prob = 1.0

        for i in range(n_children):
            action = _make_action(float(i), root)
            child_state = np.array([float(i + 1)])
            child = _attach_child_node(action, child_state, base_volume / n_children)
            child.n = max(1, i)
            action.n = max(1, i)
            root.child_actions.append(action)

        return root

    def test_single_child_returns_one(self):
        root = _make_kd_node_with_volume(np.array([0.0]), 0.5)
        root.n = 5
        root.prob = 1.0
        root.base_prob = 1.0
        action = _make_action(1.0, root)
        _attach_child_node(action, np.array([1.0]), 0.25)
        action.n = 1
        root.child_actions.append(action)

        policy = calculate_policy_with_volume_2(root, n=5, gamma_d=1.0, with_pw=False)
        np.testing.assert_allclose(policy, [1.0])

    def test_policy_sums_to_one(self):
        root = self._setup_node_with_children(n_children=4)
        policy = calculate_policy_with_volume_2(root, n=root.n, gamma_d=1.0, with_pw=False)
        np.testing.assert_allclose(policy.sum(), 1.0, atol=1e-5)

    def test_policy_all_nonneg(self):
        root = self._setup_node_with_children(n_children=3)
        policy = calculate_policy_with_volume_2(root, n=root.n, gamma_d=1.0, with_pw=False)
        assert np.all(policy >= 0)

    def test_returns_numpy_array(self):
        root = self._setup_node_with_children(n_children=2)
        policy = calculate_policy_with_volume_2(root, n=root.n, gamma_d=1.0, with_pw=False)
        assert isinstance(policy, np.ndarray)
