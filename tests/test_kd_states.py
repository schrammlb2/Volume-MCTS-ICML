"""Tests for kd_states.py — volume propagation through the MCTS node tree.

These tests verify the invariants that the volume MCTS relies on:
- local_volume, children_volume are positive and consistent after set_new_volume
- _pass_volume correctly aggregates volumes up the tree
- children_density() == local_density() for leaf nodes
"""
import numpy as np
import pytest

from alphazero.search.kd_states import KDNodeContinuous, KDActionContinuous, PWAction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _node(state, volume=0.5):
    node = KDNodeContinuous(np.array(state, dtype=float), r=0.0, terminal=False, parent_action=None)
    lo = np.array(state, dtype=float) - 0.5
    hi = np.array(state, dtype=float) + 0.5
    node.set_new_local_volume(lo, hi, volume)
    return node


def _add_child(parent_node, child_state, child_volume):
    """Attach a KDActionContinuous + KDNodeContinuous to parent."""
    action = KDActionContinuous(
        action=np.array([0.0]),
        parent_node=parent_node,
        Q_init=np.float64(0.0),
        log_prob=0.0,
    )
    parent_node.child_actions.append(action)

    child = action.add_child_node(np.array(child_state, dtype=float), r=0.0, terminal=False)
    lo = np.array(child_state, dtype=float) - 0.5
    hi = np.array(child_state, dtype=float) + 0.5
    child.set_new_volume(lo, hi, child_volume)
    return action, child


# ---------------------------------------------------------------------------
# KDNodeContinuous — leaf invariants
# ---------------------------------------------------------------------------

class TestKDNodeLeaf:
    def test_local_density_positive(self):
        node = _node([0.0], volume=0.4)
        assert node.local_density() > 0

    def test_children_density_equals_local_for_leaf(self):
        node = _node([0.0], volume=0.3)
        assert node.children_density() == node.local_density()

    def test_set_new_volume_updates_local(self):
        node = _node([0.0], volume=0.1)
        old = node.local_density()
        node.set_new_volume(np.array([-0.5]), np.array([0.5]), 0.8)
        assert node.local_density() != old
        assert node.local_density() > 0

    def test_local_unweighted_density(self):
        node = _node([0.0], volume=0.5)
        assert node.local_unweighted_density() > 0

    def test_set_new_local_volume_no_children(self):
        """set_new_local_volume on a leaf should not modify children_volume."""
        node = _node([0.0], volume=0.4)
        # For a leaf, children_volume == local_volume
        np.testing.assert_allclose(node.children_density(), node.local_density())


# ---------------------------------------------------------------------------
# KDNodeContinuous — tree propagation
# ---------------------------------------------------------------------------

class TestKDNodePropagation:
    def test_children_volume_includes_subtree(self):
        root = _node([0.0], volume=0.3)
        _, child = _add_child(root, [1.0], 0.2)
        # children_volume of root should be > local_volume alone
        assert root.children_density() > root.local_density()

    def test_children_volume_sums_correctly(self):
        root = _node([0.0], volume=0.3)
        _, c1 = _add_child(root, [1.0], 0.2)
        _, c2 = _add_child(root, [2.0], 0.15)
        expected = root.local_density() + c1.children_density() + c2.children_density()
        np.testing.assert_allclose(root.children_density(), expected, rtol=1e-9)

    def test_pass_volume_propagates_upward(self):
        root = _node([0.0], volume=0.3)
        action, child = _add_child(root, [1.0], 0.2)
        old_children = root.children_density()
        # Update child volume and propagate
        child.set_new_volume(child.lo, child.hi, 0.5)
        # root.children_density() should now reflect the new child volume
        assert root.children_density() != old_children

    def test_children_density_always_positive(self):
        root = _node([0.0], volume=0.3)
        _add_child(root, [1.0], 0.2)
        _add_child(root, [-1.0], 0.1)
        assert root.children_density() > 0

    def test_deep_tree_propagation(self):
        root = _node([0.0], volume=0.4)
        _, child = _add_child(root, [1.0], 0.2)
        _, grandchild = _add_child(child, [2.0], 0.1)
        # root.children_density should include all three levels
        expected = (root.local_density()
                    + child.local_density()
                    + grandchild.children_density())
        np.testing.assert_allclose(root.children_density(), expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# KDActionContinuous
# ---------------------------------------------------------------------------

class TestKDActionContinuous:
    def test_children_density_delegates_to_child_node(self):
        root = _node([0.0], volume=0.5)
        action, child = _add_child(root, [1.0], 0.2)
        assert action.children_density() == child.children_density()

    def test_has_children_after_expansion(self):
        root = _node([0.0], volume=0.5)
        action = KDActionContinuous(np.array([0.0]), root, np.float64(0.0), 0.0)
        assert not action.has_children
        action.add_child_node(np.array([1.0]), r=0.0, terminal=False)
        # volume not yet set on child; add manually
        lo = np.array([0.5])
        hi = np.array([1.5])
        action.child_node.set_new_local_volume(lo, hi, 0.1)
        assert action.has_children


# ---------------------------------------------------------------------------
# PWAction
# ---------------------------------------------------------------------------

class TestPWAction:
    def test_children_density_returns_local_density(self):
        root = _node([0.0], volume=0.5)
        root.V = np.float64(0.0)  # PWAction reads node.V
        pw = PWAction(root)
        assert pw.children_density() == root.local_density()

    def test_n_is_one_for_empty_root(self):
        root = _node([0.0], volume=0.5)
        root.V = np.float64(0.0)
        pw = PWAction(root)
        assert pw.n >= 1
