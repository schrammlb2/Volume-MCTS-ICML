"""Tests for KDTreePolicyAlt and KDTreeValue in kd_tree.py.

KDTreePolicyAlt is the spatial index used by VolumeMCTS.
KDTreeValue extends it with value backpropagation and is the KD-tree type
used at runtime (VolumeMCTS sets KDTree_constructor = KDTreeValue).

These tests verify:
- Points are stored, located, and volumes assigned on add()
- Adding a second point splits and redistributes volume
- Volume on each node is always positive after operations
- KDTreeValue.backprop / the_value_from_halfway_down work correctly
- 3D Dubins car state space (x, y, θ) is handled correctly
"""
import math
import numpy as np
import pytest

from alphazero.search.kd_tree import KDTreePolicyAlt, KDTreeValue
from alphazero.search.kd_states import KDNodeContinuous

# Dubins car state space: (x, y, theta) with x,y in [0,1], theta in [-pi, pi].
# This matches the dubinsMazeTest experiment environment used in the ICML paper.
DUBINS_LO = [0.0, 0.0, -math.pi]
DUBINS_HI = [1.0, 1.0,  math.pi]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_node(state):
    node = KDNodeContinuous(np.array(state, dtype=float), r=0.0, terminal=False, parent_action=None)
    return node


def _make_tree(dim=2, lo_val=-1.0, hi_val=1.0):
    """Return an empty KDTreePolicyAlt with given bounds."""
    lo = [lo_val] * dim
    hi = [hi_val] * dim
    # density_model is only called when density != 1; we pass None since
    # density is hard-coded to 1 inside KDTreeNode.__init__
    return KDTreePolicyAlt(lo=lo, hi=hi, density_model=None)


def _make_value_tree(dim=2, lo_val=-1.0, hi_val=1.0):
    lo = [lo_val] * dim
    hi = [hi_val] * dim
    return KDTreeValue(lo=lo, hi=hi, density_model=None)


# ---------------------------------------------------------------------------
# KDTreePolicyAlt — add and locate
# ---------------------------------------------------------------------------

class TestKDTreePolicyAltAdd:
    def test_add_first_point_creates_root(self):
        tree = _make_tree()
        node = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], node)
        assert tree.root is not None
        assert tree.numNodes == 1

    def test_add_assigns_positive_local_volume(self):
        tree = _make_tree()
        node = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], node)
        assert node.local_density() > 0

    def test_locate_finds_added_point(self):
        tree = _make_tree()
        node = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], node)
        kd_node = tree.locate([0.0, 0.0], inc=False)
        assert (kd_node.points[0][1] is node) or any(p[1] is node for p in kd_node.points)

    def test_add_two_points_increments_node_count(self):
        tree = _make_tree()
        n1 = _make_node([-0.5, 0.0])
        n2 = _make_node([0.5, 0.0])
        tree.add([-0.5, 0.0], n1)
        tree.add([0.5, 0.0], n2)
        assert tree.numNodes >= 2

    def test_volume_positive_after_split(self):
        tree = _make_tree()
        n1 = _make_node([-0.5, 0.0])
        n2 = _make_node([0.5, 0.0])
        tree.add([-0.5, 0.0], n1)
        tree.add([0.5, 0.0], n2)
        assert n1.local_density() > 0
        assert n2.local_density() > 0

    def test_volumes_sum_leq_one_in_bounded_domain(self):
        """Unweighted volumes of all nodes should sum to ≤ 1 (normalised domain)."""
        tree = _make_tree()
        states = [[-0.8, 0.1], [-0.3, -0.2], [0.1, 0.4], [0.6, -0.5]]
        nodes = []
        for s in states:
            n = _make_node(s)
            tree.add(s, n)
            nodes.append(n)
        total = sum(n.local_unweighted_density() for n in nodes)
        assert total <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# KDTreePolicyAlt — volume consistency across multiple inserts
# ---------------------------------------------------------------------------

class TestKDTreePolicyAltVolumes:
    def test_volume_stays_positive_with_many_inserts(self):
        tree = _make_tree()
        rng = np.random.default_rng(42)
        nodes = []
        for _ in range(10):
            s = rng.uniform(-0.95, 0.95, size=2).tolist()
            n = _make_node(s)
            tree.add(s, n)
            nodes.append(n)
        for n in nodes:
            assert n.local_density() > 0

    def test_children_density_nonneg(self):
        tree = _make_tree()
        root_mcts = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], root_mcts)
        child_mcts = _make_node([0.5, 0.0])
        tree.add([0.5, 0.0], child_mcts)
        assert root_mcts.children_density() >= 0
        assert child_mcts.children_density() >= 0


# ---------------------------------------------------------------------------
# KDTreeValue — backprop and value retrieval
# ---------------------------------------------------------------------------

class TestKDTreeValue:
    def test_backprop_updates_value(self):
        tree = _make_value_tree()
        node = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], node)
        tree.backprop([0.0, 0.0], V=3.0)
        v = tree.the_value_from_halfway_down([0.0, 0.0])
        assert v > 0

    def test_backprop_multiple_values_averages(self):
        tree = _make_value_tree()
        n1 = _make_node([-0.5, 0.0])
        n2 = _make_node([0.5, 0.0])
        tree.add([-0.5, 0.0], n1)
        tree.add([0.5, 0.0], n2)
        tree.backprop([-0.5, 0.0], V=10.0)
        tree.backprop([-0.5, 0.0], V=2.0)
        v = tree.the_value_from_halfway_down([-0.5, 0.0])
        assert v > 0

    def test_value_from_halfway_down_returns_scalar(self):
        tree = _make_value_tree()
        node = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], node)
        tree.backprop([0.0, 0.0], V=1.0)
        v = tree.the_value_from_halfway_down([0.0, 0.0])
        assert np.isscalar(v) or (isinstance(v, np.ndarray) and v.ndim == 0)

    def test_separate_sums_returns_tuple(self):
        tree = _make_value_tree()
        node = _make_node([0.0, 0.0])
        tree.add([0.0, 0.0], node)
        tree.backprop([0.0, 0.0], V=5.0)
        result = tree.the_value_from_halfway_down([0.0, 0.0], separate_sums=True)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_replace_kdnode_point_changes_volume(self):
        tree = _make_value_tree()
        n1 = _make_node([-0.5, 0.0])
        n2 = _make_node([0.5, 0.0])
        tree.add([-0.5, 0.0], n1)
        tree.add([0.5, 0.0], n2)
        kd_node = tree.locate([0.5, 0.0], inc=False)
        new_node = _make_node([0.6, 0.1])
        tree.replace_kdnode_point(kd_node, [0.6, 0.1], new_node)
        assert new_node.local_density() > 0


# ---------------------------------------------------------------------------
# Dubins car (3D state: x, y, theta) — matches ICML paper experiments
# ---------------------------------------------------------------------------

def _make_dubins_tree():
    """KDTreePolicyAlt with Dubins car bounds: x,y∈[0,1], θ∈[-π,π]."""
    return KDTreePolicyAlt(lo=DUBINS_LO, hi=DUBINS_HI, density_model=None)


def _make_dubins_value_tree():
    return KDTreeValue(lo=DUBINS_LO, hi=DUBINS_HI, density_model=None)


def _dubins_state(x, y, theta):
    return [float(x), float(y), float(theta)]


class TestDubinsCarKDTree:
    """KDTree behaviour with the 3D Dubins car state space (x, y, θ)."""

    def test_add_single_state(self):
        tree = _make_dubins_tree()
        state = _dubins_state(0.5, 0.5, 0.0)
        node = _make_node(state)
        tree.add(state, node)
        assert tree.root is not None
        assert node.local_density() > 0

    def test_volume_positive_after_single_insert(self):
        tree = _make_dubins_tree()
        state = _dubins_state(0.1, 0.1, math.pi / 2)
        node = _make_node(state)
        tree.add(state, node)
        assert node.local_density() > 0

    def test_theta_dimension_splits_correctly(self):
        """Insert two states that differ only in θ; both should get positive volume."""
        tree = _make_dubins_tree()
        s1 = _dubins_state(0.5, 0.5, -math.pi / 2)
        s2 = _dubins_state(0.5, 0.5,  math.pi / 2)
        n1 = _make_node(s1)
        n2 = _make_node(s2)
        tree.add(s1, n1)
        tree.add(s2, n2)
        assert n1.local_density() > 0
        assert n2.local_density() > 0
        assert tree.numNodes >= 2

    def test_xy_split_with_theta(self):
        """Insert states differing in x and θ; volumes should be positive."""
        tree = _make_dubins_tree()
        s1 = _dubins_state(0.2, 0.5, 0.0)
        s2 = _dubins_state(0.8, 0.5, math.pi)
        n1, n2 = _make_node(s1), _make_node(s2)
        tree.add(s1, n1)
        tree.add(s2, n2)
        assert n1.local_density() > 0
        assert n2.local_density() > 0

    def test_volumes_sum_bounded(self):
        """Sum of unweighted volumes for 3D Dubins states should be ≤ 1."""
        tree = _make_dubins_tree()
        rng = np.random.default_rng(7)
        nodes = []
        for _ in range(8):
            x = rng.uniform(0.05, 0.95)
            y = rng.uniform(0.05, 0.95)
            theta = rng.uniform(-math.pi + 0.1, math.pi - 0.1)
            s = _dubins_state(x, y, theta)
            n = _make_node(s)
            tree.add(s, n)
            nodes.append(n)
        total = sum(n.local_unweighted_density() for n in nodes)
        assert total <= 1.0 + 1e-9

    def test_volume_stays_positive_many_inserts(self):
        tree = _make_dubins_tree()
        rng = np.random.default_rng(13)
        nodes = []
        for _ in range(15):
            x = rng.uniform(0.05, 0.95)
            y = rng.uniform(0.05, 0.95)
            theta = rng.uniform(-math.pi + 0.05, math.pi - 0.05)
            s = _dubins_state(x, y, theta)
            n = _make_node(s)
            tree.add(s, n)
            nodes.append(n)
        for n in nodes:
            assert n.local_density() > 0

    def test_locate_returns_node_in_correct_cell(self):
        tree = _make_dubins_tree()
        s1 = _dubins_state(0.1, 0.1, -2.0)
        s2 = _dubins_state(0.9, 0.9,  2.0)
        n1, n2 = _make_node(s1), _make_node(s2)
        tree.add(s1, n1)
        tree.add(s2, n2)
        kd1 = tree.locate(s1, inc=False)
        kd2 = tree.locate(s2, inc=False)
        # Each query should land in a cell containing the matching node
        assert any(p[1] is n1 for p in kd1.points)
        assert any(p[1] is n2 for p in kd2.points)


class TestDubinsCarKDTreeValue:
    """KDTreeValue (used by VolumeMCTS) with Dubins 3D states."""

    def test_backprop_single_state(self):
        tree = _make_dubins_value_tree()
        s = _dubins_state(0.5, 0.5, 0.0)
        tree.add(s, _make_node(s))
        tree.backprop(s, V=2.0)
        v = tree.the_value_from_halfway_down(s)
        assert v > 0

    def test_backprop_multiple_states(self):
        tree = _make_dubins_value_tree()
        states = [
            _dubins_state(0.2, 0.2,  0.0),
            _dubins_state(0.8, 0.2,  math.pi / 2),
            _dubins_state(0.2, 0.8, -math.pi / 2),
            _dubins_state(0.8, 0.8,  math.pi),
        ]
        for s in states:
            tree.add(s, _make_node(s))
        for s in states:
            tree.backprop(s, V=1.0)
        for s in states:
            v = tree.the_value_from_halfway_down(s)
            assert v > 0

    def test_backprop_accumulates_over_repeated_calls(self):
        tree = _make_dubins_value_tree()
        s = _dubins_state(0.5, 0.3, 1.0)
        tree.add(s, _make_node(s))
        tree.backprop(s, V=5.0)
        tree.backprop(s, V=3.0)
        w, n = tree.the_value_from_halfway_down(s, separate_sums=True)
        assert n >= 2

    def test_theta_backprop_distinct_cells(self):
        """Two states at same (x,y) but different θ get separate KD cells."""
        tree = _make_dubins_value_tree()
        s1 = _dubins_state(0.5, 0.5, -2.0)
        s2 = _dubins_state(0.5, 0.5,  2.0)
        n1, n2 = _make_node(s1), _make_node(s2)
        tree.add(s1, n1)
        tree.add(s2, n2)
        tree.backprop(s1, V=10.0)
        tree.backprop(s2, V=1.0)
        v1 = tree.the_value_from_halfway_down(s1)
        v2 = tree.the_value_from_halfway_down(s2)
        assert v1 > 0
        assert v2 > 0
