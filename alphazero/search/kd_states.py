import numpy as np
from alphazero.search.states import (
    Action,
    Node,
    ActionContinuous,
    ActionDiscrete,
    NodeContinuous,
    NodeDiscrete,
)


class KDNodeContinuous(NodeContinuous):
    def local_density(self):
        return self.local_volume

    def local_unweighted_density(self):
        return self.local_unweighted_volume

    def local_inv_density(self):
        return self.local_inv_volume

    def children_density(self):
        return self.children_volume

    def children_unweighted_density(self):
        return self.children_unweighted_volume

    def children_inv_density(self):
        return self.children_inv_volume

    def set_new_local_volume(self, lo, hi, volume):
        assert volume >= 0
        self.lo = lo
        self.hi = hi
        self.density = 1.0  # overwritten by preprocess_return_results after search
        if len(self.child_actions) == 0:
            self.local_volume = volume
            self.local_unweighted_volume = volume
            self.local_inv_volume = volume
            self.children_volume = volume
            self.children_unweighted_volume = volume
            self.children_inv_volume = volume

    def set_new_volume(self, lo, hi, volume):
        assert volume >= 0
        self.lo = lo
        self.hi = hi
        self.local_volume = volume
        self.local_unweighted_volume = volume
        self.local_inv_volume = volume
        self._pass_volume()

    def remove_action(self, target_action):
        self.child_actions = [a for a in self.child_actions if a != target_action]

    def _pass_volume(self):
        if len(self.child_actions) > 0:
            self.children_volume = (
                sum(c.children_density() for c in self.child_actions) + self.local_density()
            )
            self.children_unweighted_volume = (
                sum(c.children_unweighted_density() for c in self.child_actions)
                + self.local_unweighted_density()
            )
            self.children_inv_volume = (
                sum(c.children_inv_density() for c in self.child_actions) + self.local_inv_density()
            )
        else:
            self.children_volume = self.local_density()
            self.children_unweighted_volume = self.local_unweighted_density()
            self.children_inv_volume = self.local_inv_density()
        assert self.children_volume > 0
        if self.parent_action is not None:
            self.parent_action._pass_volume()


class KDActionContinuous(ActionContinuous):
    def __init__(self, action: np.ndarray, parent_node: NodeContinuous, Q_init: float, log_prob: float):
        super().__init__(action, parent_node, Q_init)
        self.log_prob = log_prob

    def children_density(self):
        return self.child_node.children_density()

    def children_unweighted_density(self):
        return self.child_node.children_unweighted_density()

    def children_inv_density(self):
        return self.child_node.children_inv_density()

    def _pass_volume(self):
        self.parent_node._pass_volume()

    def add_child_node(self, state: np.ndarray, r: float, terminal: bool) -> NodeContinuous:
        self.child_node = KDNodeContinuous(state, r, terminal, self)
        return self.child_node

    @property
    def has_children(self) -> bool:
        return hasattr(self, 'child_node') and self.child_node is not None


class PWAction(KDActionContinuous):
    """Phantom action representing the unvisited region of a node's volume.

    Used in calculate_policy_with_volume_2 to account for the fraction of a
    node's bounding box that has not yet been explored by any child action.
    """
    def __init__(self, node, forced_volume=0):
        self.node = node
        self.forced_volume = forced_volume
        if len(node.child_actions) > 0:
            self.Q = sum(a.Q for a in node.child_actions) / len(node.child_actions)
            self.log_prob = np.log(1 / (len(node.child_actions) + 1))
        else:
            self.Q = node.V
            self.log_prob = 0.0
        self.n = 1 + len(node.child_actions)

    def children_density(self):
        return self.node.local_density() + self.forced_volume

    def children_unweighted_density(self):
        return self.node.local_unweighted_density()

    def children_inv_density(self):
        return self.node.local_inv_density() + self.forced_volume
