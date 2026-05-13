import copy
import random
from typing import Any, Optional, Tuple, Union
import gymnasium as gym
import torch
import numpy as np
from abc import ABC, abstractmethod

from alphazero.search.states import (
    Action,
    Node,
    ActionContinuous,
    ActionDiscrete,
    NodeContinuous,
    NodeDiscrete,
)
from alphazero.search.kd_states import (
    KDNodeContinuous, 
    KDActionContinuous, 
    PWAction
)
from alphazero.helpers import argmax, Object

from alphazero.search.kd_tree import KDTreeValue
from alphazero.search.hoot_tree_2 import (
    HOOTNode, 
    HOOTAction,
    # HOOTTree
)
# from alphazero.policy_calculator import calculate_policy, calculate_policy_with_volume
from alphazero.policy_calculator import (
    calculate_policy,
    calculate_policy_with_volume_2,
    calculate_one_shot_policy,
)
check_goal = False



class MCTS(ABC):
    """Base MCTS class.

    The base MCTS class implements functionality that is common for either discrete or
    continuous action spaces. This is specifically:
        - The calculation of the value target.
        - Epsilon-greedy action selection.
        - Selection phase of the MCTS.
        - Expansion phase of the MCTS.
        - Backup phase of the MCTS.
        - Return of the final search results.

    The search itself, adding of the value targets and the selection phase must be implemented
    differently for discrete and continuous action spaces due to progressive widening.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        n_rollouts: int,
        c_uct: float,
        gamma: float,
        epsilon: float,
        device: str,
        V_target_policy: str,
        root_state: np.ndarray,
    ) -> None:
        """Constructor.

        Parameters
        ----------
        model: torch.nn.Module
            Point to the network model used to guide the search.
        n_rollouts: int
            Number of search traces per execution of the MCTS search.
        c_uct: float
            UCT exploration term constant.
        gamma: float
            Discount factor for the backup phase of the MCTS.
        epsilon: float
            Epsilon constant for epsilon greedy action selection.
        device: str
            Device for the search execution. Can be either "cpu" or "gpu".
        V_target_policy: str
            Method for calculating the value targets. Can be either "on_policy", "off_policy" or "greedy".
        root_state: np.ndarray
            Environment state associated with the root node.
        """
        self.device = torch.device(device)
        self.root_node = None
        self.root_state = root_state
        self.model = model
        self.n_rollouts = n_rollouts
        self.c_uct = c_uct
        self.gamma = gamma
        self.epsilon = epsilon
        self.V_target_policy = V_target_policy

        self.stats = Object()
        self.stats.pretty_print = lambda : None
        self.backprop_mode = "standard"

    @abstractmethod
    def selectionUCT(self, node: Node) -> Action:
        """Interface for the selection method. Must be implemented differently for both action spaces"""
        ...

    @abstractmethod
    def search(self, Env: gym.Env) -> None:
        """Interface method for executing the search."""
        ...

    @staticmethod
    def get_on_policy_value_target(Q: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Calculate the on-policy value target.

        The on-policy value target is the sum of the root action counts weighted by
        the visitation count distribution. The visitation count distribution is obtained
        by dividing the visitation counts with the total sum of counts at the root.

        Parameters
        ----------
        Q: np.ndarray
            Q values of the root node actions
        counts: np.ndarray
            Visitation counts of the root node actions.

        Returns
        -------
        np.ndarray
            Scalar numpy array containing the value target.
        """
        return np.sum((counts / np.sum(counts)) * Q)

    @staticmethod
    def get_off_policy_value_target(Q: np.ndarray) -> Any:
        """Calculate the off-policy value target.

        The off policy value target is the maximum action value at the root node.
        This is the value target proposed in the A0C paper:
        https://arxiv.org/pdf/1805.09613.pdf.

        Parameters
        ----------
        Q: np.ndarray
            Action values at the root node.

        Returns
        -------
        Any
            Scalar numpy array containing the value target.
        """
        return Q.max()

    def get_greedy_value_target(self, final_selection: str) -> Any:
        """Calculate the greedy value target.

        The greedy value target descends down the tree selecting the action with the
        highest action value/highest visitation count until a leaf node is reached.
        This action's Q-value is then returned as value target.
        More information about this value target can be found here:
        https://ala2020.vub.ac.be/papers/ALA2020_paper_18.pdf.

        Parameters
        ----------
        final_selection: str
            Final selection policy used in the search. Can be "max_value" or "max_visit".

        Returns
        -------
        Any
            Scalar value target.
        """
        assert self.root_node is not None
        node = self.root_node

        while node.terminal and node.has_children:
            if final_selection == "max_value":
                Q = np.array(
                    [child_action.Q for child_action in self.root_node.child_actions]
                )
                child = node.child_actions[Q.argmax()].child_node
            else:
                counts = np.array(
                    [child_action.n for child_action in node.child_actions]
                )
                child = node.child_actions[counts.argmax()].child_node

            if not child:
                break
            else:
                node = child

        Q = np.array([child_action.Q for child_action in node.child_actions])
        return Q.max()

    def epsilon_greedy(self, node: Node, UCT: np.ndarray) -> Action:
        """Implementation of epsilon greedy action selection.

        Parameters
        ----------
        node: Node
            Node from which a child action should be selected.
        UCT: np.ndarray
            UCT values of the child actions in the passed node.

        Returns
        -------
        Action
            Action selected by this algorithm.
        """
        if random.random() < self.epsilon:
            # return a random child if the epsilon greedy conditions are met
            return node.child_actions[random.randint(0, len(node.child_actions) - 1)]
        else:
            winner = argmax(UCT)
            return node.child_actions[winner]

    @staticmethod
    def selection(action: Action) -> Optional[Node]:
        """MCTS selection phase. Select the child node of the chosen action.

        When this method returns None, the search proceeds with the expansion stage.

        Parameters
        ----------
        action: Action
            Action whose child node should be selected.

        Returns
        -------
        Optional[Node]
            Child node of the action.
        """
        return action.child_node

    @staticmethod
    def expansion(
        action: Action, state: np.ndarray, reward: float, terminal: bool
    ) -> Node:
        """Expand the tree by adding a new child node given an action.

        Parameters
        ----------
        action: Action
            Action that leads to the newly created node.
        state: np.ndarray
            Environment state of the new node.
        reward: float
            Reward obtained from the environment transition that leads to the new node.
        terminal: bool
            Flag indicating whether the new state is terminal or not.

        Returns
        -------
        Node
            Node wrapping the passed environment state.
        """
        node = action.add_child_node(state, reward, terminal)
        return node

    def backprop(self, node: Node, gamma: float) -> None:
        R = node.V
        while node.parent_action is not None:
            if node.has_children and "greedy" in self.backprop_mode:
                optimistic_R = max([action.Q for action in node.child_actions])
            R = node.r + gamma * R
            if "very_greedy" in self.backprop_mode:
                R = max(1/(1-gamma)*node.r, R)
            action = node.parent_action
            action.update(R)
            if node.has_children and "greedy" in self.backprop_mode:
                action.Q = R
            node.V = action.Q
            node = action.parent_node
            node.update_visit_counts()

    def return_results(
        self, final_selection: str, node = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if node == None: 
            node = self.root_node
        assert node is not None
        """Returns the root node statistics once an MCTS stage has been completed.

        Parameters
        ----------
        final_selection: str
            Policy according to which the final action should be chosen. Needed for the
            calculation of the greedy value targets.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Tuple containing the:
                - Root node state.
                - Actions selected at the root node.
                - Root node visitation counts.
                - Root node action values.
                - Root node value targets.
        """
        assert node is not None
        actions = np.array(
            [child_action.action for child_action in node.child_actions]
        )
        counts = np.array(
            [child_action.n for child_action in node.child_actions]
        )

        Q = np.array([child_action.Q for child_action in node.child_actions])

        if self.V_target_policy == "greedy":
            V_target = self.get_greedy_value_target(final_selection)
        elif self.V_target_policy == "on_policy":
            V_target = self.get_on_policy_value_target(Q, counts)
        else:
            V_target = self.get_off_policy_value_target(Q)

        return node.state, actions.squeeze(), counts, Q, V_target

    def select_action(self, node):
        actions = node.child_actions
        Qs = np.array([child_action.Q for child_action in node.child_actions])
        action_node = actions[Qs.argmax()]
        return action_node

    def getPath(self, node = None):
        return None
        if node == None:
            node = self.root_node
        assert node is not None

        if len(node.child_actions) == 0:
            return [node.state], []
        else:
            action_node = self.select_action(node)
            if not hasattr(action_node, 'child_node') or action_node.child_node == None:
                return [], []
            else: 
                state_sequence, action_sequence = self.getPath(node = action_node.child_node)
                new_state_sequence  = [node.state.tolist()] + state_sequence
                if self.Env.geometric: 
                    new_action_sequence = [self.Env.map_action(node.state, action_node.action).tolist()] + action_sequence
                else:
                    new_action_sequence = [action_node.action.tolist()] + action_sequence
                return new_state_sequence, new_action_sequence

    def getBestPath(self, whatever):
        return self.getPath(node = self.root_node)

    def getRoadmap(self, use_objects=False):
        """Returns a graph (V,E) where V contains states and E contains
        triples (i,j,u) where control u connnects V[i] to V[j]"""
        V = []
        E = []
        n = self.root_node
        if n is None:
            return (V,E)
        if use_objects:
            V.append(n)
        else: 
            V.append(n.state.tolist())
        q = [(n,0)]
        while len(q) > 0:
            n,i = q.pop()
            for action_node in n.child_actions:
                j = len(V)
                # E.append((i,j,action_node.action.tolist()))
                if hasattr(action_node, 'child_node') and action_node.child_node != None:
                    if self.Env.geometric: 
                        # action = self.Env.map_action(n.state, action_node.action)
                        # action = self.Env.map_action(n.state, action_node.action)
                        action = action_node.child_node.state
                    else:
                        action = action_node.action
                    E.append((i,j,action.tolist()))
                    if use_objects:
                        V.append(action_node.child_node)
                    else: 
                        V.append(action_node.child_node.state)
                    q.append((action_node.child_node,j))
        return V, E


class MCTSDiscrete(MCTS):
    """Implementation of the MCTS algorithm for discrete action spaces.

    Assumes that the number of actions in each state is finite and does not change over time.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        num_actions: int,
        n_rollouts: int,
        c_uct: float,
        gamma: float,
        epsilon: float,
        V_target_policy: str,
        device: str,
        root_state: np.ndarray,
    ):
        """Constructor.

        Parameters
        ----------
        model: torch.nn.Module
            Point to the network model used to guide the search.
        num_actions: int
            Number of available actions in each environment state.
        n_rollouts: int
            Number of search traces per execution of the MCTS search.
        c_uct: float
            UCT exploration term constant.
        gamma: float
            Discount factor for the backup phase of the MCTS.
        epsilon: float
            Epsilon constant for epsilon greedy action selection.
        V_target_policy: str
            Method for calculating the value targets. Can be either "on_policy", "off_policy" or "greedy".
        device: str
            Device for the search execution. Can be either "cpu" or "gpu".
        root_state: np.ndarray
            Environment state associated with the root node.
        """
        super().__init__(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=c_uct,
            gamma=gamma,
            epsilon=epsilon,
            V_target_policy=V_target_policy,
            device=device,
            root_state=root_state,
        )

        self.num_actions = num_actions

    def initialize_search(self) -> None:
        """Initialize the search at the root node. This includes concretely:
            - Construction of a Node object from the environment state passed to this class.
            - Check whether the root node is terminal or not.

        In case the tree is reused, no new root is constructed.
        """
        if self.root_node is None:
            self.root_node = NodeDiscrete(  # type: ignore[assignment]
                self.root_state,
                r=0.0,
                terminal=False,
                parent_action=None,
                num_actions=self.num_actions,
            )
        else:
            # continue from current root
            self.root_node.parent_action = None
        if self.root_node.terminal:  # type: ignore[attr-defined]
            raise ValueError("Can't do tree search from a terminal node")

    def evaluation(self, node: NodeDiscrete) -> None:
        """Use the neural network to evaluate a node.

        Evaluation of a node consists of adding a value estimate and prior probabilities
        for all available actions at the node.

        Parameters
        ----------
        node: NodeDiscrete
            Node to be evaluated.
        """
        state = (
            torch.from_numpy(
                node.state[
                    None,
                ]
            )
            .float()
            .to(self.device)
        )

        node.V = (
            np.squeeze(self.model.predict_V(state))  # type: ignore[operator]
            if not node.terminal
            else np.array(0.0)
        )
        assert node.V.shape == ()

        node.child_actions = [
            ActionDiscrete(a, parent_node=node, Q_init=node.V)
            for a in range(node.num_actions)
        ]
        node.priors = self.model.predict_pi(state).flatten()  # type:ignore[operator]

    def search(self, Env: gym.Env) -> None:
        """Execute the MCTS search.

        The MCTS algorithm relies on knowing the environment's transition dynamics to
        perform rollouts. In the case of OpenAI gym this means that the environment has to
        be passed. It is then copied in this method before each search trace. A total
        of n_rollouts searches are executed.

        Parameters
        ----------
        Env: gym.Env
            OpenAI gym environment
        """

        self.initialize_search()

        assert self.root_node is not None

        # add network estimates to the root node
        self.evaluation(self.root_node)
        for i in range(self.n_rollouts):
            # reset to root for new trace
            node = self.root_node

            # copy original Env to rollout from
            mcts_env = copy.deepcopy(Env)
            # self.env = mcts_env

            while not node.terminal:
                action = self.selectionUCT(node)
                # action = np.squeeze(self.selectionUCT(node))

                # take step
                new_state, reward, terminal, _ = mcts_env.step(action.action)
                # self.env = mcts_env
                if hasattr(action, "child_node"):
                    # selection
                    node = self.selection(action)
                    continue
                else:
                    # expansion
                    node = self.expansion(action, new_state, reward, terminal)

                    # Evaluate node -> Add distribution and value estimate
                    self.evaluation(node)
                    break

            self.backprop(node, self.gamma)

    def selectionUCT(self, node: NodeDiscrete) -> Action:  # type: ignore[override]
        """UCT selection method for discrete action spaces.

        Calculates the UCT value for all actions of a node. If enabled, epsilon-greedy
        action selection is performed.

        Parameters
        ----------
        node: NodeDiscrete
            Node for which a child action should be selected.

        Returns
        -------
        Action
            Best action according to UCT or epsilon-greedy.
        """
        assert node.priors is not None
        UCT = np.array(
            [
                child_action.Q
                + prior * self.c_uct * (np.sqrt(node.n + 1) / (child_action.n + 1))
                for child_action, prior in zip(node.child_actions, node.priors)
            ]
        )
        if self.epsilon == 0:
            # do standard UCT action selection if epsilon=0
            winner = argmax(UCT)
            return node.child_actions[winner]
        else:
            return self.epsilon_greedy(node=node, UCT=UCT)

    def forward(self, action: int, state: np.ndarray) -> None:
        """Moves the root node forward.

        This method implements tree reuse. The action selected in the environment leads to
        a state which is the new root node of the tree. Through this the search tree is
        preserved.

        Parameters
        ----------
        action: int
            Action selected in the environment.
        state: np.ndarray
            State obtained by selecting the passed action.
        """
        assert self.root_node is not None
        if not hasattr(self.root_node.child_actions[action], "child_node"):
            self.root_node = None
            self.root_state = state
        elif (
            np.linalg.norm(
                self.root_node.child_actions[action].child_node.state - state
            )
            > 0.01
        ):
            print(
                "Warning: this domain seems stochastic. Not re-using the subtree for next search. "
                + "To deal with stochastic environments, implement progressive widening."
            )
            self.root_node = None
            self.root_state = state
        else:
            self.root_node = self.root_node.child_actions[action].child_node


class MCTSContinuous(MCTS):
    """AlphaZero-Continuous: UCB with progressive widening for continuous action spaces.

    Paper baseline. Action selection uses a policy-weighted UCB score; the number
    of expanded actions at each node grows as O(n^kappa) via progressive widening.
    Selection does not adapt based on observed rewards — the branching schedule is
    determined solely by visit counts.

    Labeled "AlphaZero-Continuous" in the paper.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        n_rollouts: int,
        c_uct: float,
        c_pw: float,
        kappa: float,
        gamma: float,
        epsilon: float,
        V_target_policy: str,
        device: str,
        root_state: np.ndarray,
    ):
        """Constructor.

        Parameters
        ----------
        model: torch.nn.Module
            Point to the network model used to guide the search.
        n_rollouts: int
            Number of search traces per execution of the MCTS search.
        c_uct: float
            UCT exploration term constant.
        c_pw: float
            Progressive widening factor.
        kappa: float
            Progressive widening exponent.
        gamma: float
            Discount factor for the backup phase of the MCTS.
        epsilon: float
            Epsilon constant for epsilon greedy action selection.
        V_target_policy: str
            Method for calculating the value targets. Can be either "on_policy", "off_policy" or "greedy".
        device: str
            Device for the search execution. Can be either "cpu" or "gpu".
        root_state: np.ndarray
            Environment state associated with the root node.
        """
        super().__init__(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=c_uct,
            gamma=gamma,
            epsilon=epsilon,
            V_target_policy=V_target_policy,
            device=device,
            root_state=root_state,
        )

        self.c_pw = c_pw
        self.kappa = kappa
        self.backprop_mode="greedy"

    def initialize_search(self) -> None:
        """Initialize the search at the root node. This includes concretely:
            - Construction of a Node object from the environment state passed to this class.
            - Check whether the root node is terminal or not.

        Note that tree reuse is not possible for continuous domains.
        """
        self.root_node = NodeContinuous(  # type: ignore[assignment]
            self.root_state, r=0.0, terminal=False, parent_action=None
        )
        if self.root_node.terminal:  # type: ignore[attr-defined]
            raise ValueError("Can't do tree search from a terminal node")
        self.global_n = 1

    def add_value_estimate(self, node: NodeContinuous) -> None:
        """Adds a neural network value estimate to the passed node.

        Parameters
        ----------
        node: NodeContinuous
            Node which should be evaluated.
        """
        state = (
            torch.from_numpy(
                node.state[None,]
            )
            .float()
            .to(self.device)
        )
        node.V = (
            np.squeeze(self.model.predict_V(state))  # type: ignore[operator]
            if not node.terminal
            else np.array(1/(1-self.gamma)*node.r)
        )
        if type(node.V) is torch.Tensor:
            node.V = node.V.numpy()
        assert node.V.shape == ()

    def add_pw_action(self, node: NodeContinuous) -> None:
        """Adds a new action to the passed node.

        This method uses the network the evaluate the node and produce a distribution
        over the action space. From this distribution a new action is sampled and appended
        to the node.
        Note 1: It is inefficient to evaluate the network each time a new action should be sampled.
            It is faster to add the distribution to the node and sample from it multiple times.
            This works as the generated distribution is deterministic given a state. The version
            implemented in this class is slower. Since the used neural networks are small it does
            not matter too much.
        Note 2: This method does not check whether the criterion for progressive widening is met.

        Parameters
        ----------
        node: NodeContinuous
            Node to which a new action should be added.
        """
        state = (
            torch.from_numpy(
                node.state[
                    None,
                ]
            )
            .float()
            .to(self.device)
        )
        action = self.model.sample_action(state)  # type: ignore[operator]
        action = action.reshape(-1)#.squeeze()
        new_child = ActionContinuous(action, parent_node=node, Q_init=node.V)
        node.child_actions.append(new_child)


    def planMore(self, n):
        Env = self.Env
        save_state = True
        # save_state = False
        if save_state:
            self.root_node.saved_state = Env.get_save_state()


        for i in range(n):
            # reset to root for new trace
            node = self.root_node
            self.global_n += 1

            if save_state:
                mcts_env = copy.deepcopy(Env)
                if check_goal: assert mcts_env.goal is not None
            else:
                mcts_env = copy.deepcopy(Env)
                if check_goal: assert mcts_env.goal is not None

            self.depth = 0
            terminal = False
            while not node.terminal and not terminal:
                action = self.selectionUCT(node)
                self.depth += 1
                if save_state:
                    pass
                else:
                    new_state, reward, terminal, _ = mcts_env.step(action.action)

                if hasattr(action, "child_node"):
                    node = self.selection(action)
                    continue
                elif type(action) == type(None):
                    continue
                else:
                    if save_state:
                        mcts_env.restore_save_state(node.saved_state)
                        new_state, reward, terminal, _ = mcts_env.step(action.action)
                    else:
                        pass
                    node = self.expansion(
                        action, np.squeeze(new_state), reward, terminal
                    )
                    if save_state:
                        node.saved_state = mcts_env.get_save_state()
                    else:
                        pass
                    self.add_value_estimate(node)
                    break

            self.backprop(node, self.gamma)

        if save_state:
            mcts_env.restore_save_state(self.root_node.saved_state)

    def search(self, Env: gym.Env) -> None:
        """Execute the MCTS search.

        The MCTS algorithm relies on knowing the environment's transition dynamics to
        perform rollouts. In the case of OpenAI gym this means that the environment has to
        be passed. It is then copied in this method before each search trace. A total
        of n_rollouts searches are executed.

        Parameters
        ----------
        Env: gym.Env
            OpenAI gym environment
        """

        self.initialize_search()
        assert self.root_node is not None
        self.add_value_estimate(self.root_node)
        self.add_pw_action(self.root_node)
        self.Env = Env
        self.planMore(self.n_rollouts)


    def ucb(self, parent_node: NodeContinuous, action_node: ActionContinuous):
        # try: 
        return action_node.Q + self.c_uct * (np.sqrt(parent_node.n + 1) / (action_node.n + 1))

    def selectionUCT(self, node: NodeContinuous) -> Action:  # type: ignore[return-value, override]
        """UCT selection method for continuous action spaces.

        The method first checks for progressive widening. If widening is performed, no
        UCT is needed and the newly generated action is returned.
        Otherwise we proceed with regular UCT selection and use epsilon-greedy if enabled

        Parameters
        ----------
        node: NodeContinuous
            Node for which an action should be selected.

        Returns
        -------
        Action
            Action that is either:
                - Newly generated through progressive widening.
                - The action with the highest UCT value.
                - A random action from epsilon-greedy if enabled.
        """
        # no epsilon greedy if we add a node with progressive widening
        if node.check_pw(self.c_pw, self.kappa):
            self.add_pw_action(node)
            return node.child_actions[-1]
        else:
            UCT = np.array(
                [
                    self.ucb(node, child_action)
                    for child_action in node.child_actions
                ]
            )
            if self.epsilon == 0:
                # do standard UCT action selection if epsilon=0
                winner = argmax(UCT)
                return node.child_actions[winner]
            else:
                return self.epsilon_greedy(node=node, UCT=UCT)



class HOOT(MCTSContinuous):
    """POLY-HOOT: MCTS with a Hierarchical Optimistic Optimization (HOO) bandit per node.

    Paper baseline. Each tree node maintains a POLY_HOO bandit that partitions
    the continuous action space hierarchically and selects actions via upper
    confidence bounds on each partition cell. Unlike progressive widening, HOO
    adapts its branching based on observed values rather than a fixed schedule.

    Labeled "POLY-HOOT" in the paper.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        n_rollouts: int,
        c_uct: float,
        c_pw: float,
        kappa: float,
        gamma: float,
        epsilon: float,
        V_target_policy: str,
        device: str,
        root_state: np.ndarray,
    ):
        super().__init__(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=c_uct,
            c_pw=c_pw,
            kappa=kappa,
            gamma=gamma,
            epsilon=epsilon,
            V_target_policy=V_target_policy,
            device=device,
            root_state=root_state,
        )



    def initialize_search(self) -> None:
        self.root_node = HOOTNode(
            state=self.root_state, r=0,
            terminal=False, parent_action=None,
            dim=self.model.action_dim,
            device=self.device,
        )
        if self.root_node.terminal:  # type: ignore[attr-defined]
            raise ValueError("Can't do tree search from a terminal node")
        self.global_n = 1


    def search(self, Env: gym.Env) -> None:
        self.initialize_search()
        assert self.root_node is not None
        self.add_value_estimate(self.root_node)
        self.selectionUCT(self.root_node)
        self.Env = Env
        self.planMore(self.n_rollouts)

    def selectionUCT(self, node: HOOTNode) -> Action:
        KEY_DECIMAL = 4
        raw_action = node.hoo.select_action().tolist()
        action = [round(a, KEY_DECIMAL) for a in raw_action]
        if tuple(action) in node.children:
            return node.children[tuple(action)]
        else:
            child_action = HOOTAction(np.array(action), parent_node=node, Q_init=node.V)
            node.children[tuple(action)] = child_action
            node.child_actions = list(node.children.values())
            return child_action
    @staticmethod
    def expansion(
        action: Action, state: np.ndarray, reward: float, terminal: bool
    ) -> Node:
        node = action.add_child_node(state, reward, terminal)
        return node

    @staticmethod
    def backprop(node: Node, gamma: float) -> None:
        original_node = node
        R = node.V
        node.hoo.update(R)
        # loop back-up until root is reached
        while node.parent_action is not None:
            R = node.r + gamma * R
            action = node.parent_action
            action.update(R)
            assert action.Q.shape == ()
            node = action.parent_node
            node.hoo.update(R)
            node.update_visit_counts()

    def return_results(
        self, final_selection: str, node = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if node == None: 
            node = self.root_node
        assert node is not None
        actions = np.array(
            [child_action.action for child_action in node.child_actions]
        )
        counts = np.array(
            [child_action.n for child_action in node.child_actions]
        )

        Q = np.array([child_action.Q for child_action in node.child_actions])

        if self.V_target_policy == "greedy":
            V_target = self.get_greedy_value_target(final_selection)
        elif self.V_target_policy == "on_policy":
            V_target = self.get_on_policy_value_target(Q, counts)
        else:
            V_target = self.get_off_policy_value_target(Q)

        return node.state, actions.squeeze(), counts, Q, V_target

    def select_action(self, node):
        actions = node.child_actions
        Qs = np.array([child_action.Q for child_action in node.child_actions])
        action_node = actions[Qs.argmax()]
        return action_node


    def add_value_estimate(self, node: NodeContinuous) -> None:
        state = (torch.from_numpy(node.state[None,]).float().to(self.device))

        node.V = (
            np.squeeze(self.model.predict_V(state))  
            if not node.terminal
            else np.array(0.0)
        )

        if type(node.V) is torch.Tensor:
            node.V = node.V.numpy()
        assert node.V.shape == ()


class MCTSCountBased(MCTSContinuous):
    """AlphaZero-Continuous with Count-Based Exploration (CBE).

    Adds a KD-tree exploration bonus to the UCB score, encouraging visits to
    novel regions of state space.  Labeled "AlphaZero w/ CBE" in the paper.

    The KD-tree is built externally (one per episode) by maze_difficulty_closed_loop.py
    and injected via NGUAgent.set_kd_tree(). The bonus is
    sqrt(N) / (kernel_density + eps), which grows with total visit count N and
    shrinks as a state becomes more densely visited.
    """

    def expansion(self, action: Action, state: np.ndarray, reward: float, terminal: bool) -> Node:
        node = action.add_child_node(state, reward, terminal)
        node.exploration_bonus = self.kd_tree.exploration_bonus(state.tolist())
        action.exploration_bonus = node.exploration_bonus
        return node

    def ucb(self, parent_node: NodeContinuous, action_node: ActionContinuous):
        if not hasattr(action_node, "child_node"):
            exploration_bonus = 10
        else:
            exploration_bonus = action_node.exploration_bonus
        return (
            action_node.Q
            + self.c_uct * exploration_bonus / self.epoch
            + self.c_uct * (np.sqrt(parent_node.n + 1) / (action_node.n + 1))
        )


class VolumeMCTS(MCTSContinuous):
    """Volume-MCTS: state-occupancy-regularized planning with KD-tree volume tracking.

    The main algorithm from "Provably Efficient Long-Horizon Exploration in Monte
    Carlo Tree Search through State Occupancy Regularization" (ICML 2024).

    Key ideas:
    - A KD-tree partitions the visited state space into Voronoi cells and tracks
      per-cell volume as a proxy for how densely each region has been explored.
    - Action selection solves the occupancy-regularized objective, weighting each
      child action proportional to its subtree volume.
    - Value estimates blend the neural network with a KDTreeValue spatial running
      average, trading off bias and variance.
    - Backprop updates the KDTreeValue running average and propagates
      pessimistic_value up the tree for best-path identification in return_results.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        n_rollouts: int,
        c_uct: float,
        c_pw: float,
        kappa: float,
        gamma: float,
        epsilon: float,
        V_target_policy: str,
        device: str,
        root_state: np.ndarray,
        observation_bounds: list,
    ):
        super().__init__(
            model=model,
            n_rollouts=n_rollouts,
            c_uct=c_uct,
            c_pw=c_pw,
            kappa=kappa,
            gamma=gamma,
            epsilon=epsilon,
            V_target_policy=V_target_policy,
            device=device,
            root_state=root_state,
        )
        self.lo = list(observation_bounds[0])
        self.hi = list(observation_bounds[1])
        self.action_weight = 0.01
        self.backprop_mode = "kernel_very_greedy_stationary"
        self.lambda_coeff = c_uct
        self.KDTree_constructor = KDTreeValue

    def initialize_search(self) -> None:
        self.kd_tree = self.KDTree_constructor(lo=self.lo, hi=self.hi)
        self.root_node = KDNodeContinuous(
            self.root_state, r=0.0, terminal=False, parent_action=None
        )
        self.kd_tree.add(self.root_node.state, self.root_node)
        self.root_node.prob = 1
        self.root_node.base_prob = 1
        self.root_node.upstream_reward = 0
        self.root_node.depth = 0
        self.total_volume = self.root_node.children_density()
        assert self.root_node.local_volume is not None
        if self.root_node.terminal:
            raise ValueError("Can't do tree search from a terminal node")
        self.global_n = 1

    def add_pw_action(self, node: KDNodeContinuous) -> None:
        state = torch.from_numpy(node.state[None,]).float().to(self.device)
        action, log_prob = self.model.sample_action(state, log_prob=True)
        action = action.reshape(-1)
        new_child = KDActionContinuous(action, parent_node=node, Q_init=node.V,
            log_prob=log_prob.item())
        new_child.upstream_reward = node.upstream_reward
        new_child.depth = node.depth
        node.child_actions.append(new_child)

    def expansion(self, action: Action, state: np.ndarray, reward: float, terminal: bool) -> Node:
        node = action.add_child_node(state, reward, terminal)
        node.prob = action.prob
        node.base_prob = action.base_prob
        node.upstream_reward = action.upstream_reward + reward
        node.depth = action.depth + 1
        self.check_local_volume(action.parent_node)
        kd_node = self.kd_tree.add(state, node)
        self.total_volume == self.root_node.children_density()
        if not hasattr(node, 'children_volume') or node.children_volume is None:
            node.set_new_local_volume(node.state, node.state, 1e-8)
        assert node.local_volume is not None
        return node

    def check_local_volume(self, node):
        node.local_volume
        if node.parent_action:
            self.check_local_volume(node.parent_action.parent_node)

    def selection(self, action):
        node = action.child_node
        node.prob = action.prob
        node.base_prob = action.base_prob
        return node

    def env_copy(self, env):
        mcts_env = copy.deepcopy(env)
        if not hasattr(mcts_env, "goal"):
            mcts_env.goal = copy.deepcopy(env.goal)
        if check_goal:
            assert mcts_env.goal is not None
        return mcts_env

    def planMore(self, n):
        Env = self.Env
        save_state = True
        if save_state:
            self.root_node.saved_state = Env.get_save_state()
            self.root_node.goal_obs = copy.deepcopy(Env.get_goal_obs())

        for i in range(n):
            node = self.root_node
            self.global_n += 1

            if save_state:
                mcts_env = self.env_copy(Env)
            else:
                mcts_env = copy.deepcopy(Env)
                if check_goal:
                    assert mcts_env.goal is not None

            self.depth = 0
            terminal = False
            while not node.terminal and not terminal:
                action = self.selectionUCT(node)
                self.depth += 1
                if not save_state:
                    new_state, reward, terminal, _ = mcts_env.step(action.action)

                if hasattr(action, "child_node"):
                    node = self.selection(action)
                    continue
                elif type(action) == type(None):
                    continue
                else:
                    if save_state:
                        mcts_env.restore_save_state(node.saved_state)
                        new_state, reward, terminal, _ = mcts_env.step(action.action)
                    node = self.expansion(action, np.squeeze(new_state), reward, terminal)
                    if save_state:
                        node.saved_state = mcts_env.get_save_state()
                        node.goal_obs = copy.deepcopy(mcts_env.get_goal_obs())
                    self.add_value_estimate(node)
                    break

            self.backprop(node, self.gamma, terminal=terminal)

        if save_state:
            mcts_env.restore_save_state(self.root_node.saved_state)

    def preprocess_return_results(self):
        self.root_node.depth = 0
        self.root_node.base_prob = 1
        self.preprocess_return_results_helper(self.root_node)

    def preprocess_return_results_helper(self, node):
        policy = calculate_one_shot_policy(node, self.global_n,
            self.epoch, self.gamma**self.depth,
            with_pw=True, global_total_volume=self.total_volume)

        node.prob = (1 - self.gamma + self.gamma * policy[-1]) * node.base_prob
        node.density = node.prob / node.local_unweighted_density()

        if len(node.child_actions) > 0:
            node.new_value = node.r + policy[-1] * node.r / (1 - self.gamma) + self.gamma * sum(
                policy[i] * action.Q
                for i, action in enumerate(node.child_actions)
            )
        else:
            node.new_value = node.V

        for i, action in enumerate(node.child_actions):
            next_node = action.child_node
            next_node.base_prob = node.base_prob * policy[i]
            self.preprocess_return_results_helper(next_node)

    def return_results(
        self, final_selection: str, node=None
    ) -> dict:
        if node is None:
            node = self.root_node
        assert node is not None

        # Base dict with model outputs
        actions = np.stack([ca.action for ca in node.child_actions])
        counts = np.array([ca.n for ca in node.child_actions])
        Q = np.array([ca.Q for ca in node.child_actions])

        if self.V_target_policy == "greedy":
            V_target = self.get_greedy_value_target(final_selection)
        elif self.V_target_policy == "on_policy":
            V_target = self.get_on_policy_value_target(Q, counts)
        else:
            V_target = self.get_off_policy_value_target(Q)

        state_tensor = torch.from_numpy(node.state).float().to(self.device)
        policy_output = self.model(state_tensor)

        policy_dict = {
            'mu': policy_output[0].detach(),
            'sigma': policy_output[1].detach(),
            'V_hat': policy_output[-1].detach(),
            'state': node.state,
            'actions': np.reshape(actions, (-1, self.model.action_dim)),
            'lambda': node.n**(-0.5),
            'counts': counts,
            'Qs': Q,
            'V_target': V_target,
            'n': node.n,
        }

        # Volume fields
        policy_dict['total_volume'] = self.total_volume
        policy_dict['hi'] = node.hi
        policy_dict['lo'] = node.lo
        policy_dict['prob'] = node.prob
        policy_dict['base_prob'] = node.base_prob
        policy_dict['unweighted_volume'] = node.children_unweighted_density() / self.total_volume
        policy_dict['inv_density'] = node.children_inv_density() / self.total_volume
        policy_dict['root_state'] = self.root_state

        # Volume-weighted policy
        vol_policy = calculate_policy_with_volume_2(node, self.global_n, self.gamma**self.depth,
            with_pw=False, global_total_volume=self.total_volume)
        policy_dict['policy'] = [vol_policy[i] for i in range(len(node.child_actions))]

        # Density-penalised nearby value for traj_value (intermediate V_target estimate)
        c = 1 / (1 - self.gamma) * np.log(self.global_n)
        nearby_V = self.kd_tree.nearby_with_penalty(
            node.state.tolist(),
            lambda location, x: x.V - c * np.linalg.norm(x.state - node.state)
        )
        one_shot_V = max(nearby_V, node.V, getattr(node, "new_value", node.V))
        policy_dict['traj_value'] = node.upstream_reward + self.gamma**node.depth * one_shot_V

        # Final V_target from KDTreeValue running average; volume/local_volume use node.density
        policy_dict['V_target'] = self.kd_tree.the_value_from_halfway_down(node.state.tolist())
        policy_dict['children_unweighted_density'] = [
            action.children_unweighted_density() / self.total_volume
            for action in node.child_actions
        ]
        policy_dict['local_volume'] = node.local_unweighted_density()
        policy_dict['volume'] = node.density

        return policy_dict

    def selectionUCT(self, node: NodeContinuous) -> Action:
        if len(node.child_actions) == 0:
            self.add_pw_action(node)
            action = node.child_actions[-1]
            action.prob = node.prob
            action.base_prob = node.base_prob
            return action

        assert type(node.V) is np.ndarray and node.V.shape == ()

        for action in node.child_actions:
            if not hasattr(action, "child_node"):
                action.prob = node.prob
                action.base_prob = node.base_prob
                return action

        if hasattr(node, "parent_action") and node.parent_action is not None:
            node.prev_volume = node.parent_action.parent_node.prev_volume + node.local_density()
        else:
            node.prev_volume = node.local_density()

        node.V = np.array(self.kd_tree.the_value_from_halfway_down(node.state.tolist()))
        for action in node.child_actions:
            action.Q = self.kd_tree.the_value_from_halfway_down(action.child_node.state.tolist())
        policy = calculate_policy_with_volume_2(node,
            self.global_n, self.gamma**self.depth,
            with_pw=True, global_total_volume=self.total_volume,
            lambda_coeff=self.lambda_coeff)

        N = len(node.child_actions) + 1
        action_index = np.random.choice(list(range(N)), p=policy)
        action = (node.child_actions + [PWAction(node)])[action_index]
        action.prob = policy[action_index] * node.prob
        action.base_prob = 1/N * node.base_prob
        if type(action) is PWAction:
            self.add_pw_action(node)
            new_action = node.child_actions[-1]
            new_action.prob = action.prob
            new_action.base_prob = action.base_prob
            action = new_action
        return action

    def backprop(self, node: Node, gamma: float, terminal=False) -> None:
        R = node.V
        assert type(node.V) is np.ndarray
        if terminal:
            R = 1/(1-gamma) * node.r
        pessimistic_R = node.r / (1 - gamma)
        node.pessimistic_value = pessimistic_R
        self.kd_tree.backprop(node.state, R)

        while node.parent_action is not None:
            R = max(1/(1-gamma)*node.r, node.r + gamma * R)
            pessimistic_R = max(1/(1-gamma)*node.r, node.r + gamma * pessimistic_R)

            action = node.parent_action
            action.update(R)

            if not hasattr(action, "pessimistic_value"):
                action.pessimistic_value = pessimistic_R
            else:
                action.pessimistic_value = max(pessimistic_R, action.pessimistic_value)

            node.V = np.array(action.Q)
            assert type(node.V) is np.ndarray

            node = action.parent_node
            node.pessimistic_value = max(
                [a.pessimistic_value for a in node.child_actions] + [1/(1-gamma)*node.r]
            )
            pessimistic_R = node.pessimistic_value

            node.update_visit_counts()
            self.kd_tree.backprop(node.state, R)

        node.pessimistic_value = max(
            [a.pessimistic_value for a in node.child_actions] + [1/(1-gamma)*node.r]
        )

    def add_value_estimate(self, node: NodeContinuous) -> None:
        state = torch.from_numpy(node.state[None,]).float().to(self.device)
        nn_V = np.squeeze(self.model.predict_V(state))
        w, n = self.kd_tree.the_value_from_halfway_down(node.state.tolist(), separate_sums=True)
        value = (nn_V + w) / (n + 1)
        node.V = (
            np.array(value)
            if not node.terminal
            else np.array(1/(1-self.gamma)*node.r)
        )
        node.pessimistic_value = node.r / (1 - self.gamma)
        assert type(node.V) is np.ndarray and node.V.shape == ()

    def search(self, Env) -> None:
        self.epoch = getattr(self, 'epoch', 0)
        self.initialize_search()
        assert self.root_node is not None
        self.add_value_estimate(self.root_node)
        self.selectionUCT(self.root_node)
        self.Env = Env
        self.planMore(self.n_rollouts)


class OpenLoopAlphaZero(VolumeMCTS):
    """Open-loop variant of Volume-MCTS.

    Uses standard progressive widening (c_pw, kappa) with the RPO policy
    for action selection, rather than volume-weighted selection.
    Value estimation and backprop are identical to VolumeMCTS.

    Labelled "Open-loop AlphaZero" in the paper.
    """

    def selectionUCT(self, node: NodeContinuous) -> Action:
        if node.check_pw(self.c_pw, self.kappa):
            self.add_pw_action(node)
            action = node.child_actions[-1]
            action.prob = node.prob
            action.base_prob = node.base_prob
            return action
        else:
            lam = self.c_uct * (node.n + 1)**(-1/2)
            policy = calculate_policy(node.child_actions, lam)
            N = len(node.child_actions)
            action_index = np.random.choice(list(range(N)), p=policy)
            action = node.child_actions[action_index]
            action.prob = policy[action_index] * node.prob
            action.base_prob = 1/N * node.base_prob
            return action


class VolumeMCTSHER(VolumeMCTS):
    """Volume-MCTS with HER goal relabelling baked into the tree.

    Extends return_results to include raw goal observations so the agent
    can apply Hindsight Experience Replay offline.

    Used for both the "Volume-MCTS with HER training" and "SST" experiments
    (run_volumeMCTS_optional_HER_training.yaml and run_sst.yaml).
    """

    def return_results(self, final_selection: str, node=None) -> dict:
        if node is None:
            node = self.root_node
        if len(node.child_actions) >= 1:
            policy_dict = super().return_results(final_selection, node)
        else:
            policy_dict = {}
        policy_dict['raw_obs'] = self.Env.get_goal_obs()
        policy_dict['her_reward'] = 0
        return policy_dict

