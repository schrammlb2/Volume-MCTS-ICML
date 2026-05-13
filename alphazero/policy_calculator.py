import numpy as np
from alphazero.helpers import argmax
from alphazero.search.kd_states import KDNodeContinuous, KDActionContinuous, PWAction


# ---------------------------------------------------------------------------
# Root-finding helpers for the RPO normalisation constant alpha
# ---------------------------------------------------------------------------

def bisection_search(f, lower_bound, upper_bound, depth, tolerance):
    """Find a zero of f on [lower_bound, upper_bound] by bisection."""
    mid = (upper_bound + lower_bound) / 2
    f_mid = f(mid)
    if abs(f_mid) < tolerance:
        return mid
    if depth <= 0:
        return mid
    if f_mid > 0:
        return bisection_search(f, mid, upper_bound, depth=depth - 1, tolerance=tolerance)
    else:
        return bisection_search(f, lower_bound, mid, depth=depth - 1, tolerance=tolerance)


def _search(f, lower_bound, upper_bound, f_lower_bound=None, f_upper_bound=None, depth=5):
    return bisection_search(f, lower_bound, upper_bound, depth=depth, tolerance=0.01)


def search(total_prob, alpha_lower_bound, alpha_upper_bound, depth=5):
    """Find alpha such that total_prob(alpha) ≈ 0, returning (alpha, total_prob(alpha)+1)."""
    prob_low = total_prob(alpha_upper_bound)
    prob_high = total_prob(alpha_lower_bound)
    if abs(prob_low) <= 0.001:
        alpha = alpha_upper_bound
    elif abs(prob_high) <= 0.001:
        alpha = alpha_lower_bound
    elif prob_low > 0:
        alpha = alpha_upper_bound
    elif prob_high < 0:
        alpha = alpha_lower_bound
    else:
        alpha = _search(total_prob, alpha_lower_bound, alpha_upper_bound,
                        f_lower_bound=prob_high, f_upper_bound=prob_low, depth=depth)
    est_total_prob = total_prob(alpha) + 1
    if prob_high**2 < (est_total_prob - 1)**2:
        est_total_prob = prob_high + 1
        alpha = alpha_lower_bound
    elif prob_low**2 < (est_total_prob - 1)**2:
        est_total_prob = prob_low + 1
        alpha = alpha_upper_bound
    return alpha, est_total_prob


# ---------------------------------------------------------------------------
# Policy calculators
# ---------------------------------------------------------------------------

def calculate_policy(actions, lam):
    """RPO policy: softmax-like distribution over actions using the RPO objective."""
    if len(actions) == 1:
        return np.array([1.0], dtype=np.float32)

    for action in actions:
        assert action.Q.shape == ()

    assert min(action.Q for action in actions) > -1000

    def normalize(action):
        return action.Q

    single_prob = lambda action, alpha: lam / (alpha - normalize(action)) * (1 / len(actions))
    total_prob = lambda alpha: sum(single_prob(action, alpha) for action in actions) - 1

    alpha_upper_bound = max(normalize(action) + lam for action in actions)
    alpha_lower_bound = max(normalize(action) + lam / len(actions) for action in actions)
    alpha, est_total_prob = search(total_prob, alpha_lower_bound, alpha_upper_bound, depth=10)
    assert 0.9 < est_total_prob < 1.1
    policy = np.concatenate([(single_prob(action, alpha) / est_total_prob).reshape(-1)
                              for action in actions])
    return policy


def calculate_policy_with_volume_2(node, n, gamma_d, with_pw=False, global_total_volume=1,
                                   lambda_coeff=100):
    """Volume-weighted RPO policy used by VolumeMCTS selection.

    Uses local-normalisation mode: n and global_total_volume are replaced by
    node-local counts and densities, and gamma_d is set to 1. This is the
    production configuration (Force_local=True).
    """
    assert type(node) is KDNodeContinuous
    assert type(n) is int

    # Local normalisation: use node-local visit count and density
    n = node.n
    global_total_volume = node.children_density()
    action_weight = 0.0001

    lam = lambda_coeff * n**(-0.5)
    actions = node.child_actions + [PWAction(node)] if with_pw else node.child_actions

    ucb = lambda action: (
        1 / len(actions) * action_weight
        + action.children_density() / node.children_density()
    )
    total_volume = sum(ucb(action) for action in actions)

    if len(actions) == 1:
        return np.array([1.0], dtype=np.float32)

    assert min(action.Q for action in actions) > -1000

    def normalize(action):
        return action.Q  # gamma_d = 1 in local mode

    single_prob = lambda action, alpha: lam / (alpha - normalize(action)) * ucb(action) / total_volume
    total_prob = lambda alpha: sum(single_prob(action, alpha) for action in actions) - 1

    try:
        alpha_upper_bound = max(normalize(action) + lam for action in actions)
        alpha_lower_bound = max(normalize(action) + lam * ucb(action) / total_volume
                                for action in actions)
        assert total_prob(alpha_lower_bound) < 1e18
    except Exception:
        # Policy not efficiently normalizable — return near-greedy distribution
        action_index = argmax(np.stack(
            [single_prob(action, alpha_lower_bound) for action in actions]
        ))
        epsilon = 0.01
        policy = np.array([epsilon if i == action_index else 1
                           for i in range(len(actions))], dtype=float)
        policy /= policy.sum()
        return policy

    alpha, est_total_prob = search(total_prob, alpha_lower_bound, alpha_upper_bound, depth=10)
    policy = np.concatenate([(single_prob(action, alpha) / est_total_prob).reshape(-1)
                              for action in actions])
    return policy


def calculate_one_shot_policy(node, global_n, epoch, gamma_d, with_pw=False,
                               global_total_volume=1):
    """Policy used by preprocess_return_results to assign subtree probabilities.

    Uses global normalisation: n = global_n, volume weighted by global_total_volume.
    This is the production configuration (Force_local=False).
    """
    assert type(node) is KDNodeContinuous
    assert type(global_n) is int

    n = global_n
    action_weight = 0.0

    lam = 1 / (1 + epoch)**(-0.5)
    if with_pw:
        actions = node.child_actions + [PWAction(node, forced_volume=0.02)]
    else:
        actions = node.child_actions

    ucb = lambda action: (
        (node.n + 1)**(-0.5) / len(actions) * action_weight
        + lam / node.prob * action.children_unweighted_density() / global_total_volume
    )
    total_volume = sum(ucb(action) for action in actions)

    if len(actions) == 1:
        return np.array([1.0], dtype=np.float32)

    assert min(action.Q for action in actions) > -1000

    def normalize(action):
        return node.base_prob * action.Q

    single_prob = lambda action, alpha: 1 / (alpha - normalize(action)) * ucb(action) / total_volume
    total_prob = lambda alpha: sum(single_prob(action, alpha) for action in actions) - 1

    try:
        alpha_upper_bound = max(normalize(action) + lam for action in actions)
        alpha_lower_bound = max(normalize(action) + lam * ucb(action) / total_volume
                                for action in actions)
        assert total_prob(alpha_lower_bound) < 1e18
    except Exception:
        action_index = argmax(np.stack(
            [single_prob(action, alpha_lower_bound) for action in actions]
        ))
        epsilon = 0.01
        policy = np.array([epsilon if i == action_index else 1
                           for i in range(len(actions))], dtype=float)
        policy /= policy.sum()
        return policy

    alpha, est_total_prob = search(total_prob, alpha_lower_bound, alpha_upper_bound, depth=10)
    policy = np.concatenate([(single_prob(action, alpha) / est_total_prob).reshape(-1)
                              for action in actions])
    return policy


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    class Object:
        pass

    a1 = Object()
    a1.Q = np.float64(1.0)
    a1.Q = a1.Q.reshape(())

    a2 = Object()
    a2.Q = np.float64(2.0)
    a2.Q = a2.Q.reshape(())

    policy = calculate_policy([a1, a2], lam=1)
    print(policy)
    assert abs(policy.sum() - 1.0) < 1e-4
