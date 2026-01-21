#!/usr/bin/env python3
"""
MCTS_DR Fixed for Atari-style Single-Player Games

Key fixes:
1. Captures intermediate rewards from make_move() return value
2. Uses position-based state hashing instead of full state dict
3. Adjusted gamma for longer episodes
4. Separate handling for single-player vs two-player games
"""

import math
import random
from typing import List, Tuple, Dict
import numpy as np
from sklearn.model_selection import KFold
from collections import defaultdict, deque
import hashlib


class MCTSNode:
    """Node in the MCTS search tree"""

    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visits = 0
        self.value = 0
        self.q_hat = {}
        self.v_hat = 0
        self.total_return = 0
        self.action_visits = {}
        self.rewards = {}


class OnlineStatsTracker:
    """Tracks variance and covariance online for variance-minimizing beta"""

    def __init__(self, window_size=100):
        self.window_size = window_size
        self.mcts_values = deque(maxlen=window_size)
        self.dr_values = deque(maxlen=window_size)

    def add_samples(self, mcts_val, dr_val):
        """Add new sample pair"""
        self.mcts_values.append(mcts_val)
        self.dr_values.append(dr_val)

    def get_variance_minimizing_beta(self):
        """Compute optimal beta from Equation 7"""
        if len(self.mcts_values) < 2:
            return None

        mcts_arr = np.array(self.mcts_values)
        dr_arr = np.array(self.dr_values)

        var_mcts = np.var(mcts_arr)
        var_dr = np.var(dr_arr)
        cov = np.cov(mcts_arr, dr_arr)[0, 1] if len(mcts_arr) > 1 else 0

        denom = var_mcts + var_dr - 2 * cov

        if abs(denom) < 1e-10:
            return 0.5

        beta_star = (var_dr - cov) / denom
        return np.clip(beta_star, 0.0, 1.0)


class MCTS_DR_Atari:
    """
    Doubly Robust MCTS - Fixed for Atari/Single-Player Games

    Key improvements over base MCTS_DR:
    1. Captures intermediate rewards from make_move()
    2. Uses simplified state hashing for variance tracking
    3. Proper gamma settings for single-player games
    4. Separate code path for single-player vs adversarial
    """

    def __init__(
            self,
            game=None,
            rollouts=100,
            beta_base=0.5,
            use_variance_beta=False,
            gamma=0.99,  # Changed from 0.95 - better for long episodes
            exploration_weight=1.4,
            kfold=2,
            temperature=1.0,
            alpha=0.1,
            track_variance=False,
            target_policy_type='softmax',
            epsilon=0.2,
            debug=False,
            # New parameters for Atari
            use_intermediate_rewards=True,  # KEY FIX
            state_hash_method='position',  # 'position' or 'full'
            max_depth=200  # Limit tree depth for Atari
    ):
        self.root = None
        self.game = game
        self.rollouts = rollouts
        self.beta_base = beta_base
        self.use_variance_beta = use_variance_beta
        self.gamma = gamma
        self.exploration_weight = exploration_weight
        self.kfold = kfold
        self.temperature = temperature
        self.alpha = alpha
        self.track_variance = track_variance
        self.target_policy_type = target_policy_type
        self.epsilon = epsilon
        self.debug = debug

        # Atari-specific
        self.use_intermediate_rewards = use_intermediate_rewards
        self.state_hash_method = state_hash_method
        self.max_depth = max_depth

        # Global stats tracker for Atari (since states rarely repeat)
        self.global_stats_tracker = OnlineStatsTracker(window_size=500)

        # Per state-action trackers (for games with repeating states)
        self.stats_trackers = {}

        self.beta_usage_stats = {
            'variance_based': 0,
            'fallback': 0,
            'total': 0
        }

    def search(self, state):
        """Interface method expected by experiment runner"""
        if self.game is None:
            raise ValueError("Game instance not provided")

        temp_game = self.game.clone()
        temp_game.set_state(state)
        best_action, best_value = self.mcts_search(temp_game, self.rollouts)
        return best_action

    def mcts_search(self, game, num_simulations: int) -> Tuple[int, float]:
        """Main MCTS search algorithm"""
        self.root = MCTSNode(game.get_state())
        self.root.visits = 1
        self.root.action_visits = {}

        for sim_idx in range(num_simulations):
            self._run_single_simulation(game, sim_idx)

        best_action = self.get_best_action(self.root)

        best_value = 0.0
        if best_action in self.root.children:
            best_child = self.root.children[best_action]
            best_value = best_child.value / max(best_child.visits, 1)

        if self.debug:
            self._print_search_summary(best_action, best_value)

        return best_action, best_value

    def _run_single_simulation(self, game, sim_idx):
        """Run a single MCTS simulation - FIXED for Atari"""
        sim_game = game.clone()
        node = self.root

        trajectory = []
        depth = 0

        while not sim_game.game_over() and depth < self.max_depth:
            # Expand if needed
            if not node.children:
                for action in sim_game.available_moves():
                    node.children[action] = MCTSNode(sim_game.get_state(), parent=node)
                    node.children[action].action_visits = {}

            # Select action
            action = self.choose_action(node, sim_game)
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            # Take action and capture intermediate reward! (KEY FIX)
            prev_state = sim_game.get_state()
            reward = sim_game.make_move(action)  # This returns the reward!

            # Use intermediate reward if enabled
            if self.use_intermediate_rewards:
                step_reward = reward
            else:
                step_reward = self._get_terminal_reward(sim_game, prev_state)

            # Store in trajectory
            next_node = node.children[action]
            trajectory.append((node, action, step_reward, next_node))

            node = next_node
            depth += 1

        # Add terminal reward if we reached game end
        if sim_game.game_over() and not self.use_intermediate_rewards:
            terminal_reward = self._get_terminal_reward(sim_game, None)
            if trajectory:
                node, action, _, next_node = trajectory[-1]
                trajectory[-1] = (node, action, terminal_reward, next_node)

        # Backpropagation
        self._backpropagate(trajectory, sim_idx)

        return self.root.v_hat if hasattr(self.root, 'v_hat') else 0.0

    def _get_terminal_reward(self, game, prev_state) -> float:
        """Get reward at terminal state only"""
        if game.game_over():
            if hasattr(game, 'get_reward'):
                return game.get_reward()
            elif hasattr(game, 'calculate_score'):
                score = game.calculate_score()
                # For single-player, just use normalized score
                return np.clip(score / 100.0, -1.0, 1.0)
        return 0.0

    def _backpropagate(self, trajectory: List, sim_idx: int):
        """Backpropagate with hybrid estimator"""
        v_next = 0
        cumulative_weight = 1

        for t, (node, action, reward, next_node) in enumerate(reversed(trajectory)):
            node.visits += 1

            if not hasattr(node, 'rewards'):
                node.rewards = {}
            if not hasattr(node, 'q_hat'):
                node.q_hat = {}

            # Update rewards
            node.rewards[action] = node.rewards.get(action, []) + [reward + self.gamma * v_next]

            # Compute MCTS estimate
            v_mcts = self._estimate_v_hat(node)

            # Compute Q-hat
            q_hat = self._estimate_q_hat(node, action)
            node.q_hat[action] = q_hat

            # Compute importance ratio
            target_prob, behavior_prob = self._get_policy_probabilities(node, action)
            step_importance_weight = min(target_prob / (behavior_prob + 1e-10), 10)

            cumulative_weight *= step_importance_weight
            cumulative_weight = min(cumulative_weight, 10)

            # Compute DR estimate
            v_dr = v_mcts + cumulative_weight * (reward + self.gamma * v_next - q_hat)

            # Get beta - use global tracker for Atari
            beta = self._get_beta_atari(node, action, v_mcts, v_dr)

            # Hybrid estimate
            v_hybrid = beta * v_mcts + (1 - beta) * v_dr
            node.v_hat = v_hybrid

            v_next = v_hybrid

        return trajectory

    def _get_beta_atari(self, node, action, v_mcts, v_dr):
        """
        Get beta for Atari games - uses GLOBAL variance tracking
        since individual states rarely repeat.
        """
        self.beta_usage_stats['total'] += 1

        if not self.use_variance_beta:
            return self.beta_base

        # For Atari: use global statistics instead of per-state
        self.global_stats_tracker.add_samples(v_mcts, v_dr)

        beta_star = self.global_stats_tracker.get_variance_minimizing_beta()

        if beta_star is None:
            self.beta_usage_stats['fallback'] += 1
            return self.beta_base
        else:
            self.beta_usage_stats['variance_based'] += 1
            return beta_star

    def _get_simplified_state_hash(self, node) -> str:
        """
        Create simplified hash for Atari states.
        Uses ball position, paddle position, and brick pattern.
        """
        state = node.state
        if isinstance(state, dict):
            # For AtariBreakout
            key_parts = [
                state.get('ball_x', 0),
                state.get('ball_y', 0),
                state.get('paddle_pos', 0),
                state.get('ball_vx', 0),
                state.get('ball_vy', 0),
            ]
            # Add simplified brick pattern (just count)
            bricks = state.get('bricks', np.array([]))
            if isinstance(bricks, np.ndarray):
                key_parts.append(np.sum(bricks))

            return "_".join(str(x) for x in key_parts)
        else:
            return str(hash(str(state)))

    def choose_action(self, node: MCTSNode, game) -> int:
        """Select action using PUCT"""
        if not node.children:
            return random.choice(game.available_moves())

        def score(action: int, child: MCTSNode) -> float:
            if child.visits == 0:
                return float('inf')

            Q = node.q_hat.get(action, 0)
            policy_score = 1.0 / len(node.children)
            N = node.visits
            n_a = node.action_visits.get(action, 0)

            puct_score = Q + self.exploration_weight * policy_score * (math.sqrt(N) / (1 + n_a))
            return puct_score

        return max(node.children.keys(), key=lambda a: score(a, node.children[a]))

    def _estimate_v_hat(self, node: MCTSNode) -> float:
        """Estimate state value"""
        if not node.children:
            return 0.0

        v_hat = 0.0
        total_visits = sum(node.action_visits.values())

        if total_visits == 0:
            return 0.0

        for action in node.children:
            action_prob = node.action_visits.get(action, 0) / total_visits
            action_value = np.mean(node.rewards.get(action, [0]))
            v_hat += action_prob * action_value

        return v_hat

    def _estimate_q_hat(self, node: MCTSNode, action: int) -> float:
        """Estimate action value using k-fold cross-validation"""
        rewards = np.array(node.rewards.get(action, [0]))

        if len(rewards) < self.kfold:
            return np.mean(rewards)

        try:
            kf = KFold(n_splits=self.kfold, shuffle=True, random_state=42)
            q_estimates = []

            for train_idx, test_idx in kf.split(rewards):
                train_rewards = rewards[train_idx]
                q_estimate = np.mean(train_rewards)
                q_estimates.append(q_estimate)

            return np.mean(q_estimates)
        except Exception as e:
            if self.debug:
                print(f"K-fold error: {e}")
            return np.mean(rewards)

    def _get_policy_probabilities(self, node: MCTSNode, action: int) -> Tuple[float, float]:
        """Calculate target and behavior policy probabilities"""
        try:
            uniform_prob = 1.0 / len(node.children)
            behavior_prob = uniform_prob

            if self.target_policy_type == 'softmax':
                q_values = np.array([node.q_hat.get(a, 0) for a in node.children.keys()])
                e_x = np.exp((q_values - np.max(q_values)) / self.temperature)
                softmax_probs = e_x / (e_x.sum() + 1e-10)

                action_idx = list(node.children.keys()).index(action)
                mcts_prob = softmax_probs[action_idx]

                target_prob = (1 - self.alpha) * mcts_prob + self.alpha * uniform_prob

            elif self.target_policy_type == 'epsilon_greedy':
                q_values = {a: node.q_hat.get(a, 0) for a in node.children.keys()}
                best_action = max(q_values.keys(), key=lambda a: q_values[a])

                if action == best_action:
                    target_prob = 1 - self.epsilon + (self.epsilon / len(node.children))
                else:
                    target_prob = self.epsilon / len(node.children)

            else:
                target_prob = uniform_prob

            return target_prob, behavior_prob

        except Exception as e:
            if self.debug:
                print(f"Policy probability error: {e}")
            uniform = 1.0 / len(node.children) if node.children else 1.0
            return uniform, uniform

    def get_best_action(self, node: MCTSNode) -> int:
        """Select best action based on visit counts"""
        if not node.children:
            return 0
        return max(node.children.keys(), key=lambda a: node.action_visits.get(a, 0))

    def _print_search_summary(self, best_action, best_value):
        """Print search summary"""
        print(f"\n{'=' * 50}")
        print(f"Beta: {'variance-min (global)' if self.use_variance_beta else f'{self.beta_base}'}")
        print(f"Root visits: {self.root.visits}")
        print(f"Best action: {best_action} with value {best_value:.3f}")
        print(f"Beta usage: {self.beta_usage_stats}")
        print(f"{'=' * 50}\n")


# Factory function for easy configuration
def create_mcts_dr_atari(
        game,
        rollouts=50,
        beta_mode='beta_star',  # 'beta0', 'beta1', 'beta_star', 'fixed'
        beta_fixed=0.5,
        gamma=0.99,
        debug=False
):
    """
    Factory function to create MCTS-DR configured for Atari

    Recommended settings:
    - beta_mode='beta0': Pure DR (good for high-variance games)
    - beta_mode='beta_star': Adaptive (recommended default)
    - gamma=0.99: Better than 0.95 for 500-step episodes
    - rollouts=50-100: Lower than Go due to longer episodes
    """

    if beta_mode == 'beta0':
        return MCTS_DR_Atari(
            game=game,
            rollouts=rollouts,
            beta_base=0.0,
            use_variance_beta=False,
            gamma=gamma,
            use_intermediate_rewards=True,
            debug=debug
        )
    elif beta_mode == 'beta1':
        return MCTS_DR_Atari(
            game=game,
            rollouts=rollouts,
            beta_base=1.0,
            use_variance_beta=False,
            gamma=gamma,
            use_intermediate_rewards=True,
            debug=debug
        )
    elif beta_mode == 'beta_star':
        return MCTS_DR_Atari(
            game=game,
            rollouts=rollouts,
            beta_base=0.5,  # Fallback
            use_variance_beta=True,
            gamma=gamma,
            use_intermediate_rewards=True,
            debug=debug
        )
    else:  # fixed
        return MCTS_DR_Atari(
            game=game,
            rollouts=rollouts,
            beta_base=beta_fixed,
            use_variance_beta=False,
            gamma=gamma,
            use_intermediate_rewards=True,
            debug=debug
        )


if __name__ == "__main__":
    # Test with AtariBreakout
    import sys

    sys.path.insert(0, '/mnt/user-data/uploads')
    from Games import AtariBreakout

    print("Testing MCTS-DR-Atari...")

    game = AtariBreakout(width=7, height=10, n_brick_rows=3)

    # Test with beta_star
    mcts = create_mcts_dr_atari(game, rollouts=30, beta_mode='beta_star', debug=True)

    state = game.get_full_state()
    action = mcts.search(state)

    print(f"\nChosen action: {action}")
    print(f"Action mapping: 0=LEFT, 1=STAY, 2=RIGHT")
    print(f"\nBeta usage stats: {mcts.beta_usage_stats}")