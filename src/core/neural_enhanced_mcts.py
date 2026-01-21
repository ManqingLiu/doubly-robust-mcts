#!/usr/bin/env python3
"""
Neural Network Enhanced MCTS Algorithms
Addresses ICLR reviewer concerns by adding learning components

Includes:
1. DR-MCTS-NN: DR-MCTS enhanced with learned value functions
2. AlphaZero-MCTS: Pure neural network based MCTS (no rollouts)
3. Hybrid approaches that combine DR estimation with neural networks
"""

import math
import random
import numpy as np
from collections import defaultdict, deque
import torch

from src.core.neural_value_net import NeuralValueEstimator, AlphaZeroValueNet


class MCTSNode:
    """Enhanced node with neural network value estimates"""

    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visits = 0
        self.value = 0
        self.q_hat = {}  # DR action-value estimates
        self.v_hat = 0  # DR state-value estimate
        self.nn_value = None  # Neural network value estimate
        self.total_return = 0
        self.action_visits = {}
        self.rewards = {}


class DR_MCTS_Neural:
    """
    Doubly Robust MCTS with Neural Network Value Function
    Combines DR estimation with learned value functions
    """

    def __init__(self,
                 game=None,
                 rollouts=100,
                 beta_base=0.5,
                 use_variance_beta=True,
                 gamma=0.95,
                 exploration_weight=1.4,
                 # Neural network parameters
                 use_nn=True,
                 nn_weight=0.3,  # Weight for combining NN predictions with rollouts
                 board_size=5,
                 hidden_size=128,
                 learning_rate=0.001,
                 update_frequency=10,
                 device='cpu',
                 track_variance=False,
                 debug=False):

        self.game = game
        self.rollouts = rollouts
        self.beta_base = beta_base
        self.use_variance_beta = use_variance_beta
        self.gamma = gamma
        self.exploration_weight = exploration_weight
        self.debug = debug
        self.track_variance = track_variance

        # Neural network components
        self.use_nn = use_nn
        self.nn_weight = nn_weight

        if self.use_nn:
            self.value_estimator = NeuralValueEstimator(
                board_size=board_size,
                hidden_size=hidden_size,
                learning_rate=learning_rate,
                update_frequency=update_frequency,
                device=device
            )
        else:
            self.value_estimator = None

        # Online statistics for variance-minimizing beta
        self.stats_trackers = {}  # Dict[state_action_key, OnlineStatsTracker]

        # Variance tracking
        if track_variance:
            self.variance_tracker = SimpleVarianceTracker()
        else:
            self.variance_tracker = None

        # Performance metrics
        self.nn_predictions = []
        self.rollout_values = []
        self.combined_values = []

    def search(self, state):
        """Main search interface"""
        if self.game is None:
            raise ValueError("Game instance not provided")

        temp_game = self.game.clone()
        temp_game.set_state(state)
        best_action, best_value = self.mcts_search(temp_game, self.rollouts)

        # Perform neural network training if enabled
        if self.use_nn and self.value_estimator.should_update():
            loss = self.value_estimator.train_step()
            if self.debug and loss is not None:
                print(f"NN training loss: {loss:.4f}")

        return best_action

    def mcts_search(self, game, num_simulations):
        """Enhanced MCTS search with neural network integration"""
        # Get initial state in proper format
        initial_state = game.get_full_state() if hasattr(game, 'get_full_state') else game.get_state()
        self.root = MCTSNode(initial_state)
        self.root.visits = 1

        # Get initial NN value estimate if available
        if self.use_nn:
            self.root.nn_value = self.value_estimator.predict_value(initial_state)

        # Run simulations
        for sim_idx in range(num_simulations):
            self._run_single_simulation(game, sim_idx)

        # Find best action
        best_action = self.get_best_action(self.root)

        # Calculate final value
        best_value = 0.0
        if best_action in self.root.children:
            best_child = self.root.children[best_action]

            # Combine MCTS, DR, and NN estimates
            mcts_value = best_child.value / max(best_child.visits, 1)
            dr_value = self.root.q_hat.get(best_action, mcts_value)

            if self.use_nn and best_child.nn_value is not None:
                # Weighted combination of estimates
                best_value = (1 - self.nn_weight) * dr_value + self.nn_weight * best_child.nn_value
            else:
                best_value = dr_value

        return best_action, best_value

    def _run_single_simulation(self, game, sim_idx):
        """Run simulation with neural network value estimates"""
        sim_game = game.clone()
        node = self.root

        trajectory = []
        depth = 0
        max_depth = 100

        # Selection & Expansion phase
        while not sim_game.game_over() and depth < max_depth:
            # Expand if needed
            if not node.children:
                for action in sim_game.available_moves():
                    # Create child state by simulating the action
                    temp_game = sim_game.clone()
                    temp_game.make_move(action)
                    child_state = temp_game.get_full_state() if hasattr(temp_game,
                                                                        'get_full_state') else temp_game.get_state()

                    node.children[action] = MCTSNode(child_state, parent=node)

                    # Get NN value estimate for new node
                    if self.use_nn:
                        node.children[action].nn_value = self.value_estimator.predict_value(child_state)

            # Select action
            action = self.choose_action(node, sim_game)
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            # Take action
            sim_game.make_move(action)
            reward = self._get_immediate_reward(sim_game)

            next_node = node.children[action]
            trajectory.append((node, action, reward, next_node))

            node = next_node
            depth += 1

        # Get terminal/leaf value
        if sim_game.game_over():
            # Terminal value from game
            leaf_value = self._get_terminal_value(sim_game)
        else:
            # Use neural network for leaf evaluation if available
            if self.use_nn:
                current_state = sim_game.get_full_state() if hasattr(sim_game,
                                                                     'get_full_state') else sim_game.get_state()
                nn_value = self.value_estimator.predict_value(current_state)
                rollout_value = self._simulate_rollout(sim_game)
                # Combine NN and rollout estimates
                leaf_value = (1 - self.nn_weight) * rollout_value + self.nn_weight * nn_value

                # Store for analysis
                self.nn_predictions.append(nn_value)
                self.rollout_values.append(rollout_value)
                self.combined_values.append(leaf_value)
            else:
                # Pure rollout
                leaf_value = self._simulate_rollout(sim_game)

        # Backpropagate with DR updates
        self._backpropagate_dr(trajectory, leaf_value)

        # Add experience to neural network buffer
        if self.use_nn:
            for node_t, action, reward, next_node in trajectory:
                self.value_estimator.add_experience(node_t.state, leaf_value)

    def _backpropagate_dr(self, trajectory, leaf_value):
        """Doubly robust backpropagation with neural network integration"""
        cumulative_return = leaf_value
        cumulative_importance_ratio = 1.0

        for node, action, reward, next_node in reversed(trajectory):
            node.visits += 1

            # Update cumulative return
            cumulative_return = reward + self.gamma * cumulative_return

            # MCTS update
            node.value += cumulative_return

            # Q-value update for DR
            if action not in node.q_hat:
                node.q_hat[action] = 0

            # Monte Carlo update
            mc_estimate = cumulative_return

            # Importance sampling
            target_prob = self._get_target_probability(node, action)
            behavior_prob = 1.0 / len(node.children) if node.children else 1.0
            importance_ratio = min(target_prob / max(behavior_prob, 1e-10), 10)
            cumulative_importance_ratio *= importance_ratio

            # DR estimate combining MC and IS
            dr_estimate = cumulative_importance_ratio * cumulative_return

            # Include neural network value if available
            if self.use_nn and next_node.nn_value is not None:
                # Three-way combination: MC, IS, and NN
                combined_estimate = (
                        0.4 * mc_estimate +
                        0.3 * dr_estimate +
                        0.3 * next_node.nn_value
                )
                node.q_hat[action] = combined_estimate
            else:
                # Standard DR combination
                beta = self._get_adaptive_beta(node, action)
                node.q_hat[action] = beta * mc_estimate + (1 - beta) * dr_estimate

            # Track variance if enabled
            if self.track_variance and self.variance_tracker:
                self._track_variance_estimates(node, action, mc_estimate, dr_estimate)

    def choose_action(self, node, game):
        """Action selection with neural network value guidance"""
        if not node.children:
            return random.choice(game.available_moves())

        def score(action, child):
            if child.visits == 0:
                # Use NN estimate for unvisited nodes if available
                if self.use_nn and child.nn_value is not None:
                    return child.nn_value + 10.0  # High exploration bonus
                return float('inf')

            # Combine Q-value estimates
            q_value = node.q_hat.get(action, 0)

            # Add NN value as prior if available
            if self.use_nn and child.nn_value is not None:
                q_value = 0.7 * q_value + 0.3 * child.nn_value

            # PUCT formula
            exploration_term = self.exploration_weight * math.sqrt(
                math.log(node.visits) / child.visits
            )

            return q_value + exploration_term

        return max(node.children.keys(),
                   key=lambda a: score(a, node.children[a]))

    def get_best_action(self, node):
        """Select best action based on combined estimates"""
        if not node.children:
            return None

        # Use visit count for final selection (most robust)
        return max(node.children.keys(),
                   key=lambda a: node.action_visits.get(a, 0))

    def _get_adaptive_beta(self, node, action):
        """Get adaptive beta for DR combination"""
        if self.use_variance_beta:
            # Use variance-minimizing beta if we have enough samples
            state_key = (id(node.state), action)
            if state_key in self.stats_trackers:
                tracker = self.stats_trackers[state_key]
                variance_beta = tracker.get_variance_minimizing_beta()
                if variance_beta is not None:
                    return variance_beta

        # Fallback to exponentially decaying beta
        visits = node.action_visits.get(action, 0)
        return self.beta_base * math.exp(-0.01 * visits)

    def _get_terminal_value(self, game):
        """Get value for terminal state"""
        # This should be implemented based on game
        if hasattr(game, 'get_score'):
            score = game.get_score()
            return 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
        return 0.0

    def _simulate_rollout(self, game):
        """Standard MCTS rollout"""
        sim_game = game.clone()
        depth = 0
        max_depth = 50

        while not sim_game.game_over() and depth < max_depth:
            actions = sim_game.available_moves()
            if not actions:
                break
            action = random.choice(actions)
            sim_game.make_move(action)
            depth += 1

        return self._get_terminal_value(sim_game)

    def _get_immediate_reward(self, game):
        """Get immediate reward (usually 0 for Go)"""
        return 0.0

    def _get_target_probability(self, node, action):
        """Calculate target policy probability"""
        if not node.q_hat:
            return 1.0 / len(node.children) if node.children else 1.0

        # Softmax over Q-values
        q_values = [node.q_hat.get(a, 0) for a in node.children.keys()]
        max_q = max(q_values) if q_values else 0
        exp_values = [math.exp((q - max_q) / max(self.exploration_weight, 0.1))
                      for q in q_values]
        sum_exp = sum(exp_values)

        action_idx = list(node.children.keys()).index(action)
        return exp_values[action_idx] / sum_exp if sum_exp > 0 else 1.0 / len(node.children)

    def _track_variance_estimates(self, node, action, mc_est, dr_est):
        """Track variance for analysis"""
        state_key = (id(node.state), action)

        if state_key not in self.stats_trackers:
            self.stats_trackers[state_key] = OnlineStatsTracker()

        self.stats_trackers[state_key].add_samples(mc_est, dr_est)


class AlphaZero_MCTS:
    """
    AlphaZero-style MCTS that uses only neural networks (no rollouts)
    This addresses reviewer's concern about missing critical baseline
    """

    def __init__(self,
                 game=None,
                 rollouts=100,  # Number of MCTS iterations (not rollouts)
                 exploration_weight=1.4,
                 board_size=5,
                 hidden_size=256,
                 num_res_blocks=2,
                 device='cpu',
                 debug=False):

        self.game = game
        self.rollouts = rollouts  # Really "iterations" since no rollouts
        self.exploration_weight = exploration_weight
        self.debug = debug

        # Neural network value function
        self.value_net = AlphaZeroValueNet(
            board_size=board_size,
            hidden_size=hidden_size,
            num_res_blocks=num_res_blocks,
            device=device
        )

        self.root = None

    def search(self, state):
        """AlphaZero-style MCTS search using only neural network evaluation"""
        if self.game is None:
            raise ValueError("Game instance not provided")

        temp_game = self.game.clone()

        # Ensure state is in the correct format
        if not isinstance(state, dict):
            # If state is not a dict, get it from the game
            temp_game.set_state(state)
            state = temp_game.get_full_state() if hasattr(temp_game, 'get_full_state') else temp_game.get_state()
        else:
            temp_game.set_state(state)

        # Initialize root
        self.root = MCTSNode(state)  # Use the dict state
        self.root.visits = 1
        self.root.nn_value = self.value_net.evaluate(state)  # Now this should work

        # Run MCTS iterations (no rollouts, just NN evaluations)
        for _ in range(self.rollouts):
            self._run_single_iteration(temp_game)

        # Return best action based on visit counts
        return self.get_best_action(self.root)

    def _run_single_iteration(self, game):
        """Single MCTS iteration with neural network evaluation"""
        sim_game = game.clone()
        node = self.root
        trajectory = []

        # Selection phase - traverse tree
        while node.children and not sim_game.game_over():
            action = self.select_action_puct(node)
            trajectory.append((node, action))

            sim_game.make_move(action)
            node = node.children[action]

        # Expansion phase
        if not sim_game.game_over() and not node.children:
            # Expand node
            for action in sim_game.available_moves():
                child_game = sim_game.clone()
                child_game.make_move(action)
                child_state = child_game.get_full_state() if hasattr(child_game,
                                                                     'get_full_state') else child_game.get_state()

                child = MCTSNode(child_state, parent=node)
                # Evaluate with neural network instead of rollout
                child.nn_value = self.value_net.evaluate(child_state)
                node.children[action] = child

        # Evaluation phase
        if sim_game.game_over():
            # Terminal node - get true value
            if hasattr(sim_game, 'get_score'):
                score = sim_game.get_score()
                value = 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
            else:
                value = 0.0
        else:
            # Use neural network evaluation (no rollout!)
            current_state = sim_game.get_full_state() if hasattr(sim_game, 'get_full_state') else sim_game.get_state()
            value = self.value_net.evaluate(current_state)

        # Backpropagation phase
        self.backpropagate(trajectory, value, node)

        # Add to training buffer
        for node_t, _ in trajectory:
            self.value_net.training_buffer.append((node_t.state, value))

    def select_action_puct(self, node):
        """Select action using PUCT formula with NN prior"""

        def puct_score(action, child):
            if not hasattr(node, 'action_visits'):
                node.action_visits = {}

            n_visits = node.action_visits.get(action, 0)

            if n_visits == 0:
                # Use NN value as prior for unvisited nodes
                q_value = child.nn_value if child.nn_value is not None else 0
            else:
                q_value = child.value / n_visits

            # PUCT formula
            exploration = self.exploration_weight * math.sqrt(node.visits) / (1 + n_visits)

            return q_value + exploration

        return max(node.children.keys(),
                   key=lambda a: puct_score(a, node.children[a]))

    def backpropagate(self, trajectory, value, leaf_node):
        """Backpropagate value through trajectory"""
        # Update leaf node
        leaf_node.visits += 1
        leaf_node.value += value

        # Update trajectory nodes
        for node, action in reversed(trajectory):
            node.visits += 1

            if not hasattr(node, 'action_visits'):
                node.action_visits = {}
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            if action in node.children:
                node.children[action].value += value
                node.children[action].visits += 1

    def get_best_action(self, node):
        """Get best action based on visit counts"""
        if not hasattr(node, 'action_visits'):
            return random.choice(list(node.children.keys())) if node.children else None

        return max(node.action_visits.keys(),
                   key=lambda a: node.action_visits[a])

    def train_value_network(self, epochs=5, batch_size=32):
        """Train the value network on accumulated experience"""
        loss = self.value_net.train_on_buffer(epochs, batch_size)
        if self.debug and loss is not None:
            print(f"AlphaZero training loss: {loss:.4f}")
        return loss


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
        """Compute optimal beta from variance decomposition"""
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


class SimpleVarianceTracker:
    """Simple variance tracker for comparing beta strategies"""

    def __init__(self):
        self.values_by_rollout = {
            'beta_0': [],  # Pure DR
            'beta_1': [],  # Pure MCTS
            'beta_star': []  # Variance-minimizing hybrid
        }

    def record_value(self, beta_type: str, value: float):
        """Record a value estimate for a specific beta strategy"""
        if beta_type in self.values_by_rollout:
            self.values_by_rollout[beta_type].append(value)

    def get_variance_statistics(self):
        """Compute variance statistics for each beta strategy"""
        stats = {}
        for beta_type, values in self.values_by_rollout.items():
            if len(values) > 1:
                stats[beta_type] = {
                    'mean': np.mean(values),
                    'variance': np.var(values),
                    'std': np.std(values),
                    'n_samples': len(values)
                }
            else:
                stats[beta_type] = {
                    'mean': values[0] if values else 0,
                    'variance': 0,
                    'std': 0,
                    'n_samples': len(values)
                }
        return stats