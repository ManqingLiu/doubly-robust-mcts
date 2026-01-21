# ments_bts_dents.py
"""
Implementation of MENTS, BTS, and DENTS algorithms compatible with DR-MCTS framework
Based on "Monte Carlo Tree Search with Boltzmann Exploration" paper
"""

import numpy as np
import random
from collections import defaultdict
import math
from abc import ABC, abstractmethod


class BoltzmannMCTS(ABC):
    """Base class for Boltzmann-based MCTS algorithms"""

    def __init__(self, game, rollouts, c=1.414, alpha=1.0, epsilon=1.0):
        self.game = game
        self.rollouts = rollouts
        self.c = c  # PUCT exploration constant
        self.alpha = alpha  # Temperature parameter
        self.epsilon = epsilon  # Exploration parameter

        # Tree statistics
        self.N = defaultdict(int)  # Visit counts
        self.Q = defaultdict(float)  # Q-values
        self.V = defaultdict(float)  # V-values
        self.children = defaultdict(set)  # Children of each node

    # Update the search and simulate methods in the BoltzmannMCTS base class

    def search(self, state):
        """Run MCTS search from given state - OPTIMIZED"""
        root = self.game.get_state_hash(state)

        # Clear caches periodically
        if hasattr(self.game, 'clear_caches'):
            self.game.clear_caches()

        for rollout_num in range(self.rollouts):
            path = []

            # Efficient state copying for dict states
            if isinstance(state, dict):
                # Only copy the essential parts
                current_state = {
                    'board': state['board'].copy() if isinstance(state['board'], np.ndarray) else state['board'].copy(),
                    'current_player': state['current_player'],
                    'passes': state['passes'],
                    'captured_stones': state.get('captured_stones', {}).copy(),
                    'previous_board_hash': state.get('previous_board_hash'),
                    'move_count': state.get('move_count', 0)
                }
            else:
                current_state = state.copy() if hasattr(state, 'copy') else state

            current_node = root

            # Selection phase
            while current_node in self.children and len(self.children[current_node]) > 0:
                action = self.select_action(current_node, current_state)
                path.append((current_node, action))

                current_state = self.game.get_next_state(current_state, action)
                current_node = self.game.get_state_hash(current_state)

            # Expansion phase
            if not self.game.is_terminal(current_state):
                self.expand(current_node, current_state)

            # Simulation phase
            value = self.simulate(current_state)

            # Backpropagation phase
            self.backpropagate(path, value, current_state)

        # Return best action from root
        return self.get_best_action(root, state)

    def simulate(self, state):
        """Run simulation from state - OPTIMIZED with early termination"""
        # Efficient state copying
        if isinstance(state, dict):
            current_state = {
                'board': state['board'].copy() if isinstance(state['board'], np.ndarray) else state['board'].copy(),
                'current_player': state['current_player'],
                'passes': state['passes'],
                'captured_stones': state.get('captured_stones', {}).copy(),
                'previous_board_hash': state.get('previous_board_hash'),
                'move_count': state.get('move_count', 0)
            }
        else:
            current_state = state.copy() if hasattr(state, 'copy') else state

        # Limit simulation depth to prevent excessive computation
        MAX_SIMULATION_DEPTH = 50
        depth = 0

        while not self.game.is_terminal(current_state) and depth < MAX_SIMULATION_DEPTH:
            valid_actions = self.game.get_valid_actions(current_state)

            # Early termination if only pass moves available
            if len(valid_actions) == 1 and valid_actions[0] == self.game.game.board_size * self.game.game.board_size:
                current_state = self.game.get_next_state(current_state, valid_actions[0])
                break

            action = random.choice(valid_actions)
            current_state = self.game.get_next_state(current_state, action)
            depth += 1

        return self.game.get_reward(current_state)

    def select_action(self, node, state):
        """Select action using Boltzmann search policy"""
        valid_actions = self.game.get_valid_actions(state)

        # Compute lambda_s for exploration
        lambda_s = min(1.0, self.epsilon / math.log(math.e + self.N[node]))

        # Get Boltzmann policy probabilities
        probs = self.get_boltzmann_policy(node, valid_actions)

        # Mix with uniform exploration
        mixed_probs = [(1 - lambda_s) * p + lambda_s / len(valid_actions) for p in probs]

        # Sample action
        return np.random.choice(valid_actions, p=mixed_probs)

    @abstractmethod
    def get_boltzmann_policy(self, node, actions):
        """Get Boltzmann policy probabilities - to be implemented by subclasses"""
        pass

    def expand(self, node, state):
        """Expand node by adding all valid actions"""
        valid_actions = self.game.get_valid_actions(state)
        self.children[node] = set(valid_actions)

        # Initialize Q-values for new actions
        for action in valid_actions:
            child_state = self.game.get_next_state(state, action)
            child_node = self.game.get_state_hash(child_state)
            if (node, action) not in self.Q:
                self.Q[(node, action)] = 0.0

    @abstractmethod
    def backpropagate(self, path, value, terminal_state):
        """Backpropagate value through path - to be implemented by subclasses"""
        pass

    def get_best_action(self, node, state):
        """Get best action from node for final decision"""
        valid_actions = self.game.get_valid_actions(state)

        # Use Q-values for recommendation
        best_action = None
        best_q = float('-inf')

        for action in valid_actions:
            if (node, action) in self.Q:
                q = self.Q[(node, action)]
                if q > best_q:
                    best_q = q
                    best_action = action

        return best_action if best_action is not None else random.choice(valid_actions)


class MENTS(BoltzmannMCTS):
    """Maximum ENtropy Tree Search implementation"""

    def __init__(self, game, rollouts, c=1.414, alpha=1.0, epsilon=1.0):
        super().__init__(game, rollouts, c, alpha, epsilon)
        self.Q_soft = defaultdict(float)  # Soft Q-values
        self.V_soft = defaultdict(float)  # Soft V-values

    def get_boltzmann_policy(self, node, actions):
        """Get MENTS Boltzmann policy using soft values"""
        if node not in self.V_soft:
            return [1.0 / len(actions)] * len(actions)

        # Compute policy using soft values
        logits = []
        for action in actions:
            q_soft = self.Q_soft.get((node, action), 0.0)
            v_soft = self.V_soft[node]
            logits.append((q_soft - v_soft) / self.alpha)

        # Convert to probabilities using softmax
        max_logit = max(logits)
        exp_logits = [math.exp(l - max_logit) for l in logits]
        sum_exp = sum(exp_logits)

        return [e / sum_exp for e in exp_logits]

    def backpropagate(self, path, value, terminal_state):
        """MENTS backpropagation with soft value updates"""
        # Update visit counts and values backwards through path
        for i in range(len(path) - 1, -1, -1):
            node, action = path[i]

            # Update visit counts
            self.N[node] += 1
            self.N[(node, action)] += 1

            # Get next state value
            if i < len(path) - 1:
                next_node = path[i + 1][0]
                next_v_soft = self.V_soft.get(next_node, 0.0)
            else:
                # Terminal or leaf node
                next_v_soft = value

            # Update soft Q-value with dynamic programming backup
            if self.N[(node, action)] == 1:
                self.Q_soft[(node, action)] = self.game.get_immediate_reward(node, action) + next_v_soft
            else:
                # Weighted average update
                old_q = self.Q_soft[(node, action)]
                immediate_reward = self.game.get_immediate_reward(node, action)
                self.Q_soft[(node, action)] = immediate_reward + next_v_soft

            # Update soft V-value using softmax
            if node in self.children:
                # Compute softmax over Q-values
                q_values = []
                for a in self.children[node]:
                    q_values.append(self.Q_soft.get((node, a), 0.0))

                if q_values:
                    max_q = max(q_values)
                    exp_values = [math.exp((q - max_q) / self.alpha) for q in q_values]
                    self.V_soft[node] = max_q + self.alpha * math.log(sum(exp_values))

            # Also update standard Q-values for recommendation
            self.Q[(node, action)] = self.Q_soft[(node, action)]

            # Update value for next iteration
            value = self.V_soft.get(node, value)


class BTS(BoltzmannMCTS):
    """Boltzmann Tree Search implementation"""

    def get_boltzmann_policy(self, node, actions):
        """Get BTS Boltzmann policy using standard Q-values"""
        # Compute policy using standard Q-values
        q_values = []
        for action in actions:
            q = self.Q.get((node, action), 0.0)
            q_values.append(q)

        # Convert to probabilities using softmax
        max_q = max(q_values) if q_values else 0.0
        exp_values = [math.exp((q - max_q) / self.alpha) for q in q_values]
        sum_exp = sum(exp_values)

        return [e / sum_exp for e in exp_values]

    def backpropagate(self, path, value, terminal_state):
        """BTS backpropagation with Bellman updates"""
        # Update visit counts and values backwards through path
        for i in range(len(path) - 1, -1, -1):
            node, action = path[i]

            # Update visit counts
            self.N[node] += 1
            self.N[(node, action)] += 1

            # Get next state value
            if i < len(path) - 1:
                next_node = path[i + 1][0]
                next_v = self.V.get(next_node, 0.0)
            else:
                # Terminal or leaf node
                next_v = value

            # Update Q-value with dynamic programming backup
            immediate_reward = self.game.get_immediate_reward(node, action)
            self.Q[(node, action)] = immediate_reward + next_v

            # Update V-value using max operation (Bellman backup)
            if node in self.children:
                max_q = float('-inf')
                for a in self.children[node]:
                    q = self.Q.get((node, a), 0.0)
                    max_q = max(max_q, q)
                self.V[node] = max_q

            # Update value for next iteration
            value = self.V.get(node, value)


class DENTS(BoltzmannMCTS):
    """Decaying ENtropy Tree Search implementation"""

    def __init__(self, game, rollouts, c=1.414, alpha=1.0, epsilon=1.0, beta_init=1.0):
        super().__init__(game, rollouts, c, alpha, epsilon)
        self.beta_init = beta_init  # Initial entropy weight
        self.H_V = defaultdict(float)  # Entropy values for V
        self.H_Q = defaultdict(float)  # Entropy values for Q

    def beta(self, visits):
        """Decay function for entropy weight"""
        return self.beta_init / math.log(math.e + visits)

    def get_boltzmann_policy(self, node, actions):
        """Get DENTS Boltzmann policy using Q-values + entropy"""
        # Get current beta value
        current_beta = self.beta(self.N[node])

        # Compute policy using Q-values + entropy
        values = []
        for action in actions:
            q = self.Q.get((node, action), 0.0)
            h_q = self.H_Q.get((node, action), 0.0)
            values.append(q + current_beta * h_q)

        # Convert to probabilities using softmax
        max_val = max(values) if values else 0.0
        exp_values = [math.exp((v - max_val) / self.alpha) for v in values]
        sum_exp = sum(exp_values)

        probs = [e / sum_exp for e in exp_values]
        return probs

    def compute_entropy(self, probs):
        """Compute Shannon entropy of probability distribution"""
        entropy = 0.0
        for p in probs:
            if p > 0:
                entropy -= p * math.log(p)
        return entropy

    def backpropagate(self, path, value, terminal_state):
        """DENTS backpropagation with Bellman updates and entropy tracking"""
        # Update visit counts and values backwards through path
        for i in range(len(path) - 1, -1, -1):
            node, action = path[i]

            # Update visit counts
            self.N[node] += 1
            self.N[(node, action)] += 1

            # Get next state values
            if i < len(path) - 1:
                next_node = path[i + 1][0]
                next_v = self.V.get(next_node, 0.0)
                next_h_v = self.H_V.get(next_node, 0.0)
            else:
                # Terminal or leaf node
                next_v = value
                next_h_v = 0.0

            # Update Q-value with Bellman backup
            immediate_reward = self.game.get_immediate_reward(node, action)
            self.Q[(node, action)] = immediate_reward + next_v

            # Update entropy Q-value
            self.H_Q[(node, action)] = next_h_v

            # Update V-value using max operation
            if node in self.children:
                max_q = float('-inf')
                for a in self.children[node]:
                    q = self.Q.get((node, a), 0.0)
                    max_q = max(max_q, q)
                self.V[node] = max_q

                # Update entropy V-value
                valid_actions = list(self.children[node])
                probs = self.get_boltzmann_policy(node, valid_actions)
                policy_entropy = self.compute_entropy(probs)

                # Expected entropy
                expected_entropy = 0.0
                for j, a in enumerate(valid_actions):
                    expected_entropy += probs[j] * self.H_Q.get((node, a), 0.0)

                self.H_V[node] = policy_entropy + expected_entropy

            # Update value for next iteration
            value = self.V.get(node, value)