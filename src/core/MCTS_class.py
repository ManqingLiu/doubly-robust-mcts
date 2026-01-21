# !/usr/bin/env python3
"""
Simplified MCTS_DR with straightforward variance comparison.
Tracks variance for three beta strategies: β=0 (DR), β=1 (MCTS), β* (hybrid)
"""

import math
import random
from typing import List, Tuple, Dict, Optional
import numpy as np
from sklearn.model_selection import KFold
from collections import defaultdict, deque


class MCTSNode:
    """Node in the MCTS search tree"""

    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visits = 0
        self.value = 0
        self.q_hat = {}  # Action-value estimates
        self.v_hat = 0  # State-value estimate
        self.total_return = 0
        self.action_visits = {}  # Count of visits for each action
        self.rewards = {}  # List of rewards for each action


class MCTS_base:
    """Base class for MCTS algorithms"""

    def __init__(self, game=None, rollouts=100, max_workers: int = 4, debug: bool = False):
        self.root = None
        self.game = game
        self.rollouts = rollouts
        self.max_workers = max_workers
        self.debug = debug

    def search(self, state):
        """Interface method expected by experiment runner"""
        if self.game is None:
            raise ValueError("Game instance not provided to MCTS algorithm")

        temp_game = self.game.clone()
        temp_game.set_state(state)
        best_action, best_value = self.mcts_search(temp_game, self.rollouts)
        return best_action

    def _run_single_simulation(self, game, sim_id):
        """Run a single MCTS simulation - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement _run_single_simulation")

    def mcts_search(self, game, num_simulations: int) -> Tuple[int, float]:
        """Main MCTS search algorithm - to be overridden by subclasses"""
        raise NotImplementedError("Subclasses must implement mcts_search")

    def get_best_action(self, node: MCTSNode) -> int:
        """Get the best action - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement get_best_action")


class MCTS_naive(MCTS_base):
    def __init__(self, game=None, rollouts=100, exploration_weight: float = 1.4,
                 max_workers: int = 4, debug: bool = False, **kwargs):
        super().__init__(game, rollouts, max_workers, debug)
        self.exploration_weight = exploration_weight

    def mcts_search(self, game, num_simulations: int) -> Tuple[int, float]:
        """Main MCTS search algorithm"""
        # Initialize root node
        self.root = MCTSNode(game.get_state())
        self.root.visits = 1
        self.root.action_visits = {}

        # Run simulations
        for sim_idx in range(num_simulations):
            self._run_single_simulation(game, sim_idx)

        # Find best action
        best_action = self.get_best_action(self.root)

        # Calculate value
        best_value = 0.0
        if best_action in self.root.children:
            best_child = self.root.children[best_action]
            best_value = best_child.value / max(best_child.visits, 1)

        return best_action, best_value

    def choose_action(self, node: MCTSNode, game) -> int:
        """Select an action during tree traversal using PUCT formula"""
        if not node.children:
            return random.choice(game.available_moves())

        def score(action: int, child: MCTSNode) -> float:
            if child.visits == 0:
                return float('inf')

            Q = child.value / max(child.visits, 1)

            # Uniform random policy
            policy_score = 1.0 / len(node.children)

            N = node.visits
            n_a = node.action_visits.get(action, 0)  # Use action visits from parent node

            puct_score = Q + self.exploration_weight * policy_score * (math.sqrt(N) / (1 + n_a))
            return puct_score

        return max(node.children.keys(), key=lambda action: score(action, node.children[action]))

    def _run_single_simulation(self, game, sim_id):
        """Run a single MCTS simulation"""
        # Clone the game to avoid state interference
        sim_game = game.clone()
        node = self.root

        # Selection
        while node.children and not sim_game.game_over():
            action = self.choose_action(node, sim_game)

            # Update action visits before taking the action
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            sim_game.make_move(action)
            node = node.children[action]

        # Expansion
        if not sim_game.game_over():
            for action in sim_game.available_moves():
                if action not in node.children:
                    node.children[action] = MCTSNode(sim_game.get_state(), parent=node)
                    node.children[action].action_visits = {}  # Initialize action_visits

            # Choose an action for expansion
            action = self.get_rollout_action(sim_game)

            # Update action visits
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            sim_game.make_move(action)
            node = node.children[action]

        # Simulation (rollout)
        while not sim_game.game_over():
            action = self.get_rollout_action(sim_game)
            sim_game.make_move(action)

        # Backpropagation
        value = self.calculate_terminal_value(sim_game)

        while node is not None:
            node.visits += 1
            node.value += value
            node = node.parent

        return value  # Return value for potential future use

    def calculate_terminal_value(self, game) -> float:
        """Calculate the terminal state value based on game type"""
        if hasattr(game, 'calculate_score'):
            # For Go-like games
            score = game.calculate_score()
            return 1.0 if score > 0 else 0.0
        elif hasattr(game, 'is_winner'):
            # For TicTacToe-like games
            if hasattr(self.root.state, '__getitem__') and len(self.root.state) > 0:
                # Try to use the first player's symbol
                first_player_symbol = self.root.state[0]
                return 1.0 if game.is_winner(first_player_symbol) else 0.0
            else:
                # Default to checking if 'X' won (for TicTacToe)
                return 1.0 if game.is_winner('X') else 0.0
        else:
            # Generic fallback
            return 0.5  # Draw/neutral outcome

    def get_best_action(self, node: MCTSNode) -> int:
        """Select the best action after search is complete"""
        if not node.children:
            # If no children (should not happen after search), fall back to random
            return random.choice(game.available_moves())

        # Use action visits from the parent node
        return max(node.children.keys(), key=lambda action: node.action_visits.get(action, 0))

    def get_rollout_action(self, game):
        """Get rollout action based on game type"""
        if hasattr(game, 'calculate_score'):  # SmallGo
            return self.go_rollout_policy(game)
        else:  # TicTacToe or others
            return self.tictactoe_rollout_policy(game)

    def tictactoe_rollout_policy(self, game):
        """Rollout policy for TicTacToe"""
        preferred_moves = [4, 0, 2, 6, 8, 1, 3, 5, 7]
        available = game.available_moves()
        for move in preferred_moves:
            if move in available:
                return move
        return random.choice(available)

    def go_rollout_policy(self, game):
        """Simple rollout policy for Go"""
        available = game.available_moves()

        # In Go, avoid playing on the edges in rollouts
        if len(available) > 1:
            board_size = game.board_size
            center_region = []
            for move in available:
                # Skip pass move
                if move == board_size * board_size:
                    continue

                x, y = move % board_size, move // board_size
                # Check if it's not on the edge
                if 0 < x < board_size - 1 and 0 < y < board_size - 1:
                    center_region.append(move)

            if center_region:
                return random.choice(center_region)

        # Fallback to random move
        return random.choice(available)


class MCTS_IS(MCTS_base):
    def __init__(self, game=None, rollouts=100, exploration_weight: float = 1.4,
                 gamma: float = 1.0, alpha: float = 0.5, beta_base: float = 0.5,
                 lambda_param: float = 0.05, temperature: float = 1.0,
                 max_workers: int = 4, debug: bool = False, **kwargs):
        super().__init__(game, rollouts, max_workers, debug)
        self.exploration_weight = exploration_weight
        self.gamma = gamma
        self.alpha = alpha
        self.beta_base = beta_base
        self.lambda_param = lambda_param
        self.temperature = temperature

    def mcts_search(self, game, num_simulations: int) -> Tuple[int, float]:
        """Main MCTS search algorithm"""
        # Initialize root node
        self.root = MCTSNode(game.get_state())
        self.root.visits = 1
        self.root.action_visits = {}
        self.root.q_hat = {}
        self.root.total_return = 0

        # Run simulations
        for sim_idx in range(num_simulations):
            self._run_single_simulation(game, sim_idx)

        # Find best action
        best_action = self.get_best_action(self.root)

        # Calculate value
        best_value = 0.0
        if best_action in self.root.q_hat:
            best_value = self.root.q_hat[best_action]

        return best_action, best_value

    def choose_action(self, node: MCTSNode, game) -> int:
        if not node.children:
            return random.choice(game.available_moves())

        def score(action: int, child: MCTSNode) -> float:
            if child.visits == 0:
                return float('inf')

            Q = node.q_hat.get(action, 0)

            # Uniform random policy
            policy_score = 1.0 / len(node.children)

            N = node.visits
            n_a = node.action_visits.get(action, 0)

            puct_score = Q + self.exploration_weight * policy_score * (math.sqrt(N) / (1 + n_a))
            return puct_score

        return max(node.children.keys(), key=lambda action: score(action, node.children[action]))

    def get_adaptive_beta(self, node: MCTSNode, action: int) -> float:
        """Adaptively adjust beta based on visits to a state-action pair."""
        visits = node.action_visits.get(action, 0)
        beta = self.beta_base * math.exp(-self.lambda_param * visits)

        if self.debug:
            print(f"State: {node.state}, Action: {action}, Visits: {visits}, Beta: {beta}")

        return beta

    def _run_single_simulation(self, game, sim_id):
        """Run a single MCTS simulation with IS updates."""
        # Clone the game to avoid state interference
        sim_game = game.clone()
        node = self.root
        trajectory = []

        # Simulation phase
        while not sim_game.game_over():
            if not node.children:
                for action in sim_game.available_moves():
                    node.children[action] = MCTSNode(sim_game.get_state(), parent=node)
                # Use appropriate rollout policy
                action = self.get_rollout_action(sim_game)
            else:
                action = self.choose_action(node, sim_game)

            # Update action visits BEFORE taking the action
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            # Make move and get reward
            reward = sim_game.make_move(action)
            next_node = node.children[action]

            # Append to trajectory
            trajectory.append((node, action, reward, next_node))
            node = next_node

        # Update values using importance sampling
        self.mc_is_update(trajectory)

        return trajectory  # Return trajectory for potential future use

    def mc_is_update(self, trajectory: List[Tuple[MCTSNode, int, float, MCTSNode]]):
        """Update values along trajectory using Monte Carlo with Importance Sampling."""
        cumulative_return = 0
        cumulative_importance_ratio = 1.0

        for t, (node, action, reward, next_node) in enumerate(reversed(trajectory)):
            node.visits += 1

            # Initialize attributes if needed
            if not hasattr(node, 'action_visits'):
                node.action_visits = {}
            if not hasattr(node, 'total_return'):
                node.total_return = 0

            # Update cumulative return with discount
            cumulative_return = reward + self.gamma * cumulative_return

            # Monte Carlo update for q_hat
            if action not in node.q_hat:
                node.q_hat[action] = 0
            node.q_hat[action] += (cumulative_return - node.q_hat[action]) / node.action_visits[action]

            # Calculate importance ratio
            try:
                target_prob, behavior_prob = self.get_target_policy_probability(node, action)
                importance_ratio = min(target_prob / (behavior_prob + 1e-10), 10)  # Clipping for stability
            except Exception as e:
                if self.debug:
                    print(f"Policy calculation error: {e}. Using default values.")
                importance_ratio = 1.0

            # Update cumulative importance ratio
            cumulative_importance_ratio *= importance_ratio
            cumulative_importance_ratio = min(cumulative_importance_ratio, 10)  # Clipping for stability

            # IS estimate
            is_estimate = cumulative_importance_ratio * cumulative_return

            # Get adaptive beta based on state-action visits
            adaptive_beta = self.get_adaptive_beta(node, action)

            # Combine MC and IS estimates for v_hat using adaptive beta
            mc_estimate = node.total_return / node.visits
            node.v_hat = adaptive_beta * mc_estimate + (1 - adaptive_beta) * is_estimate

            # Update total return for future MC estimates
            node.total_return += cumulative_return

        return node.v_hat

    def get_target_policy_probability(self, node: MCTSNode, action: int) -> Tuple[float, float]:
        """Calculate target and behavior policy probabilities."""
        try:
            q_values = np.array([node.q_hat.get(a, 0) for a in node.children.keys()])
            softmax_probs = self.softmax(q_values)
            mcts_prob = softmax_probs[list(node.children.keys()).index(action)]
            uniform_prob = 1.0 / len(node.children)
            target_prob = (1 - self.alpha) * mcts_prob + self.alpha * uniform_prob

            # Simple uniform behavior probability
            behavior_prob = uniform_prob

            return target_prob, behavior_prob
        except Exception as e:
            if self.debug:
                print(f"Error in policy probability calculation: {e}")
            # Default to uniform probabilities
            return 1.0 / len(node.children), 1.0 / len(node.children)

    def softmax(self, x):
        """Compute softmax values for vector x with temperature control."""
        try:
            e_x = np.exp((x - np.max(x)) / self.temperature)
            return e_x / (e_x.sum() + 1e-10)  # Avoid division by zero
        except:
            # Return uniform distribution if there's an error
            return np.ones_like(x) / len(x)

    def get_best_action(self, node: MCTSNode) -> int:
        """Select the best action after search is complete."""
        if not node.children:
            # Should not happen after search, but just in case
            available = []
            if hasattr(node, 'state'):
                # Try to infer game type from state
                if isinstance(node.state, tuple) and len(node.state) == 9:  # TicTacToe
                    available = [i for i, spot in enumerate(node.state) if spot == ' ']
                else:  # Default
                    available = list(range(9))  # TicTacToe board size
            return random.choice(available)

        # Use action visits from the parent node
        return max(node.children.keys(), key=lambda action: node.action_visits.get(action, 0))

    def get_rollout_action(self, game):
        """Get rollout action based on game type."""
        if hasattr(game, 'calculate_score'):  # SmallGo
            return self.go_rollout_policy(game)
        else:  # TicTacToe or others
            return self.tictactoe_rollout_policy(game)

    def tictactoe_rollout_policy(self, game):
        """Rollout policy for TicTacToe."""
        preferred_moves = [4, 0, 2, 6, 8, 1, 3, 5, 7]
        available = game.available_moves()
        for move in preferred_moves:
            if move in available:
                return move
        return random.choice(available)

    def go_rollout_policy(self, game):
        """Simple rollout policy for Go."""
        available = game.available_moves()

        # In Go, avoid playing on the edges in rollouts
        if len(available) > 1:
            board_size = game.board_size
            center_region = []
            for move in available:
                # Skip pass move
                if move == board_size * board_size:
                    continue

                x, y = move % board_size, move // board_size
                # Check if it's not on the edge
                if 0 < x < board_size - 1 and 0 < y < board_size - 1:
                    center_region.append(move)

            if center_region:
                return random.choice(center_region)

        # Fallback to random move
        return random.choice(available)


class SimpleVarianceTracker:
    """
    Simple variance tracker for comparing beta strategies.
    Tracks value estimates for β=0, β=1, and β* across rollouts.
    """

    def __init__(self):
        # Store value estimates per rollout for each beta strategy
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
        """
        Compute optimal beta from Equation 7.

        Requires minimum 2 samples to compute variance.
        (Original threshold was 5, but lowered to 2 to improve
        variance-based β* usage in sparse search trees)
        """
        if len(self.mcts_values) < 2:  # Lowered from 5 to 2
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


class MCTS_DR(MCTS_base):
    """
    Doubly Robust MCTS with simple variance tracking.
    Supports β=0, β=1, and β* (variance-minimizing).
    """

    def __init__(
            self,
            game=None,
            rollouts=100,
            beta_base=0.5,
            lambda_param=0.01,
            use_variance_beta=False,
            gamma=0.95,
            exploration_weight=1.4,
            kfold=2,
            temperature=1.0,
            alpha=0.1,
            track_variance=False,  # Simplified flag
            target_policy_type='softmax',  # New parameter for target policy
            epsilon=0.2,  # For epsilon-greedy policy
            max_workers=1,
            debug=False
    ):
        """
        Args:
            track_variance: If True, track value estimates for variance comparison
            target_policy_type: Type of target policy ('softmax', 'epsilon_greedy', 'visit_based', 'ucb_based')
            epsilon: Epsilon parameter for epsilon-greedy policy
        """
        super().__init__(game=game, rollouts=rollouts, max_workers=max_workers, debug=debug)

        self.beta_base = beta_base
        self.lambda_param = lambda_param
        self.use_variance_beta = use_variance_beta
        self.gamma = gamma
        self.exploration_weight = exploration_weight
        self.kfold = kfold
        self.temperature = temperature
        self.alpha = alpha
        self.track_variance = track_variance
        self.target_policy_type = target_policy_type
        self.epsilon = epsilon

        # Online statistics for variance-minimizing beta
        self.stats_trackers = {}  # Dict[state_action_key, OnlineStatsTracker]

        # Simple variance tracker
        self.variance_tracker = SimpleVarianceTracker() if track_variance else None

        # Fallback usage tracking (for addressing reviewer concern)
        self.beta_usage_stats = {
            'variance_based': 0,  # Count of times variance-minimizing β* was used
            'fallback': 0,  # Count of times fallback to beta_base was used
            'total': 0  # Total beta computations
        }

    def mcts_search(self, game, num_simulations: int) -> Tuple[int, float]:
        """Main MCTS search algorithm"""
        self.root = MCTSNode(game.get_state())
        self.root.visits = 1
        self.root.action_visits = {}

        # Run simulations
        for sim_idx in range(num_simulations):
            self._run_single_simulation(game, sim_idx)

        # Find best action
        best_action = self.get_best_action(self.root)

        # Calculate value
        best_value = 0.0
        if best_action in self.root.children:
            best_child = self.root.children[best_action]
            best_value = best_child.value / max(best_child.visits, 1)

        if self.debug:
            self._print_search_summary(best_action, best_value)

        return best_action, best_value

    def _run_single_simulation(self, game, sim_idx):
        """Run a single MCTS simulation"""
        sim_game = game.clone()
        node = self.root

        # Selection & Expansion
        trajectory = []
        depth = 0

        while not sim_game.game_over():
            # Expand if needed
            if not node.children:
                for action in sim_game.available_moves():
                    node.children[action] = MCTSNode(sim_game.get_state(), parent=node)
                    node.children[action].action_visits = {}

            # Select action
            action = self.choose_action(node, sim_game)
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            # Take action
            next_state = sim_game.get_state()
            sim_game.make_move(action)
            reward = self._get_reward(sim_game, next_state)

            # Store in trajectory
            next_node = node.children[action]
            trajectory.append((node, action, reward, next_node))

            node = next_node
            depth += 1

            if depth > 100:
                break

        # Backpropagation
        self._backpropagate(trajectory, sim_idx)

        return self.root.v_hat if hasattr(self.root, 'v_hat') else 0.0

    def _backpropagate(self, trajectory: List, sim_idx: int):
        """Backpropagate with hybrid estimator and track variance"""
        v_next = 0
        cumulative_weight = 1

        for t, (node, action, reward, next_node) in enumerate(reversed(trajectory)):
            node.visits += 1

            # Initialize structures
            if not hasattr(node, 'rewards'):
                node.rewards = {}
            if not hasattr(node, 'q_hat'):
                node.q_hat = {}

            # Update rewards
            node.rewards[action] = node.rewards.get(action, []) + [reward + self.gamma * v_next]

            # Compute MCTS estimate (Equation 3)
            v_mcts = self._estimate_v_hat(node)

            # Compute Q-hat (Equation 11)
            q_hat = self._estimate_q_hat(node, action)
            node.q_hat[action] = q_hat

            # Compute importance ratio
            target_prob, behavior_prob = self._get_policy_probabilities(node, action)
            step_importance_weight = min(target_prob / (behavior_prob + 1e-10), 10)

            cumulative_weight *= step_importance_weight
            cumulative_weight = min(cumulative_weight, 10)

            # Compute DR estimate (Equation 5)
            v_dr = v_mcts + cumulative_weight * (reward + self.gamma * v_next - q_hat)

            # Get beta
            beta = self._get_beta(node, action, v_mcts, v_dr)

            # Hybrid estimate (Equation 6)
            v_hybrid = beta * v_mcts + (1 - beta) * v_dr
            node.v_hat = v_hybrid

            # Track variance at root node only
            if self.track_variance and t == len(trajectory) - 1:  # Root node
                # Record value based on configuration, not computed beta
                if not self.use_variance_beta:
                    # Fixed beta configurations
                    if abs(self.beta_base - 1.0) < 1e-6:
                        self.variance_tracker.record_value('beta_1', v_mcts)
                    elif abs(self.beta_base - 0.0) < 1e-6:
                        self.variance_tracker.record_value('beta_0', v_dr)
                    else:
                        # Other fixed beta values (e.g., 0.5) - record as hybrid
                        self.variance_tracker.record_value('beta_star', v_hybrid)
                else:
                    # Variance-minimizing beta (β*)
                    self.variance_tracker.record_value('beta_star', v_hybrid)

            v_next = v_hybrid

        return trajectory

    def _get_beta(self, node, action, v_mcts, v_dr):
        """Get beta: variance-minimizing (Eq 7) or fixed beta for pure comparison"""
        state_action_key = self._get_state_action_key(node, action)

        if self.use_variance_beta:
            # Variance-minimizing beta (β*)
            if state_action_key not in self.stats_trackers:
                self.stats_trackers[state_action_key] = OnlineStatsTracker()

            tracker = self.stats_trackers[state_action_key]
            tracker.add_samples(v_mcts, v_dr)

            beta_star = tracker.get_variance_minimizing_beta()

            # Track beta usage statistics
            self.beta_usage_stats['total'] += 1

            if beta_star is None:
                # Fallback during initial visits
                self.beta_usage_stats['fallback'] += 1
                return self.beta_base
            else:
                # Successfully used variance-minimizing β*
                self.beta_usage_stats['variance_based'] += 1
                return beta_star
        else:
            # Fixed beta for pure comparison (no decay)
            # β=1 for pure MCTS, β=0 for pure DR
            return self.beta_base

    def choose_action(self, node: MCTSNode, game) -> int:
        """Select action using PUCT (Equation 2)"""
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
        """Estimate state value (Equation 10)"""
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
        """Estimate action value using k-fold cross-validation (Equation 11)"""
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
        """
        Calculate target (π_e) and behavior policy probabilities.

        Target policy types:
        - 'softmax': Q-values through softmax (Eq 9)
        - 'epsilon_greedy': epsilon-greedy based on Q-values
        - 'visit_based': proportional to visit counts
        - 'ucb_based': UCB values through softmax
        """
        try:
            # Behavior policy is always uniform
            uniform_prob = 1.0 / len(node.children)
            behavior_prob = uniform_prob

            # Calculate target policy based on type
            if self.target_policy_type == 'softmax':
                # Original softmax policy (Eq 9)
                q_values = np.array([node.q_hat.get(a, 0) for a in node.children.keys()])
                e_x = np.exp((q_values - np.max(q_values)) / self.temperature)
                softmax_probs = e_x / (e_x.sum() + 1e-10)

                action_idx = list(node.children.keys()).index(action)
                mcts_prob = softmax_probs[action_idx]

                target_prob = (1 - self.alpha) * mcts_prob + self.alpha * uniform_prob

            elif self.target_policy_type == 'epsilon_greedy':
                # Epsilon-greedy: probability epsilon of random, 1-epsilon for best action
                q_values = {a: node.q_hat.get(a, 0) for a in node.children.keys()}
                best_action = max(q_values.keys(), key=lambda a: q_values[a])

                if action == best_action:
                    target_prob = 1 - self.epsilon + (self.epsilon / len(node.children))
                else:
                    target_prob = self.epsilon / len(node.children)

            elif self.target_policy_type == 'visit_based':
                # Based on visit counts (more visits = higher probability)
                total_visits = sum(node.action_visits.values())
                if total_visits == 0:
                    target_prob = uniform_prob
                else:
                    action_visits = node.action_visits.get(action, 0)
                    target_prob = action_visits / total_visits

            elif self.target_policy_type == 'ucb_based':
                # Based on UCB values (higher UCB = higher probability via softmax)
                ucb_values = []
                actions = list(node.children.keys())

                N = node.visits
                for a in actions:
                    Q = node.q_hat.get(a, 0)
                    n_a = node.action_visits.get(a, 0)
                    if n_a == 0:
                        ucb = float('inf')
                    else:
                        ucb = Q + self.exploration_weight * math.sqrt(math.log(N) / n_a)
                    ucb_values.append(ucb)

                # Apply softmax to UCB values
                ucb_array = np.array(ucb_values)
                # Handle inf values
                if np.any(np.isinf(ucb_array)):
                    # Give equal probability to all actions with inf UCB
                    inf_mask = np.isinf(ucb_array)
                    n_inf = np.sum(inf_mask)
                    probs = np.where(inf_mask, 1.0 / n_inf, 0.0)
                else:
                    e_ucb = np.exp((ucb_array - np.max(ucb_array)) / self.temperature)
                    probs = e_ucb / (e_ucb.sum() + 1e-10)

                action_idx = actions.index(action)
                target_prob = probs[action_idx]

            else:
                raise ValueError(f"Unknown target policy type: {self.target_policy_type}")

            return target_prob, behavior_prob

        except Exception as e:
            if self.debug:
                print(f"Policy probability error: {e}")
            uniform = 1.0 / len(node.children) if node.children else 1.0
            return uniform, uniform

    def get_best_action(self, node: MCTSNode) -> int:
        """Select best action based on visit counts"""
        if not node.children:
            if hasattr(node, 'state') and isinstance(node.state, tuple):
                available = [i for i, spot in enumerate(node.state) if spot == ' ']
                return random.choice(available) if available else 0
            return 0

        return max(node.children.keys(), key=lambda a: node.action_visits.get(a, 0))

    def _get_reward(self, game, prev_state) -> float:
        """Calculate reward from state transition"""
        if game.game_over():
            if hasattr(game, 'calculate_score'):
                score = game.calculate_score()
                return 1.0 if score > 0 else 0.0
            elif hasattr(game, 'is_winner'):
                return 0.5
        return 0.0

    def _get_state_action_key(self, node: MCTSNode, action: int) -> str:
        """
        Generate unique key for state-action pair.

        CRITICAL: Uses node.state (game state) not id(node) (object ID).
        This allows trackers to accumulate samples when the same game state
        appears multiple times across different moves or tree positions.
        """
        return f"{node.state}_{action}"

    def _print_search_summary(self, best_action, best_value):
        """Print search summary (debug mode)"""
        print(f"\n{'=' * 50}")
        print(f"Beta: {'variance-min' if self.use_variance_beta else f'{self.beta_base}'}")
        print(f"Root visits: {self.root.visits}")
        print(f"Best action: {best_action} with value {best_value:.3f}")
        print(f"{'=' * 50}\n")

    def get_beta_usage_stats(self) -> Dict:
        """
        Get statistics on variance-based β* vs fallback usage.

        Returns:
            Dictionary with usage statistics:
            - variance_based: Number of times variance-minimizing β* was used
            - fallback: Number of times fallback to beta_base was used
            - total: Total β computations
            - variance_percentage: Percentage using variance-minimizing β*
            - fallback_percentage: Percentage using fallback
        """
        stats = self.beta_usage_stats.copy()

        if stats['total'] > 0:
            stats['variance_percentage'] = (stats['variance_based'] / stats['total']) * 100
            stats['fallback_percentage'] = (stats['fallback'] / stats['total']) * 100
        else:
            stats['variance_percentage'] = 0.0
            stats['fallback_percentage'] = 0.0

        return stats

    def reset_beta_usage_stats(self):
        """Reset beta usage statistics counters."""
        self.beta_usage_stats = {
            'variance_based': 0,
            'fallback': 0,
            'total': 0
        }


class MaxMCTS(MCTS_base):
    """
    MaxMCTS(λ) with interpolation between Monte Carlo and max backup.

    Based on Algorithm 2 from Khandelwal et al. (ICML 2016):
    - Backpropagates λ-weighted returns
    - Updates Q-values using: λ * (cumulative_return) + (1-λ) * max_a Q(s',a)

    Args:
        lambda_param: λ ∈ [0,1] controls interpolation
            - λ=1: Pure Monte Carlo (standard MCTS)
            - λ=0: Pure max backup (Q-learning style)
            - λ=0.5: Balanced hybrid (recommended starting point)
        exploration_weight: C in UCB1 formula
        gamma: Discount factor for returns
    """

    def __init__(
            self,
            game=None,
            rollouts=100,
            lambda_param=0.5,  # Default to balanced hybrid
            exploration_weight=1.4,
            gamma=1.0,
            max_workers=1,
            debug=False,
            **kwargs
    ):
        super().__init__(game=game, rollouts=rollouts, max_workers=max_workers, debug=debug)

        self.lambda_param = lambda_param
        self.exploration_weight = exploration_weight
        self.gamma = gamma

        if debug:
            print(f"Initialized MaxMCTS with λ={lambda_param}")

    def mcts_search(self, game, num_simulations: int) -> Tuple[int, float]:
        """Main MaxMCTS search"""
        self.root = MCTSNode(game.get_state())
        self.root.visits = 1
        self.root.action_visits = {}

        # Run simulations
        for sim_idx in range(num_simulations):
            self._run_single_simulation(game, sim_idx)

        # Return best action
        best_action = self.get_best_action(self.root)
        best_value = self.root.q_hat.get(best_action, 0.0)

        if self.debug:
            self._print_search_summary(best_action, best_value)

        return best_action, best_value

    def _run_single_simulation(self, game, sim_idx):
        """Run single MCTS simulation with MaxMCTS backup"""
        sim_game = game.clone()
        node = self.root
        trajectory = []

        # Selection and Expansion
        depth = 0
        while not sim_game.game_over():
            # Expand if needed
            if not node.children:
                self._expand_node(node, sim_game)

            # Select action using UCB1
            action = self._select_action_ucb(node, sim_game)

            # Update action visits
            node.action_visits[action] = node.action_visits.get(action, 0) + 1

            # Take action and get reward
            next_state = sim_game.get_state()
            sim_game.make_move(action)
            reward = self._get_reward(sim_game, next_state)

            # Store trajectory
            next_node = node.children[action]
            trajectory.append((node, action, reward, next_node))

            node = next_node
            depth += 1

            if depth > 100:  # Prevent infinite loops
                break

        # Backpropagation with λ-return
        self._backpropagate_lambda(trajectory)

    def _expand_node(self, node, game):
        """Expand node by adding all legal actions"""
        for action in game.available_moves():
            node.children[action] = MCTSNode(game.get_state(), parent=node)
            node.children[action].action_visits = {}

            # Initialize Q-value
            if action not in node.q_hat:
                node.q_hat[action] = 0.0

    def _select_action_ucb(self, node, game):
        """Select action using UCB1"""
        if not node.children:
            return random.choice(game.available_moves())

        def ucb_score(action):
            child = node.children[action]

            if child.visits == 0:
                return float('inf')

            # Q-value
            q_value = node.q_hat.get(action, 0.0)

            # UCB exploration term
            n_a = node.action_visits.get(action, 0)
            exploration = self.exploration_weight * math.sqrt(math.log(node.visits + 1) / (n_a + 1))

            return q_value + exploration

        return max(node.children.keys(), key=ucb_score)

    def _backpropagate_lambda(self, trajectory: List[Tuple]):
        """
        Backpropagate using λ-return (MaxMCTS backup strategy).

        From Khandelwal et al. Algorithm 2:
        Q(s,a) ← Q(s,a) + α * [G_λ - Q(s,a)]

        where G_λ = λ * R_t + (1-λ) * max_a' Q(s',a')

        For λ=1: G_λ = R_t (pure Monte Carlo)
        For λ=0: G_λ = max_a' Q(s',a') (pure max backup)
        """
        # Compute cumulative return from end
        cumulative_return = 0.0

        # Traverse trajectory backwards
        for node, action, reward, next_node in reversed(trajectory):
            # Update visits
            node.visits += 1
            next_node.visits += 1

            # Compute cumulative return
            cumulative_return = reward + self.gamma * cumulative_return

            # Get max Q-value from next state
            if next_node.children and next_node.q_hat:
                max_next_q = max(next_node.q_hat.values())
            else:
                max_next_q = 0.0

            # Compute λ-return: interpolation between MC return and max backup
            lambda_return = (
                    self.lambda_param * cumulative_return +
                    (1 - self.lambda_param) * max_next_q
            )

            # Update Q-value with incremental average
            n_sa = node.action_visits.get(action, 1)
            alpha = 1.0 / n_sa  # Learning rate

            old_q = node.q_hat.get(action, 0.0)
            node.q_hat[action] = old_q + alpha * (lambda_return - old_q)

            # Update V-value as max over Q-values
            if node.q_hat:
                node.v_hat = max(node.q_hat.values())
            else:
                node.v_hat = 0.0

            # Update total return for monitoring
            node.total_return += cumulative_return

            if self.debug and node == self.root:
                print(f"Root update: action={action}, λ-return={lambda_return:.3f}, "
                      f"Q={node.q_hat[action]:.3f}")

    def _get_reward(self, game, prev_state):
        """Get immediate reward from taking action"""
        if game.game_over():
            # Terminal reward
            if hasattr(game, 'calculate_score'):  # Go
                score = game.calculate_score()
                # Normalize to [-1, 1]
                return 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
            elif hasattr(game, 'is_winner'):  # TicTacToe
                current_player = prev_state.get('current_player', 'X') if isinstance(prev_state, dict) else prev_state[
                    0]
                return 1.0 if game.is_winner(current_player) else 0.0
            else:
                return 0.0
        else:
            # No intermediate rewards for these games
            return 0.0

    def get_best_action(self, node: MCTSNode) -> int:
        """Get best action based on visit counts"""
        if not node.children:
            return random.choice(list(range(9)))  # Fallback

        # Return action with highest visit count (robust child selection)
        return max(node.children.keys(),
                   key=lambda a: node.action_visits.get(a, 0))

    def _print_search_summary(self, best_action, best_value):
        """Print search statistics"""
        print(f"\n=== MaxMCTS(λ={self.lambda_param}) Search Summary ===")
        print(f"Best action: {best_action}")
        print(f"Estimated value: {best_value:.3f}")
        print(f"Root visits: {self.root.visits}")
        print(f"Root Q-values: {self.root.q_hat}")

        if self.root.children:
            print("\nAction statistics:")
            for action in sorted(self.root.children.keys()):
                visits = self.root.action_visits.get(action, 0)
                q_val = self.root.q_hat.get(action, 0.0)
                print(f"  Action {action}: visits={visits}, Q={q_val:.3f}")