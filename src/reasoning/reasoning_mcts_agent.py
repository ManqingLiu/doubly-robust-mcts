import numpy as np
from sklearn.model_selection import KFold
import torch
from tqdm import tqdm
import math
import re
from collections import defaultdict, deque
from reasoning_llm_policy import ReasoningLLMPolicy

DISCOUNT_FACTOR = 0.95


# =============================================================================
# rStar-Math Implementation
# Based on: Guan, Xinyu, et al. "rStar-Math: Small LLMs Can Master Math Reasoning
# with Self-Evolved Deep Thinking." arXiv preprint arXiv:2501.04519 (2025).
# =============================================================================

class RStarStateNode:
    """State node for rStar-Math MCTS tree"""

    def __init__(self, observation=None, history=None, done=False):
        self.observation = observation
        self.history = history if history is not None else []
        self.done = done
        self.id = None
        self.valid_actions = []

        # MCTS statistics
        self.N = 0  # Visit count
        self.children = {}  # action -> RStarActionNode

        # For PPM scoring
        self.ppm_score = 0.0

        # Parent reference
        self.parent = None
        self.parent_action = None


class RStarActionNode:
    """Action node for rStar-Math MCTS tree"""

    def __init__(self, action):
        self.action = action
        self.N = 0  # Visit count
        self.Q = 0.0  # Q-value (based on terminal outcomes)
        self.W = 0.0  # Total value (for averaging)
        self.child = None  # Next state node

        # PPM-related
        self.ppm_score = 0.0  # Process preference score for this action


class RStarMathAgent:
    """
    rStar-Math MCTS Agent for mathematical reasoning.

    Implements the key components from Guan et al. (2025):
    1. UCT selection with Q-values: q(s) + c * sqrt(ln(N) / n(s))
    2. Process Preference Model (PPM) for step evaluation
    3. Q-value backpropagation based on terminal outcomes
    4. Optional code verification for step validation

    Reference: arXiv:2501.04519
    """

    def __init__(self, args, env, name='RStarMath', use_llm=True,
                 exploration_constant=1.4, num_rollouts=1, num_candidates=1,
                 use_code_verification=False, ppm_weight=0.5,
                 use_ppm=False, ppm_num_samples=1, rstar_max_depth=3):
        """
        Args:
            args: Experiment arguments
            env: Environment wrapper
            exploration_constant: UCT exploration constant (c in paper)
            num_rollouts: Number of MCTS rollouts per step (default 8 as in paper)
            num_candidates: Number of candidate actions to consider (default 5)
            use_code_verification: Whether to verify steps with code execution
            ppm_weight: Weight for PPM score in action selection (0-1)
            use_ppm: Whether to use PPM scoring (False = uniform probs, much faster)
            ppm_num_samples: Number of LLM samples for PPM scoring (default 1 for speed)
            rstar_max_depth: Max depth for MCTS simulation (default 3 for speed)
        """
        self.env = env
        self.name = name
        self.args = args
        self.seed = args.seed

        # MCTS parameters
        self.exploration_constant = exploration_constant
        self.num_rollouts = num_rollouts
        self.num_candidates = num_candidates
        self.max_depth = rstar_max_depth  # Use separate, smaller depth for rStar
        self.simulation_num = args.simulation_num
        self.discount_factor = args.discount_factor

        # PPM parameters
        self.ppm_weight = ppm_weight
        self.use_code_verification = use_code_verification
        self.use_ppm = use_ppm
        self.ppm_num_samples = ppm_num_samples

        # LLM policy - only create if PPM is needed
        self.use_llm = use_llm
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.llm_policy = None

        if use_llm and use_ppm:
            task_type = 'gsm8k' if hasattr(env.env, 'current_question') else 'mmlu'
            self.llm_policy = ReasoningLLMPolicy(
                device=self.device,
                model=args.policy_model,
                task_type=task_type
            )

        # Tree storage
        self.root = None
        self.state_dict = {}

        # Statistics
        self.q_value_history = []
        self.ppm_score_history = []

        # Debug timing
        self.debug_timing = getattr(args, 'verbose', False)
        self.timing_stats = {'env_step': 0, 'build_node': 0, 'total_sims': 0}

    def search(self, observation, history, cur_depth, valid_actions, done):
        """
        Main search function using rStar-Math MCTS.

        Performs multiple rollouts to find the best action using:
        - UCT selection
        - PPM-guided evaluation
        - Q-value backpropagation
        """
        init_history = history.copy()

        # Initialize root node
        self.root = self._build_state_node(observation, history, valid_actions, done)

        # Perform MCTS rollouts (disable tqdm for speed)
        for rollout_idx in range(self.simulation_num):
            # Reset environment for simulation
            if hasattr(self.env, 'reset_to_state'):
                self.env.reset_to_state(init_history)

            # Run single MCTS simulation
            self._run_simulation(self.root, 0)

        # Select best action based on visit counts and Q-values
        best_action = self._select_best_action(self.root)

        # Print statistics
        self._print_statistics()

        return best_action

    def _build_state_node(self, observation, history, valid_actions, done):
        """Build a new state node"""
        node = RStarStateNode(observation=observation, history=history, done=done)
        node.id = self._state_id(history)
        node.valid_actions = valid_actions

        # Initialize action children with uniform PPM scores by default
        for action in valid_actions:
            node.children[action] = RStarActionNode(action)
            node.children[action].ppm_score = 1.0 / len(valid_actions) if valid_actions else 0

        # Get PPM scores for this state (using LLM probabilities as proxy)
        # Only if use_ppm is enabled (can be slow due to LLM calls)
        if self.use_ppm and self.llm_policy and valid_actions:
            try:
                probs, _ = self.llm_policy.calculate_emperical_prob(
                    history, observation, valid_actions,
                    self.env.get_goal(),
                    self.ppm_num_samples,  # Configurable: default 1 for speed
                    0, 0.95
                )
                # Use LLM probs as PPM scores
                for i, action in enumerate(valid_actions):
                    if action in node.children:
                        node.children[action].ppm_score = probs[i]
            except Exception as e:
                # Fallback to uniform (already set above)
                pass

        self.state_dict[node.id] = node
        return node

    def _state_id(self, history):
        """Create unique state identifier"""
        if not history:
            return "root"
        return f"steps_{len(history)}_" + "_".join(
            [str(step.get('action', '')) for step in history[-3:]]
        )

    def _run_simulation(self, node, depth):
        """
        Run a single MCTS simulation from the given node.

        Implements the rStar-Math algorithm:
        1. Selection: UCT with Q-values
        2. Expansion: Add new nodes
        3. Simulation: Rollout to terminal
        4. Backpropagation: Update Q-values based on outcome
        """
        if node.done or depth >= self.max_depth:
            return self._evaluate_terminal(node)

        # Selection: Choose action using UCT
        action = self._select_action_uct(node)
        if action is None:
            return self._evaluate_terminal(node)
        action_node = node.children[action]

        # Save environment state
        saved_state = self._save_env_state()

        # Execute action (this is the main LLM call)
        import time as _time
        t0 = _time.time()
        obs, reward, done, history, valid_actions = self.env.step(action)
        self.timing_stats['env_step'] += _time.time() - t0

        # Check if we need to expand
        if action_node.child is None:
            # Expansion: Create new state node
            t0 = _time.time()
            child_node = self._build_state_node(obs, history, valid_actions, done)
            self.timing_stats['build_node'] += _time.time() - t0
            child_node.parent = node
            child_node.parent_action = action
            action_node.child = child_node
        else:
            child_node = action_node.child

        # Recursive simulation or terminal evaluation
        if done:
            value = self._evaluate_terminal_reward(reward)
        else:
            value = reward + self.discount_factor * self._run_simulation(child_node, depth + 1)

        # Restore environment state
        self._restore_env_state(saved_state)

        # Backpropagation: Update Q-values
        self._backpropagate(node, action, value)

        return value

    def _select_action_uct(self, node):
        """
        Select action using UCT formula from rStar-Math.

        UCT = Q(s,a) + c * sqrt(ln(N(s)) / N(s,a))

        Also incorporates PPM score:
        Score = (1 - ppm_weight) * UCT + ppm_weight * PPM(s,a)
        """
        if not node.children:
            return None

        best_score = float('-inf')
        best_actions = []

        total_visits = node.N + 1  # Add 1 to avoid log(0)

        for action, action_node in node.children.items():
            if action_node.N == 0:
                # Unexplored action: prioritize based on PPM score
                uct_score = float('inf')
                combined_score = uct_score
            else:
                # UCT formula
                q_value = action_node.Q
                exploration = self.exploration_constant * math.sqrt(
                    math.log(total_visits) / action_node.N
                )
                uct_score = q_value + exploration

                # Combine with PPM score
                combined_score = (1 - self.ppm_weight) * uct_score + \
                                 self.ppm_weight * action_node.ppm_score

            if combined_score > best_score:
                best_score = combined_score
                best_actions = [action]
            elif combined_score == best_score:
                best_actions.append(action)

        # Random tiebreaker weighted by PPM score
        if len(best_actions) > 1:
            ppm_scores = [node.children[a].ppm_score for a in best_actions]
            total_ppm = sum(ppm_scores) + 1e-10
            probs = [s / total_ppm for s in ppm_scores]
            return np.random.choice(best_actions, p=probs)

        return best_actions[0] if best_actions else list(node.children.keys())[0]

    def _evaluate_terminal(self, node):
        """Evaluate terminal state"""
        # Check if we reached a correct solution
        if hasattr(self.env, 'check_progress'):
            progress = self.env.check_progress(node.observation, self.env.get_goal())
            return progress
        return 0

    def _evaluate_terminal_reward(self, reward):
        """
        Convert reward to Q-value following rStar-Math convention.

        Q = 1 if correct answer, -1 if incorrect
        """
        if reward > 0:
            return 1.0  # Correct answer
        elif reward < 0:
            return -1.0  # Incorrect answer
        return 0.0  # Neutral/ongoing

    def _backpropagate(self, node, action, value):
        """
        Backpropagate value through the tree.

        Updates Q-values using incremental mean:
        Q(s,a) = Q(s,a) + (value - Q(s,a)) / N(s,a)
        """
        action_node = node.children[action]

        # Update visit counts
        node.N += 1
        action_node.N += 1

        # Update Q-value using incremental mean
        action_node.W += value
        action_node.Q = action_node.W / action_node.N

        # Track statistics
        self.q_value_history.append(action_node.Q)

    def _select_best_action(self, node):
        """
        Select best action after search is complete.

        Uses combination of:
        1. Visit count (most explored)
        2. Q-value (highest expected value)
        3. PPM score (process preference)
        """
        if not node.children:
            return None

        # Find action with highest visit count (robust selection)
        best_action = None
        best_visits = -1
        best_q = float('-inf')

        print("\nrStar-Math Action Selection:")
        for action, action_node in node.children.items():
            if action_node.N > 0:
                print(f"  Action: {action}, N: {action_node.N}, "
                      f"Q: {action_node.Q:.3f}, PPM: {action_node.ppm_score:.3f}")

            # Primary: visit count, Secondary: Q-value
            if action_node.N > best_visits or \
                    (action_node.N == best_visits and action_node.Q > best_q):
                best_visits = action_node.N
                best_q = action_node.Q
                best_action = action

        return best_action

    def _save_env_state(self):
        """Save current environment state"""
        return {
            'reasoning_chain': self.env.env.reasoning_chain.copy() if hasattr(self.env.env, 'reasoning_chain') else [],
            'step_count': self.env.env.step_count if hasattr(self.env.env, 'step_count') else 0,
            'done': self.env.env.done if hasattr(self.env.env, 'done') else False
        }

    def _restore_env_state(self, saved_state):
        """Restore environment state"""
        if hasattr(self.env.env, 'reasoning_chain'):
            self.env.env.reasoning_chain = saved_state['reasoning_chain']
        if hasattr(self.env.env, 'step_count'):
            self.env.env.step_count = saved_state['step_count']
        if hasattr(self.env.env, 'done'):
            self.env.env.done = saved_state['done']

    def _print_statistics(self):
        """Print search statistics"""
        print(f"\nrStar-Math Statistics:")
        print(f"  Max depth: {self.max_depth}")
        print(f"  Simulations: {self.simulation_num}")
        print(f"  Use PPM: {self.use_ppm}")

        if self.q_value_history:
            print(f"  Q-value mean: {np.mean(self.q_value_history):.3f}")
            print(f"  Q-value std: {np.std(self.q_value_history):.3f}")
            print(f"  Total Q-updates: {len(self.q_value_history)}")

        # Print timing breakdown
        print(f"  Timing breakdown:")
        print(f"    env.step() total: {self.timing_stats['env_step']:.2f}s")
        print(f"    build_node() total: {self.timing_stats['build_node']:.2f}s")

        # Reset timing for next search
        self.timing_stats = {'env_step': 0, 'build_node': 0, 'total_sims': 0}

    def verify_with_code(self, reasoning_step):
        """
        Optional: Verify reasoning step with code execution.

        This is a simplified version of rStar-Math's code verification.
        Returns True if the step can be verified, False otherwise.
        """
        if not self.use_code_verification:
            return True

        # Extract any Python code from the reasoning step
        code_pattern = r'```python\n(.*?)```'
        matches = re.findall(code_pattern, reasoning_step, re.DOTALL)

        if not matches:
            return True  # No code to verify

        for code in matches:
            try:
                # Execute in restricted environment
                exec_globals = {'__builtins__': {'abs': abs, 'round': round,
                                                 'int': int, 'float': float,
                                                 'sum': sum, 'len': len,
                                                 'range': range, 'print': print}}
                exec(code, exec_globals)
                return True
            except Exception:
                return False

        return True


# =============================================================================
# End of rStar-Math Implementation
# =============================================================================


class OnlineStatsTracker:
    """
    Tracks variance and covariance online for variance-minimizing beta.

    Updated to match the implementation in MCTS_class.py.
    Uses a sliding window to track MCTS and DR/IS value estimates.
    """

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

        β* = (Var(V_DR) - Cov(V_MCTS, V_DR)) / (Var(V_MCTS) + Var(V_DR) - 2*Cov(V_MCTS, V_DR))

        Requires minimum 2 samples to compute variance.
        """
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


class StateNode:
    def __init__(self, reward=0, done=False):
        self.observation = None
        self.state = None
        self.prev_action = None
        self.id = None
        self.valid_actions = None
        self.history = []
        self.parent = None
        self.parent_action_id = None
        self.best_action_node = None

        self.N = 0
        self.children = []
        self.children_probs = []
        self.reward = reward / (1 - DISCOUNT_FACTOR)
        self.score = 0
        self.done = done
        self.predicted_reward = 0
        self.use_llm = False
        self.visits = 0

        # For MaxMCTS lambda-return
        self.v_hat = 0


class ActionNode:
    def __init__(self, action):
        self.action = action
        self.N = 0
        self.Q = 0
        self.Q_hat = 0
        self.Rs = []
        self.children = None
        self.children_id = None


class EnhancedReasoningMCTSAgent:
    """
    MCTS Agent with variance-minimizing beta and MaxMCTS support for reasoning tasks.

    Supports the following estimators:
    - 'q-value' / 'mcts': Standard MCTS (β=1)
    - 'is': Importance Sampling with adaptive beta
    - 'is_var': IS with variance-minimizing beta
    - 'dr': Doubly Robust with adaptive beta
    - 'dr_var': DR with variance-minimizing beta (MCTS-DR-beta-star)
    - 'dr_beta0': DR with fixed β=0 (pure DR, MCTS-DR-beta0)
    - 'maxmcts': MaxMCTS with lambda-return backpropagation
    """

    def __init__(self, args, env, name='EnhancedReasoningMCTS', use_llm=True,
                 estimator='q-value', kfold=None, alpha=0.5,
                 beta_base=0.25, lambda_param=0.05, temperature=1.0,
                 use_variance_beta=False, maxmcts_lambda=0.5):
        self.env = env
        self.name = name
        self.seed = args.seed
        self.round = args.round
        self.root = None

        self.exploration_constant = args.exploration_constant
        self.bonus_constant = args.bonus_constant
        self.max_depth = args.max_depth
        self.simulation_per_act = args.simulation_per_act
        self.discount_factor = args.discount_factor
        self.simulation_num = args.simulation_num

        self.use_llm = use_llm
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        if use_llm:
            # Determine task type from environment
            task_type = 'gsm8k' if hasattr(env.env, 'current_question') and hasattr(env.env,
                                                                                    'correct_answer') else 'mmlu'
            self.llm_policy = ReasoningLLMPolicy(device=self.device, model=args.policy_model, task_type=task_type)

        self.state_dict = {}
        self.action_embedding = {}
        self.estimator = estimator
        self.kfold = kfold
        self.alpha = alpha

        # Parameters for adaptive beta
        self.beta_base = beta_base
        self.lambda_param = lambda_param
        self.temperature = temperature

        # Variance-minimizing beta settings
        self.use_variance_beta = use_variance_beta
        self.stats_trackers = {}  # Dict[state_action_key, OnlineStatsTracker]

        # MaxMCTS settings
        self.maxmcts_lambda = maxmcts_lambda
        self.gamma = args.discount_factor  # Use same discount factor

        # Statistics tracking
        self.beta_history = []  # Track beta values for analysis
        self.q_value_history = []  # Track Q-values for variance analysis

        # Beta usage stats (for addressing reviewer concern)
        self.beta_usage_stats = {
            'variance_based': 0,
            'fallback': 0,
            'total': 0
        }

    def get_state_action_key(self, state_node, action_node):
        """Create unique key for state-action pair"""
        return f"{state_node.id}_{action_node.action}"

    def get_adaptive_beta(self, state_node, action_node, mcts_value=None, estimator_value=None):
        """
        Get beta using variance-minimizing approach (Equation 7) or fixed beta.

        Updated to match the implementation in MCTS_class.py with OnlineStatsTracker.
        """
        # Handle special cases for fixed beta estimators
        if self.estimator == 'dr_beta0':
            # Pure DR (β=0)
            return 0.0

        if self.estimator in ['mcts', 'q-value']:
            # Pure MCTS (β=1)
            return 1.0

        if not self.use_variance_beta:
            # Original heuristic beta with exponential decay
            visits = action_node.N if action_node is not None else 0
            beta = self.beta_base * math.exp(-self.lambda_param * visits)
            self.beta_history.append(beta)
            return beta

        # Variance-minimizing beta (β*)
        key = self.get_state_action_key(state_node, action_node)

        # Initialize tracker if needed
        if key not in self.stats_trackers:
            self.stats_trackers[key] = OnlineStatsTracker()

        tracker = self.stats_trackers[key]

        # Add current samples if provided
        if mcts_value is not None and estimator_value is not None:
            tracker.add_samples(mcts_value, estimator_value)

        # Try to compute variance-minimizing beta
        beta_star = tracker.get_variance_minimizing_beta()

        # Track beta usage statistics
        self.beta_usage_stats['total'] += 1

        if beta_star is not None:
            # Successfully used variance-minimizing β*
            self.beta_usage_stats['variance_based'] += 1
            beta = beta_star
            # Debug logging
            if len(self.beta_history) % 100 == 0:
                print(f"[Variance-min] Using β*={beta:.3f} for {key}")
        else:
            # Fallback to heuristic if insufficient samples
            self.beta_usage_stats['fallback'] += 1
            visits = action_node.N if action_node is not None else 0
            beta = self.beta_base * math.exp(-self.lambda_param * visits)
            if len(self.beta_history) % 100 == 0:
                print(f"[Fallback] Using heuristic β={beta:.3f} (insufficient samples)")

        # Track beta values
        self.beta_history.append(beta)

        return beta

    def get_beta_usage_stats(self):
        """
        Get statistics on variance-based β* vs fallback usage.
        """
        stats = self.beta_usage_stats.copy()

        if stats['total'] > 0:
            stats['variance_percentage'] = (stats['variance_based'] / stats['total']) * 100
            stats['fallback_percentage'] = (stats['fallback'] / stats['total']) * 100
        else:
            stats['variance_percentage'] = 0.0
            stats['fallback_percentage'] = 0.0

        return stats

    def calculate_behavior_policy(self, state_node):
        behavior_policy = dict(zip(state_node.valid_actions, state_node.children_probs))
        return behavior_policy

    def calculate_target_policy(self, state_node):
        q_values = [child.Q for child in state_node.children]
        if not q_values:
            return {}

        exp_q = np.exp(q_values - np.max(q_values))
        softmax_q = exp_q / exp_q.sum()

        target_policy = {}
        for i, child in enumerate(state_node.children):
            action = child.action
            probability = softmax_q[i]
            target_policy[action] = probability

        return target_policy

    def update_doubly_robust(self, trajectory, alpha=0.5):
        """Update using doubly robust estimation with value tracking"""
        v_next = 0
        cumulative_weight = 1

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            target_policy = self.calculate_target_policy(state_node)
            behavior_policy = self.calculate_behavior_policy(state_node)

            # Blend policies
            blended_policy = {
                action: (1 - alpha) * target_policy.get(action, 0) + alpha * behavior_policy.get(action, 1e-10)
                for action in behavior_policy}

            # Normalize
            total = sum(blended_policy.values())
            if total > 0:
                blended_policy = {action: prob / total for action, prob in blended_policy.items()}

            # Calculate importance weight
            if action_node.action in blended_policy and action_node.action in behavior_policy:
                step_weight = blended_policy[action_node.action] / max(behavior_policy[action_node.action], 1e-10)
            else:
                step_weight = 1.0

            cumulative_weight *= step_weight
            cumulative_weight = min(cumulative_weight, 20)  # Clipping

            # Estimate V_hat (MCTS estimate)
            v_hat = 0
            for a, child in zip(state_node.valid_actions, state_node.children):
                if child.N > 0 and a in target_policy:
                    v_hat += target_policy[a] * np.mean(child.Rs)

            # K-fold CV for Q estimation
            data = np.array(action_node.Rs) if action_node.Rs else np.array([0])

            if len(data) == 0:
                v_dr = reward + self.discount_factor * v_next
            elif len(data) < self.kfold:
                q_estimate = np.mean(data)
                v_dr = self.calculate_dr_estimate(v_hat, q_estimate, reward, v_next, cumulative_weight)
            else:
                kf = KFold(n_splits=self.kfold, shuffle=True, random_state=42)
                fold_estimates = []

                for train_index, test_index in kf.split(data):
                    q_estimate = np.mean(data[train_index])
                    test_rewards = data[test_index]
                    fold_dr_estimates = []
                    for test_reward in test_rewards:
                        dr_estimate = self.calculate_dr_estimate(v_hat, q_estimate, test_reward, v_next,
                                                                 cumulative_weight)
                        fold_dr_estimates.append(dr_estimate)
                    fold_estimates.append(np.mean(fold_dr_estimates))

                v_dr = np.mean(fold_estimates)

            v_next = v_dr

        return v_next

    def calculate_dr_estimate(self, v_hat, q_estimate, reward, v_next, step_weight):
        """Calculate doubly robust estimate"""
        return v_hat + step_weight * (reward + self.discount_factor * v_next - q_estimate)

    def update_step_wise_is(self, trajectory):
        """Update using step-wise importance sampling"""
        cumulative_return = 0
        cumulative_weight = 1

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            target_policy = self.calculate_target_policy(state_node)
            behavior_policy = self.calculate_behavior_policy(state_node)

            if action_node.action in target_policy and action_node.action in behavior_policy:
                rho = target_policy[action_node.action] / max(behavior_policy[action_node.action], 1e-8)
            else:
                rho = 1.0

            rho = min(rho, 10)  # Clipping

            cumulative_weight *= rho
            cumulative_return += cumulative_weight * (reward * self.discount_factor ** t)

        return cumulative_return

    def update_maxmcts_lambda(self, trajectory):
        """
        Update using MaxMCTS lambda-return backpropagation.

        Based on Algorithm 2 from Khandelwal et al. (ICML 2016):
        G_λ = λ * R_t + (1-λ) * max_a' Q(s',a')

        Where:
        - λ=1: Pure Monte Carlo (standard MCTS)
        - λ=0: Pure max backup (Q-learning style)
        - λ=0.5: Balanced hybrid (recommended)
        """
        cumulative_return = 0

        # Traverse trajectory backwards
        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            # Compute cumulative return
            cumulative_return = reward + self.gamma * cumulative_return

            # Get max Q-value from next state
            max_next_q = 0.0
            if next_state_node.children:
                child_q_values = [c.Q for c in next_state_node.children if c.N > 0]
                if child_q_values:
                    max_next_q = max(child_q_values)

            # Compute λ-return: interpolation between MC return and max backup
            lambda_return = (
                    self.maxmcts_lambda * cumulative_return +
                    (1 - self.maxmcts_lambda) * max_next_q
            )

            # Update Q-value with incremental average
            n_sa = action_node.N + 1
            alpha = 1.0 / n_sa  # Learning rate

            old_q = action_node.Q
            action_node.Q = old_q + alpha * (lambda_return - old_q)

            # Update V-value as max over Q-values
            if state_node.children:
                child_q_values = [c.Q for c in state_node.children if c.N > 0]
                if child_q_values:
                    state_node.v_hat = max(child_q_values)
                else:
                    state_node.v_hat = 0.0

        return cumulative_return

    def search(self, observation, history, cur_depth, valid_actions, done):
        """Search for best action using MCTS"""
        init_history = history.copy()

        self.root = self.build_state(observation, history, valid_actions, done, use_llm=self.use_llm)

        for _ in tqdm(range(self.simulation_num)):
            # Reset environment state for simulation
            if hasattr(self.env, 'reset_to_state'):
                self.env.reset_to_state(init_history)

            _, root = self.simulate(self.root, 0)
            self.root = root

        # Select best action
        best_action_node_idx = self.greedy_action_node(self.root, 0, 0, if_print=True)
        best_action_node = self.root.children[best_action_node_idx]
        self.root.best_action_node = best_action_node

        # Print beta statistics if using variance-minimizing
        if self.use_variance_beta and self.beta_history:
            print(f"Beta statistics: mean={np.mean(self.beta_history):.3f}, "
                  f"std={np.std(self.beta_history):.3f}, "
                  f"min={np.min(self.beta_history):.3f}, "
                  f"max={np.max(self.beta_history):.3f}")

            # Print beta usage stats
            usage_stats = self.get_beta_usage_stats()
            print(f"Beta usage: variance-based={usage_stats['variance_percentage']:.1f}%, "
                  f"fallback={usage_stats['fallback_percentage']:.1f}%")

        return self.root.best_action_node.action

    @staticmethod
    def state_id(history: list):
        """Create unique state identifier from history"""
        if not history:
            return "root"
        return f"steps_{len(history)}_" + "_".join([str(step.get('action', '')) for step in history[-3:]])

    def build_state(self, observation, history, valid_actions, done, reward=0, prev_action='<s>', use_llm=False):
        """Build state node"""
        state = StateNode()
        state.observation = observation
        state.state = observation
        state.done = done
        state.reward = reward
        state.prev_action = prev_action
        state.history = history
        state.id = self.state_id(history)
        state.valid_actions = valid_actions
        state.use_llm = use_llm

        if not use_llm:
            state.children_probs = np.ones((len(state.valid_actions),)) / len(state.valid_actions)
        else:
            try:
                state.children_probs, state.predicted_reward = self.llm_policy.calculate_emperical_prob(
                    history, observation, valid_actions, self.env.get_goal(), 10, 0, 0.95)
            except Exception as e:
                print(f"Error getting LLM probabilities: {e}")
                state.children_probs = np.ones((len(state.valid_actions),)) / len(state.valid_actions)
                state.predicted_reward = 0

        self.state_dict[state.id] = state

        for valid_action in state.valid_actions:
            state.children.append(ActionNode(valid_action))

        return state

    def simulate(self, state_node, depth, trajectory=None):
        """Simulate episode from current state"""
        if trajectory is None:
            trajectory = []

        if state_node.done or depth == self.max_depth:
            return 0, state_node

        best_action_node_idx = self.greedy_action_node(state_node, self.exploration_constant, self.bonus_constant)
        best_action_node = state_node.children[best_action_node_idx]

        # Save current environment state
        saved_reasoning_chain = self.env.env.reasoning_chain.copy() if hasattr(self.env.env, 'reasoning_chain') else []
        saved_step_count = self.env.env.step_count if hasattr(self.env.env, 'step_count') else 0
        saved_done = self.env.env.done if hasattr(self.env.env, 'done') else False

        # Execute action in environment
        observation, reward, done, history, valid_actions = self.env.step(best_action_node.action)
        next_state_id = self.state_id(history)

        # Build or retrieve next state
        if next_state_id == best_action_node.children_id:
            next_state_node = best_action_node.children
        else:
            next_state_node = self.build_state(observation, history, valid_actions, done, reward,
                                               prev_action=best_action_node.action, use_llm=self.use_llm)
            next_state_node.parent = state_node
            best_action_node.children = next_state_node
            best_action_node.children_id = next_state_id

        trajectory.append((state_node, best_action_node, reward, next_state_node))

        # Continue simulation or rollout
        if next_state_node.id not in self.state_dict or next_state_node.N == 0:
            R = reward + self.discount_factor * self.rollout(next_state_node, depth + 1)
        else:
            r, next_state_node = self.simulate(next_state_node, depth + 1, trajectory)
            R = reward + self.discount_factor * r

        # Restore environment state after simulation
        if hasattr(self.env.env, 'reasoning_chain'):
            self.env.env.reasoning_chain = saved_reasoning_chain
        if hasattr(self.env.env, 'step_count'):
            self.env.env.step_count = saved_step_count
        if hasattr(self.env.env, 'done'):
            self.env.env.done = saved_done

        # Apply estimator with value tracking for variance-minimizing beta
        if self.estimator == "is":
            IS_R = self.update_step_wise_is(trajectory)
            beta = self.get_adaptive_beta(state_node, best_action_node, mcts_value=R, estimator_value=IS_R)
            combined_R = beta * R + (1 - beta) * IS_R
        elif self.estimator == "is_var":
            IS_R = self.update_step_wise_is(trajectory)
            beta = self.get_adaptive_beta(state_node, best_action_node, mcts_value=R, estimator_value=IS_R)
            combined_R = beta * R + (1 - beta) * IS_R
        elif self.estimator == "dr":
            DR_R = self.update_doubly_robust(trajectory, alpha=self.alpha)
            beta = self.get_adaptive_beta(state_node, best_action_node, mcts_value=R, estimator_value=DR_R)
            combined_R = beta * R + (1 - beta) * DR_R
        elif self.estimator == "dr_var":
            DR_R = self.update_doubly_robust(trajectory, alpha=self.alpha)
            beta = self.get_adaptive_beta(state_node, best_action_node, mcts_value=R, estimator_value=DR_R)
            combined_R = beta * R + (1 - beta) * DR_R
        elif self.estimator == "dr_beta0":
            # Pure DR with β=0
            DR_R = self.update_doubly_robust(trajectory, alpha=self.alpha)
            beta = 0.0  # Fixed β=0
            combined_R = DR_R  # Pure DR estimate
            self.beta_history.append(beta)
        elif self.estimator == "maxmcts":
            # MaxMCTS with lambda-return
            combined_R = self.update_maxmcts_lambda(trajectory)
            # No beta tracking for MaxMCTS
        else:
            # Standard MCTS (q-value)
            combined_R = R

        # Update statistics
        state_node.N += 1
        best_action_node.N += 1
        best_action_node.children = next_state_node
        best_action_node.Rs.append(combined_R)

        # For MaxMCTS, Q is updated in update_maxmcts_lambda
        if self.estimator != "maxmcts":
            best_action_node.Q = np.mean(best_action_node.Rs)

        # Track Q-value for variance analysis
        self.q_value_history.append(best_action_node.Q)

        state_node.best_action_node = best_action_node
        return combined_R, state_node

    def rollout(self, state_node, depth):
        """Random rollout from current state"""
        if state_node.done or depth == self.max_depth:
            return 0

        if not state_node.valid_actions:
            return 0

        action = np.random.choice(state_node.valid_actions)
        observation, reward, done, history, valid_actions = self.env.step(action)

        if done:
            return reward

        next_state = self.build_state(observation, history, valid_actions, done, reward, prev_action=action)
        r = reward + self.discount_factor * self.rollout(next_state, depth + 1)
        return r

    def greedy_action_node(self, state_node, exploration_constant, bonus_constant, if_print=False):
        """Select action using UCB"""
        best_value = -np.inf
        best_children = []
        best_children_prob = []

        for i in range(len(state_node.children)):
            child = state_node.children[i]
            child_prob = state_node.children_probs[i]

            if exploration_constant == 0:
                ucb_value = child.Q
            else:
                # PUCT
                ucb_value = child.Q + exploration_constant * child_prob * np.sqrt(state_node.N) / (child.N + 1)

            if ucb_value == best_value:
                best_children.append(i)
                best_children_prob.append(child_prob)
            elif ucb_value > best_value:
                best_value = ucb_value
                best_children = [i]
                best_children_prob = [child_prob]

        if if_print:
            for c in state_node.children:
                if c.N > 0:
                    print(f"Action: {c.action}, Q: {c.Q:.3f}, N: {c.N}")

        if len(best_children_prob) > 0:
            best_children_prob = np.array(best_children_prob) / np.sum(best_children_prob)
            output_action_index = np.argmax(best_children_prob)
        else:
            output_action_index = np.random.randint(0, len(state_node.children))

        return best_children[output_action_index]