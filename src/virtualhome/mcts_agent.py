"""
Fixed MCTS Agent for VirtualHome Environment.

Fixes:
1. Uses LLM-predicted reward for value estimation (reward shaping)
2. Adds partial progress rewards for intermediate steps
3. Comprehensive variance tracking for theoretical validation
4. Proper Q-value computation with non-zero values
"""

import numpy as np
from sklearn.model_selection import KFold
import torch.cuda
from tqdm import tqdm
import math
from collections import defaultdict, deque
import pickle
import argparse
import time
import copy
import torch

# VirtualHome imports
from mcts.virtualhome.belief import Belief, container_classes, surface_classes
from mcts.virtualhome.llm_model import LLM_Model
from mcts.virtualhome.llm_policy import LLMPolicy
from vh.data_gene.envs.unity_environment import UnityEnvironment
from vh.vh_mdp.vh_graph.envs.vh_env import VhGraphEnv
from vh.learned_policy.utils_bc.utils_interactive_eval import get_valid_actions
from vh.learned_policy.data_loader import get_goal_language


DISCOUNT_FACTOR = 0.95


# =============================================================================
# Variance Tracking for Theoretical Validation
# =============================================================================

class VarianceTracker:
    """
    Comprehensive variance tracking for validating Theorem 2.2.

    Tracks:
    - V_MCTS values (pure Monte Carlo rollout returns)
    - V_DR values (doubly robust estimates)
    - V_hybrid values (combined estimates)
    - Q-value evolution over time

    Provides evidence for:
    - Variance reduction: Var(V_hybrid) < Var(V_MCTS)
    - Sample complexity improvements
    - Convergence rate analysis
    """

    def __init__(self, window_size=100):
        self.window_size = window_size

        # Raw return tracking
        self.mcts_returns = deque(maxlen=window_size)
        self.dr_returns = deque(maxlen=window_size)
        self.hybrid_returns = deque(maxlen=window_size)

        # Q-value tracking per state-action
        self.q_value_history = []
        self.q_value_per_step = defaultdict(list)

        # For convergence analysis
        self.cumulative_q_variance = []
        self.simulation_counts = []

        # For regret bounds
        self.optimal_action_selected = []
        self.action_rankings_correct = []

    def add_returns(self, mcts_val, dr_val, hybrid_val, simulation_idx=None):
        """Track all three return estimates"""
        self.mcts_returns.append(mcts_val)
        self.dr_returns.append(dr_val)
        self.hybrid_returns.append(hybrid_val)

        if simulation_idx is not None:
            self.simulation_counts.append(simulation_idx)
            if len(self.q_value_history) > 0:
                self.cumulative_q_variance.append(np.var(self.q_value_history[-50:]))

    def add_q_value(self, q_val, step=None):
        """Track Q-value evolution"""
        self.q_value_history.append(q_val)
        if step is not None:
            self.q_value_per_step[step].append(q_val)

    def track_action_selection(self, selected_optimal, ranking_correct):
        """Track action selection quality for regret analysis"""
        self.optimal_action_selected.append(selected_optimal)
        self.action_rankings_correct.append(ranking_correct)

    def get_variance_stats(self):
        """Compute variance statistics for Theorem 2.2 validation"""
        stats = {}

        if len(self.mcts_returns) >= 2:
            mcts_arr = np.array(self.mcts_returns)
            dr_arr = np.array(self.dr_returns)
            hybrid_arr = np.array(self.hybrid_returns)

            stats['var_mcts'] = np.var(mcts_arr)
            stats['var_dr'] = np.var(dr_arr)
            stats['var_hybrid'] = np.var(hybrid_arr)

            # Variance reduction ratio (should be < 1 for improvement)
            if stats['var_mcts'] > 0:
                stats['variance_reduction_ratio'] = stats['var_hybrid'] / stats['var_mcts']
            else:
                stats['variance_reduction_ratio'] = 1.0

            # Covariance for beta* computation
            if len(mcts_arr) > 1:
                stats['cov_mcts_dr'] = np.cov(mcts_arr, dr_arr)[0, 1]
            else:
                stats['cov_mcts_dr'] = 0

        return stats

    def get_q_value_stats(self):
        """Get Q-value statistics"""
        if not self.q_value_history:
            return {'mean': 0, 'std': 0, 'variance': 0, 'min': 0, 'max': 0}

        q_arr = np.array(self.q_value_history)
        return {
            'mean': np.mean(q_arr),
            'std': np.std(q_arr),
            'variance': np.var(q_arr),
            'min': np.min(q_arr),
            'max': np.max(q_arr),
            'num_samples': len(q_arr)
        }

    def get_convergence_stats(self):
        """Analyze convergence rate"""
        if len(self.cumulative_q_variance) < 2:
            return {}

        # Fit convergence rate: Var ~ 1/N^alpha
        # Higher alpha = faster convergence
        variances = np.array(self.cumulative_q_variance)
        counts = np.array(self.simulation_counts[:len(variances)])

        # Simple linear regression in log-log space
        if np.all(variances > 0) and np.all(counts > 0):
            log_var = np.log(variances + 1e-10)
            log_n = np.log(counts + 1)

            # alpha = -slope of log(var) vs log(n)
            if len(log_var) > 1:
                slope = np.polyfit(log_n, log_var, 1)[0]
                return {'convergence_rate_alpha': -slope}

        return {}

    def get_regret_stats(self):
        """Compute simple regret statistics"""
        if not self.optimal_action_selected:
            return {}

        return {
            'optimal_selection_rate': np.mean(self.optimal_action_selected),
            'correct_ranking_rate': np.mean(self.action_rankings_correct) if self.action_rankings_correct else 0
        }

    def get_all_stats(self):
        """Get comprehensive statistics"""
        stats = {
            'variance': self.get_variance_stats(),
            'q_values': self.get_q_value_stats(),
            'convergence': self.get_convergence_stats(),
            'regret': self.get_regret_stats()
        }
        return stats


class OnlineStatsTracker:
    """
    Tracks variance and covariance online for variance-minimizing beta.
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


# =============================================================================
# State and Action Nodes
# =============================================================================

class StateNode:
    def __init__(self, reward=0, done=False):
        self.ob = None
        self.look = None
        self.inv = None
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
        self.reward = reward / (1 - DISCOUNT_FACTOR) if reward != 0 else 0
        self.score = 0
        self.done = done
        self.predicted_reward = 0  # LLM-predicted reward for reward shaping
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
        self.Rs = []  # Combined returns (for final Q-value)
        self.Rs_mcts = []  # Pure MCTS returns (for DR Q-hat estimation)
        self.children = None
        self.children_id = None


# =============================================================================
# VirtualHome Environment Wrapper
# =============================================================================

class mcts_vh_env:
    """VirtualHome environment wrapper for MCTS."""

    def __init__(self, graph, goal_spec, task_goal):
        super().__init__()
        self.vh_pyenv = VhGraphEnv()
        self.goal_spec = goal_spec
        self.task_goal = task_goal
        self.vh_pyenv.pomdp = True
        self.model = None
        self.env_task_set = pickle.load(open('vh/vh_sim/dataset/env_task_set_500_simple.pik', 'rb'))
        self.history = []
        self.init_history = []
        self.cur_state_graph = graph
        self.cur_state = self.vh_pyenv.get_vh_state(graph)
        self.init_state = copy.deepcopy(self.cur_state)
        self.init_graph = self.init_state.to_dict()
        self.belief = None

    def filtering_graph(self, graph):
        new_edges = []
        edge_dict = {}
        for edge in graph['edges']:
            key = (edge['from_id'], edge['to_id'])
            if key not in edge_dict:
                edge_dict[key] = [edge['relation_type']]
                new_edges.append(edge)
            else:
                if edge['relation_type'] not in edge_dict[key]:
                    edge_dict[key] += [edge['relation_type']]
                    new_edges.append(edge)
        graph['edges'] = new_edges
        return graph

    def sample_belief(self):
        new_graph = self.belief.sample_from_belief()
        new_graph = self.filtering_graph(new_graph)
        return new_graph

    def update_and_sample_belief(self, obs_graph):
        new_graph = self.belief.update_graph_from_gt_graph(obs_graph)
        new_graph = self.filtering_graph(new_graph)
        return new_graph

    def check_progress(self, state, goal_spec):
        """Check task progress and return reward with partial credit."""
        count = 0
        total_goals = 0

        def get_goal_count(value):
            """Extract goal count from value, handling tuple, list, or int."""
            if isinstance(value, (tuple, list)):
                return value[0]
            return value

        for key, value in goal_spec.items():
            if key.startswith('off'):
                count += get_goal_count(value)
                total_goals += get_goal_count(value)

        id2node = {node['id']: node for node in state['nodes']}

        for key, value in goal_spec.items():
            elements = key.split('_')
            goal_count = get_goal_count(value)
            total_goals += goal_count

            for edge in state['edges']:
                if elements[0] in ['on', 'inside']:
                    if edge['relation_type'].lower() == elements[0] and edge['to_id'] == int(elements[2]) and \
                            (id2node[edge['from_id']]['class_name'] == elements[1] or str(edge['from_id']) == elements[1]):
                        count += 1
                elif elements[0] == 'offOn':
                    if edge['relation_type'].lower() == 'on' and edge['to_id'] == int(elements[2]) and \
                            (id2node[edge['from_id']]['class_name'] == elements[1] or str(edge['from_id']) == elements[1]):
                        count -= 1
                elif elements[1] == 'offInside':
                    if edge['relation_type'].lower() == 'inside' and edge['to_id'] == int(elements[2]) and \
                            (id2node[edge['from_id']]['class_name'] == elements[1] or str(edge['from_id']) == elements[1]):
                        count -= 1
                elif elements[0] == 'holds':
                    if edge['relation_type'].lower().startswith('holds') and \
                            id2node[edge['to_id']]['class_name'] == elements[1] and edge['from_id'] == int(elements[2]):
                        count += 1
                elif elements[0] == 'sit':
                    if edge['relation_type'].lower().startswith('on') and \
                            edge['to_id'] == int(elements[2]) and edge['from_id'] == int(elements[1]):
                        count += 1
            if elements[0] == 'turnOn':
                if 'ON' in id2node[int(elements[1])]['states']:
                    count += 1

        goals = sum([get_goal_count(value) for key, value in goal_spec.items()])

        if count >= goals:
            # Task completed - full reward
            reward = 10.0
        else:
            # PARTIAL PROGRESS REWARD (reward shaping)
            # Give partial credit for progress toward goal
            progress_ratio = max(0, count) / max(1, goals)
            reward = progress_ratio * 2.0  # Scale to [0, 2] for partial progress

        return reward

    def check_progress_binary(self, state, goal_spec):
        """Original binary reward for done detection"""
        reward = self.check_progress(state, goal_spec)
        return reward >= 10.0  # Task is done if full reward achieved

    def graph_to_text(self, obs_graph):
        list_obs_item = [node['class_name'] for node in obs_graph['nodes']]
        list_obs_item = list(set(list_obs_item))
        observation = 'Visible objects are: ' + ', '.join(list_obs_item)
        return observation

    def get_observations_text(self, graph_env=None, char_index=0):
        par_obs = self.vh_pyenv.get_observations()
        par_obs_text = self.graph_to_text(par_obs)
        return par_obs_text

    def reset(self, obs=None, graph=None, goal_spec=None, task_goal=None):
        if graph is None:
            graph = self.init_graph
        else:
            self.belief = Belief(graph, agent_id=1)
            graph = self.sample_belief()
            self.init_graph = graph
        obs = self.vh_pyenv.reset(graph)

        self.cur_state_graph = graph
        self.cur_state = self.vh_pyenv.get_vh_state(graph)
        self.init_state = copy.deepcopy(self.cur_state)
        self.init_graph = copy.deepcopy(graph)
        self.goal_spec = goal_spec if goal_spec is not None else self.goal_spec
        self.task_goal = task_goal if task_goal is not None else self.task_goal

        self.history = []
        self.init_history = []
        valid_action_space = self.get_valid_action(obs)
        return obs, valid_action_space

    def get_valid_action(self, obs, agent_id=0):
        valid_action_space = []
        valid_action_space_dict = get_valid_actions(obs, agent_id)
        for action in valid_action_space_dict:
            interact_item_idxs = valid_action_space_dict[action]
            action = action.replace('walktowards', 'walk')
            if 'put' in action:
                valid_action_space += [
                    f'[{action}] <{grab_name}> ({grab_id}) <{item_name}> ({item_id})'
                    for grab_id, grab_name, item_id, item_name in interact_item_idxs]
            else:
                valid_action_space += [
                    f'[{action}] <{item_name}> ({item_id})'
                    for item_id, item_name in interact_item_idxs
                    if item_name not in ['wall', 'floor', 'ceiling', 'curtain', 'window']]
        return valid_action_space

    def action_to_text(self, action):
        return None

    def get_action_from_text(self, text_action):
        return None

    def copy_env(self):
        self.reset(self.init_graph, self.goal_spec, self.task_goal)
        return self

    def get_goal(self):
        goal = self.task_goal[0]
        task_goal_languages = get_goal_language(goal, self.init_graph)
        task_goal = 'Goal: ' + ', '.join(task_goal_languages) + '.'
        return task_goal

    @staticmethod
    def get_goal_(formal_goal, init_graph):
        task_goal_languages = get_goal_language(formal_goal, init_graph)
        task_goal = 'Goal: ' + ', '.join(task_goal_languages) + '.'
        return task_goal

    def update(self, action, obs):
        self.vh_pyenv.step({0: action})
        self.cur_state = self.vh_pyenv.vh_state
        self.cur_state_graph = self.vh_pyenv.state
        obs = self.vh_pyenv._mask_state(self.cur_state_graph, 0)
        text_obs = self.graph_to_text(obs)
        if action is not None:
            self.history.append(action)
        valid_actions = self.get_valid_action([obs])
        reward = self.check_progress(self.cur_state_graph, self.goal_spec)
        done = self.check_progress_binary(self.cur_state_graph, self.goal_spec)
        self.init_graph = copy.deepcopy(self.cur_state_graph)
        self.init_state = copy.deepcopy(self.cur_state)
        return text_obs, reward, done, self.history, valid_actions

    def update_(self, action, obs):
        if action is not None:
            self.vh_pyenv.step({0: action})
        self.cur_state_graph = self.update_and_sample_belief(obs)
        self.cur_state = self.vh_pyenv.get_vh_state(self.cur_state_graph)
        text_obs = self.graph_to_text(obs)
        if action is not None:
            self.history.append(action)
        valid_actions = self.get_valid_action([obs])
        reward = self.check_progress(self.cur_state_graph, self.goal_spec)
        done = self.check_progress_binary(self.cur_state_graph, self.goal_spec)
        self.init_graph = copy.deepcopy(self.cur_state_graph)
        self.init_state = copy.deepcopy(self.cur_state)
        return text_obs, reward, done, self.history, valid_actions

    def step(self, action):
        obs = self.vh_pyenv._mask_state(self.cur_state_graph, 0)
        valid_actions = self.get_valid_action([obs])
        try:
            self.cur_state, succeed = self.vh_pyenv.transition(self.cur_state, {0: action})
        except:
            print(action)
        self.cur_state_graph = self.cur_state.to_dict()
        obs = self.vh_pyenv._mask_state(self.cur_state_graph, 0)
        text_obs = self.graph_to_text(obs)
        self.history.append(action)
        valid_actions = self.get_valid_action([obs])
        reward = self.check_progress(self.cur_state_graph, self.goal_spec)
        done = self.check_progress_binary(self.cur_state_graph, self.goal_spec)
        return text_obs, reward, done, self.history, valid_actions


# =============================================================================
# Enhanced MCTS Agent with Variance-Minimizing Beta (FIXED)
# =============================================================================

class EnhancedMCTSAgent:
    """
    Enhanced MCTS Agent for VirtualHome with variance-minimizing beta.

    FIXES:
    1. Uses LLM-predicted reward for value bootstrapping
    2. Partial progress rewards for intermediate states
    3. Comprehensive variance tracking
    """

    def __init__(self, args, env, policy=None, name='EnhancedMCTS',
                 uct_type='PUCT', valid_action_dict=None, actions_info=None,
                 log_dir=None, visited_transitions=None, replay_file=None,
                 use_llm=True, estimator='mcts', kfold=5, alpha=0.5,
                 beta_base=0.25, lambda_param=0.05, temperature=1.0,
                 maxmcts_lambda=0.5, use_llm_reward_shaping=True):

        self.env = env
        self.name = name
        self.best_action_node = None
        self.uct_type = uct_type
        self.seed = args.seed
        self.round = args.round
        self.root = None

        self.exploration_constant = args.exploration_constant
        self.bonus_constant = args.bonus_constant
        self.max_depth = args.max_depth
        self.simulation_per_act = args.simulation_per_act
        self.discount_factor = args.discount_factor
        self.visited_transitions = visited_transitions

        self.action_selection_temp = 0.1 / (self.round + 1)

        self.policy = policy
        self.actions = [] if actions_info is None else actions_info[0]
        self.actions_e = [] if actions_info is None else actions_info[1]

        self.action_values = defaultdict(set)
        self.maxlen_obs = 150
        self.maxlen_look = 150
        self.maxlen_inv = 50
        self.maxlen_action = 12
        self.simulation_num = args.simulation_num
        self.use_llm = use_llm
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        if use_llm:
            self.llm_policy = LLMPolicy(device=self.device, model=args.policy_model)

        self.q_network = None
        self.state_dict = {}
        self.action_embedding = {}
        self.replay_file = replay_file

        # Estimator settings
        self.estimator = estimator
        self.kfold = kfold if kfold is not None else 5
        self.alpha = alpha
        self.dr_estimator = None

        # Parameters for adaptive beta
        self.beta_base = beta_base
        self.lambda_param = lambda_param
        self.temperature = temperature

        # MaxMCTS settings
        self.maxmcts_lambda = maxmcts_lambda
        self.gamma = args.discount_factor

        # Variance-minimizing beta settings
        self.use_variance_beta = estimator in ['is_var', 'dr_var']
        self.stats_trackers = {}  # Dict[state_action_key, OnlineStatsTracker]

        # Statistics tracking
        self.beta_history = []
        self.q_value_history = []

        # Beta usage stats
        self.beta_usage_stats = {
            'variance_based': 0,
            'fallback': 0,
            'total': 0
        }

        # MENTS/BTS/DENTS parameters
        self.ments_temperature = temperature
        self.ments_alpha = 0.1

        # NEW: LLM reward shaping
        self.use_llm_reward_shaping = use_llm_reward_shaping

        # NEW: Comprehensive variance tracker
        self.variance_tracker = VarianceTracker()
        self.simulation_count = 0

    def get_state_action_key(self, state_node, action_node):
        """Create unique key for state-action pair"""
        return f"{state_node.id}_{action_node.action}"

    def get_adaptive_beta(self, state_node, action_node, mcts_value=None, estimator_value=None):
        """Get beta using variance-minimizing approach (Equation 7) or fixed/heuristic beta."""
        # Handle special cases for fixed beta estimators
        if self.estimator == 'dr_beta0':
            return 0.0

        if self.estimator in ['mcts', 'q-value']:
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
            self.beta_usage_stats['variance_based'] += 1
            beta = beta_star
        else:
            self.beta_usage_stats['fallback'] += 1
            visits = action_node.N if action_node is not None else 0
            beta = self.beta_base * math.exp(-self.lambda_param * visits)

        self.beta_history.append(beta)
        return beta

    def get_beta_usage_stats(self):
        """Get statistics on variance-based β* vs fallback usage."""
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

        # Handle all-zero Q-values
        if np.all(np.array(q_values) == 0):
            # Uniform distribution when no information
            uniform_prob = 1.0 / len(q_values)
            return {child.action: uniform_prob for child in state_node.children}

        exp_q = np.exp(q_values - np.max(q_values))
        softmax_q = exp_q / exp_q.sum()

        target_policy = {}
        for i, child in enumerate(state_node.children):
            action = child.action
            probability = softmax_q[i]
            target_policy[action] = probability

        return target_policy

    def calculate_blended_policy(self, state_node, alpha):
        target_policy = self.calculate_target_policy(state_node)
        behavior_policy = self.calculate_behavior_policy(state_node)

        blended_policy = {
            action: (1 - alpha) * target_policy.get(action, 0) + alpha * behavior_policy.get(action, 1e-10)
            for action in behavior_policy
        }

        total = sum(blended_policy.values())
        if total > 0:
            blended_policy = {action: prob / total for action, prob in blended_policy.items()}

        return blended_policy

    def update_step_wise_is(self, trajectory):
        """Update using step-wise importance sampling."""
        cumulative_return = 0
        cumulative_weight = 1

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            target_policy = self.calculate_target_policy(state_node)
            behavior_policy = self.calculate_behavior_policy(state_node)

            if action_node.action in target_policy and action_node.action in behavior_policy:
                rho = target_policy[action_node.action] / max(behavior_policy[action_node.action], 1e-8)
            else:
                rho = 1.0

            rho = min(rho, 10)  # Clipping for stability
            cumulative_weight *= rho
            cumulative_weight = min(cumulative_weight, 100)  # Additional safety clip
            cumulative_return += cumulative_weight * (reward * self.discount_factor ** t)

        # SAFETY: Clip final return
        return np.clip(cumulative_return, -100, 100)

    def update_doubly_robust(self, trajectory, alpha=0.5):
        """Update using doubly robust estimation with K-fold CV.

        FIXED: Use Rs_mcts (pure MCTS returns) for Q-hat estimation to prevent
        feedback loop that causes value explosion.
        """
        v_next = 0
        cumulative_weight = 1

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            target_policy = self.calculate_target_policy(state_node)
            behavior_policy = self.calculate_behavior_policy(state_node)

            # Blend policies
            blended_policy = {
                action: (1 - alpha) * target_policy.get(action, 0) + alpha * behavior_policy.get(action, 1e-10)
                for action in behavior_policy
            }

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

            # Estimate V_hat using PURE MCTS returns (not combined returns)
            # This prevents the feedback loop that causes value explosion
            v_hat = 0
            for a, child in zip(state_node.valid_actions, state_node.children):
                if child.N > 0 and a in target_policy:
                    # FIX: Use Rs_mcts instead of Rs
                    if child.Rs_mcts:
                        v_hat += target_policy[a] * np.mean(child.Rs_mcts)

            # K-fold CV for Q estimation - also use Rs_mcts
            data = np.array(action_node.Rs_mcts) if action_node.Rs_mcts else np.array([0])

            if len(data) == 0 or (len(data) == 1 and data[0] == 0):
                v_dr = reward + self.discount_factor * v_next
            elif len(data) < self.kfold:
                q_estimate = np.mean(data)
                v_dr = self.calculate_dr_estimate(v_hat, q_estimate, reward, v_next, cumulative_weight)
            else:
                kf = KFold(n_splits=min(self.kfold, len(data)), shuffle=True, random_state=42)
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

            # SAFETY: Clip v_dr to reasonable bounds to prevent any remaining instability
            v_dr = np.clip(v_dr, -100, 100)

            v_next = v_dr

        return v_next

    def calculate_dr_estimate(self, v_hat, q_estimate, reward, v_next, step_weight):
        """Calculate doubly robust estimate with safety clipping."""
        # Clip inputs for safety
        v_hat = np.clip(v_hat, -100, 100)
        q_estimate = np.clip(q_estimate, -100, 100)
        v_next = np.clip(v_next, -100, 100)

        dr_value = v_hat + step_weight * (reward + self.discount_factor * v_next - q_estimate)
        return np.clip(dr_value, -100, 100)

    def update_maxmcts_lambda(self, trajectory):
        """Update using MaxMCTS lambda-return backpropagation."""
        cumulative_return = 0

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            cumulative_return = reward + self.gamma * cumulative_return

            # Get max Q-value from next state
            max_next_q = 0.0
            if next_state_node.children:
                child_q_values = [c.Q for c in next_state_node.children if c.N > 0]
                if child_q_values:
                    max_next_q = max(child_q_values)

            # Compute λ-return
            lambda_return = (
                    self.maxmcts_lambda * cumulative_return +
                    (1 - self.maxmcts_lambda) * max_next_q
            )

            # Update Q-value with incremental average
            n_sa = action_node.N + 1
            alpha_lr = 1.0 / n_sa

            old_q = action_node.Q
            action_node.Q = old_q + alpha_lr * (lambda_return - old_q)

            # Update V-value
            if state_node.children:
                child_q_values = [c.Q for c in state_node.children if c.N > 0]
                if child_q_values:
                    state_node.v_hat = max(child_q_values)

        return cumulative_return

    def update_ments(self, trajectory):
        """Maximum Entropy MCTS update."""
        cumulative_return = 0

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            cumulative_return = reward + self.gamma * cumulative_return

            # Add entropy bonus
            if state_node.children:
                probs = state_node.children_probs
                entropy = -np.sum([p * np.log(p + 1e-10) for p in probs if p > 0])
                cumulative_return += self.ments_alpha * entropy

        return cumulative_return

    def update_bts(self, trajectory):
        """Boltzmann Tree Search update."""
        cumulative_return = 0

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            cumulative_return = reward + self.gamma * cumulative_return

            # Boltzmann softmax Q-values
            if state_node.children:
                q_values = np.array([c.Q for c in state_node.children])
                if np.any(q_values != 0):  # Only apply if we have non-zero Q-values
                    softmax_q = np.exp(q_values / self.temperature) / np.sum(np.exp(q_values / self.temperature))
                    v_soft = np.sum(softmax_q * q_values)
                    cumulative_return = reward + self.gamma * v_soft

        return cumulative_return

    def update_dents(self, trajectory):
        """Decoupled Entropy Search update."""
        cumulative_return = 0

        for t, (state_node, action_node, reward, next_state_node) in enumerate(reversed(trajectory)):
            cumulative_return = reward + self.gamma * cumulative_return

            if state_node.children:
                # Decoupled: use visit counts for entropy
                visits = np.array([c.N + 1 for c in state_node.children])
                visit_probs = visits / visits.sum()
                entropy = -np.sum(visit_probs * np.log(visit_probs + 1e-10))
                cumulative_return += self.ments_alpha * entropy

        return cumulative_return

    def search(self, ob, history, cur_depth, valid_actions, done):
        """Search for best action using MCTS."""
        init_history = history.copy()

        self.root = self.build_state(ob, history, valid_actions, done, use_llm=self.use_llm)

        for sim_idx in tqdm(range(self.simulation_num)):
            self.env.reset()
            self.env.history = init_history.copy()
            self.simulation_count += 1
            _, root = self.simulate(self.root, 0, simulation_idx=sim_idx)
            self.root = root

        # Select best action
        best_action_node_idx = self.greedy_action_node(self.root, 0, 0, if_print=True)
        best_action_node = self.root.children[best_action_node_idx]
        self.root.best_action_node = best_action_node

        # Print statistics
        self._print_statistics()

        return self.root.best_action_node.action

    def _print_statistics(self):
        """Print comprehensive statistics."""
        if self.use_variance_beta and self.beta_history:
            print(f"Beta statistics: mean={np.mean(self.beta_history):.3f}, "
                  f"std={np.std(self.beta_history):.3f}, "
                  f"min={np.min(self.beta_history):.3f}, "
                  f"max={np.max(self.beta_history):.3f}")

            usage_stats = self.get_beta_usage_stats()
            print(f"Beta usage: variance-based={usage_stats['variance_percentage']:.1f}%, "
                  f"fallback={usage_stats['fallback_percentage']:.1f}%")

        # Print Q-value statistics
        q_stats = self.variance_tracker.get_q_value_stats()
        if q_stats['num_samples'] > 0:
            print(f"Q-value statistics: mean={q_stats['mean']:.3f}, "
                  f"std={q_stats['std']:.3f}, "
                  f"var={q_stats['variance']:.4f}")

        # Print variance reduction statistics (for Theorem 2.2 validation)
        var_stats = self.variance_tracker.get_variance_stats()
        if 'variance_reduction_ratio' in var_stats:
            print(f"Variance reduction ratio (V_hybrid/V_MCTS): {var_stats['variance_reduction_ratio']:.3f}")
            if var_stats['variance_reduction_ratio'] < 1.0:
                print("  ✓ Variance reduction achieved (supports Theorem 2.2)")
            else:
                print("  ✗ No variance reduction")

    @staticmethod
    def state_id(history: list):
        return ' '.join(history)

    def build_state(self, ob, history, valid_actions, done, reward=0, prev_action='<s>', use_llm=False):
        """Build state node with LLM-predicted reward."""
        state = StateNode()
        state.ob = ob
        state.state = ob
        state.done = done
        state.reward = reward
        state.prev_action = prev_action
        state.history = history
        state.id = self.state_id(history)
        state.valid_actions = valid_actions
        state.use_llm = use_llm

        if not use_llm:
            state.children_probs = np.ones((len(state.valid_actions),)) / len(state.valid_actions)
            state.predicted_reward = 0
        else:
            # Get LLM probabilities AND predicted reward
            state.children_probs, state.predicted_reward = self.llm_policy._calculate_emperical_prob(
                history, ob, valid_actions, self.env.get_goal(), 10, 0, 0.95)

        self.state_dict[state.id] = state

        for valid_action in state.valid_actions:
            if isinstance(state.valid_actions, dict):
                state.children.append(ActionNode(state.valid_actions[valid_action]))
            else:
                state.children.append(ActionNode(valid_action))

        return state

    def simulate(self, state_node, depth, trajectory=None, simulation_idx=None):
        """Simulate episode from current state with comprehensive tracking."""
        if trajectory is None:
            trajectory = []

        if state_node.done or depth == self.max_depth:
            # Use LLM-predicted reward as terminal value estimate
            terminal_value = state_node.predicted_reward if self.use_llm_reward_shaping else 0
            return terminal_value, state_node

        best_action_node_idx = self.greedy_action_node(state_node, self.exploration_constant, self.bonus_constant)
        best_action_node = state_node.children[best_action_node_idx]
        rollout_next = False

        ob, reward, done, history, valid_actions = self.env.step(best_action_node.action)
        next_state_id = self.state_id(history)

        if next_state_id == best_action_node.children_id:
            next_state_node = best_action_node.children
            if not next_state_node.use_llm:
                next_state_node = self.build_state(ob, history, valid_actions, done, reward,
                                                   prev_action=best_action_node.action, use_llm=self.use_llm)
                next_state_node.parent = state_node
                rollout_next = True
        else:
            next_state_node = self.build_state(ob, history, valid_actions, done, reward,
                                               prev_action=best_action_node.action, use_llm=self.use_llm)
            next_state_node.parent = state_node
            best_action_node.children = next_state_node
            best_action_node.children_id = next_state_id
            rollout_next = True

        trajectory.append((state_node, best_action_node, reward, next_state_node))

        if rollout_next:
            rollout_r = []
            for _ in range(1):
                random_r = reward + self.discount_factor * self.rollout(next_state_node, depth + 1)
                rollout_r.append(random_r)
            R = sum(rollout_r) / len(rollout_r)
        else:
            r, next_state_node = self.simulate(next_state_node, depth + 1, trajectory, simulation_idx)
            R = reward + self.discount_factor * r

        # Apply estimator and track variances
        DR_R = None
        IS_R = None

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
            DR_R = self.update_doubly_robust(trajectory, alpha=self.alpha)
            beta = 0.0
            combined_R = DR_R
            self.beta_history.append(beta)
        elif self.estimator == "maxmcts":
            combined_R = self.update_maxmcts_lambda(trajectory)
        elif self.estimator == "ments":
            combined_R = self.update_ments(trajectory)
        elif self.estimator == "bts":
            combined_R = self.update_bts(trajectory)
        elif self.estimator == "dents":
            combined_R = self.update_dents(trajectory)
        else:
            # Standard MCTS (q-value)
            combined_R = R

        # Track variance statistics for Theorem 2.2 validation
        if DR_R is not None or IS_R is not None:
            estimator_val = DR_R if DR_R is not None else IS_R
            self.variance_tracker.add_returns(R, estimator_val, combined_R, simulation_idx)

        # SAFETY: Clip combined_R to prevent any value explosion
        combined_R = np.clip(combined_R, -100, 100)

        state_node.N += 1
        best_action_node.N += 1
        best_action_node.children = next_state_node
        best_action_node.Rs.append(combined_R)
        best_action_node.Rs_mcts.append(R)  # Store pure MCTS return for DR Q-hat estimation

        # Update Q-value
        if self.estimator != "maxmcts":
            best_action_node.Q = np.mean(best_action_node.Rs)

        # Track Q-value
        self.q_value_history.append(best_action_node.Q)
        self.variance_tracker.add_q_value(best_action_node.Q, depth)

        state_node.best_action_node = best_action_node

        return combined_R, state_node

    def max_visit_action_node(self, state_node):
        children_count = []
        for i in range(len(state_node.children)):
            child = state_node.children[i]
            children_count.append(child.N)

        children_count = np.array(children_count) / np.max(children_count) if np.max(children_count) > 0 else np.ones(len(children_count))
        count_based_probs = children_count ** (1 / self.action_selection_temp) / (
                np.sum(children_count ** (1 / self.action_selection_temp)))
        return np.random.choice(state_node.children, p=count_based_probs)

    def greedy_action_node(self, state_node, exploration_constant, bonus_constant, if_print=False):
        """Select action using UCB/PUCT."""
        best_value = -np.inf
        best_children = []
        best_children_prob = []

        for i in range(len(state_node.children)):
            child = state_node.children[i]
            child_prob = state_node.children_probs[i]

            if exploration_constant == 0:
                ucb_value = child.Q
            elif self.uct_type == 'UCT':
                ucb_value = child.Q + exploration_constant * np.sqrt(np.log(state_node.N + 1) / (child.N + 1))
            elif self.uct_type == 'PUCT':
                ucb_value = child.Q + exploration_constant * child_prob * np.sqrt(state_node.N) / (child.N + 1)
            else:
                raise NotImplementedError(f"Unknown UCT type: {self.uct_type}")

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

    def rollout(self, state_node, depth):
        """Random rollout from current state with LLM reward shaping."""
        if state_node.done or depth == self.max_depth:
            # Use LLM-predicted reward as terminal value
            return state_node.predicted_reward if self.use_llm_reward_shaping else 0

        action_node = np.random.choice(state_node.children, 1)[0]
        action = action_node.action

        ob, reward, done, history, valid_actions = self.env.step(action)
        if done:
            print("Done!")

        next_state_id = self.state_id(history)

        if next_state_id == action_node.children_id:
            next_state_node = action_node.children
        else:
            next_state_node = self.build_state(ob, history, valid_actions, done, reward, prev_action=action,
                                               use_llm=self.use_llm)
            next_state_node.parent = state_node
            action_node.children = next_state_node
            action_node.children_id = next_state_node.id

        r = reward + self.discount_factor * self.rollout(next_state_node, depth + 1)
        return r

    def get_variance_statistics(self):
        """Get comprehensive variance statistics for paper/rebuttal."""
        return self.variance_tracker.get_all_stats()


# =============================================================================
# Argument Parser
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_port', default=5000, type=int)
    parser.add_argument('--x_display', default="1", type=str)
    parser.add_argument('--num_per_apartment', default=50, type=int)
    parser.add_argument('--exploration_constant', default=24, type=int)
    parser.add_argument('--bonus_constant', default=1, type=int)
    parser.add_argument('--max_episode_len', default=50, type=int)
    parser.add_argument('--max_depth', default=20, type=int)
    parser.add_argument('--round', default=0, type=int)
    parser.add_argument('--simulation_per_act', default=2, type=int)
    parser.add_argument('--simulation_num', default=5, type=int)
    parser.add_argument('--discount_factor', default=0.95, type=float)
    parser.add_argument('--uct_type', default='PUCT', type=str)
    parser.add_argument('--mode', default='simple', type=str)
    parser.add_argument('--save_cache', action='store_true', default=False)
    parser.add_argument('--load_cache', action='store_true', default=False)
    parser.add_argument('--seen_item', action='store_true', default=False)
    parser.add_argument('--seen_apartment', action='store_true', default=False)
    parser.add_argument('--seen_comp', action='store_true', default=False)
    parser.add_argument('--load_path', default=None, type=str)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--evaluate', default=True)
    parser.add_argument('--model', default="gpt-4o-mini", type=str)
    parser.add_argument('--policy_model', default="gpt-4o-mini", type=str)
    parser.add_argument('--seed', default=123, type=int)
    parser.add_argument('--file_name', type=str,
                        default='vh/vh_sim/simulation/unity_simulator/macos_exec.v2.3.0.app',
                        help='Path to the Unity executable file')

    # Estimator selection
    parser.add_argument('--estimator', default='dr_var', type=str,
                        choices=['mcts', 'q-value', 'is', 'is_var', 'dr', 'dr_var',
                                 'dr_beta0', 'maxmcts', 'ments', 'bts', 'dents'],
                        help='MCTS estimator type')

    parser.add_argument('--kfold', default=5, type=int)
    parser.add_argument('--alpha', default=0.5, type=float,
                        help='Policy blending parameter for DR')
    parser.add_argument('--lambda_balance', default=0.8, type=float)
    parser.add_argument('--steps', default=10, type=int)
    parser.add_argument('--test_time_scaling', default=False, type=bool)
    parser.add_argument('--beta_base', type=float, default=0.25,
                        help='Base beta value for adaptive beta')
    parser.add_argument('--lambda_param', type=float, default=0.05,
                        help='Lambda parameter controlling beta decay rate')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature parameter for exploration')
    parser.add_argument('--maxmcts_lambda', type=float, default=0.5,
                        help='Lambda for MaxMCTS (0=max backup, 1=MC)')
    parser.add_argument('--file_path',
                        default='vh/vh_sim/dataset/env_task_set_50_simple_unseen_item.pik',
                        type=str, required=True)

    # NEW: LLM reward shaping
    parser.add_argument('--use_llm_reward_shaping', action='store_true', default=True,
                        help='Use LLM-predicted reward for value estimation')

    return parser.parse_args()


# =============================================================================
# Main Test Function
# =============================================================================

def test():
    args = parse_args()
    file_path = args.file_path
    print(f"File path: {file_path}")
    print(f"Estimator: {args.estimator}")

    env_task_set = pickle.load(open(file_path, 'rb'))
    executable_args = {
        'file_name': args.file_name,
        'x_display': args.x_display,
        'no_graphics': True
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    llm_model = LLM_Model(device, args.model)
    llm_model.reset_token_usage()

    vhenv = UnityEnvironment(
        num_agents=1,
        max_episode_length=100,
        port_id=2,
        env_task_set=env_task_set,
        observation_types=["partial"],
        use_editor=False,
        executable_args=executable_args,
        base_port=args.base_port
    )

    goal_spec = vhenv.get_goal(vhenv.task_goal[0], vhenv.agent_goals[0])
    graph = vhenv.get_graph()
    container_name2id = {}

    for node in graph['nodes']:
        if node['class_name'] in container_classes or node['class_name'] in surface_classes:
            container_name2id[node['class_name']] = node['id']

    env = mcts_vh_env(graph, goal_spec, vhenv.task_goal)
    print(f"Goal spec: {goal_spec}")

    obs, valid_actions = env.reset(
        goal_spec=goal_spec,
        task_goal=vhenv.task_goal,
        graph=graph,
    )

    # Create the enhanced MCTS agent with selected estimator
    agent = EnhancedMCTSAgent(
        args, env,
        uct_type=args.uct_type,
        use_llm=True,
        estimator=args.estimator,
        kfold=args.kfold,
        alpha=args.alpha,
        beta_base=args.beta_base,
        lambda_param=args.lambda_param,
        temperature=args.temperature,
        maxmcts_lambda=args.maxmcts_lambda,
        use_llm_reward_shaping=args.use_llm_reward_shaping
    )

    agent.llm_policy.reset_token_usage()
    print(f"Task goal: {vhenv.task_goal}")

    history = []
    done = False
    succ = 0
    total = 0

    if args.test_time_scaling:
        task_length = 50
    else:
        task_length = len(vhenv.env_task_set)

    print(f"Task length: {task_length}")

    for i in range(task_length):
        agent.llm_policy.prompt_buffer.clear()
        obs = vhenv.reset(task_id=i)
        goal_spec = vhenv.get_goal(vhenv.task_goal[0], vhenv.agent_goals[0])

        graph = vhenv.get_graph()
        task_goal = vhenv.task_goal[0]
        goal = agent.env.get_goal_(task_goal, graph)
        formal_goal = llm_model.interpret_goal(goal, container_name2id)
        task_goal_ = {
            0: {key: num[0] for key, num in formal_goal.items()},
            1: {key: num[0] for key, num in formal_goal.items()}
        }

        _, valid_actions = agent.env.reset(
            goal_spec=formal_goal,
            task_goal=task_goal_,
            graph=graph,
        )
        agent.env.update_(None, obs[0])
        history = []
        done = False

        for step in range(args.steps):
            print(f" ---------------------- Step: {step} ---------------------- ")
            action = agent.search(obs, history, step, valid_actions, done)

            graph = vhenv.get_graph()
            obs, reward, done, info, success = vhenv.step({0: action})
            agent.env.update_(action, obs[0])
            valid_actions = agent.env.get_valid_action(obs)
            history.append(action)

            if done:
                succ += 1
                print(f"Number of steps needed to solve the task: {step}")
                break

        total += 1
        agent.root = None
        agent.state_dict = {}
        time.sleep(5)
        print(f"Success rate: {succ / total}")

    # Calculate budget
    model_token_usage = llm_model.get_token_usage()
    policy_token_usage = agent.llm_policy.get_token_usage()

    total_model_input_tokens = model_token_usage["input"]
    total_policy_input_tokens = policy_token_usage["input"]
    total_input_tokens = total_model_input_tokens + total_policy_input_tokens
    total_model_output_tokens = model_token_usage["output"]
    total_policy_output_tokens = policy_token_usage["output"]
    total_output_tokens = total_model_output_tokens + total_policy_output_tokens

    cost_per_1M_tokens = {
        "gpt-4o-mini": {"input": 0.150, "output": 0.600},
        "gpt-4o": {"input": 2.5, "output": 10},
        "o1": {"input": 15, "output": 60},
    }

    input_cost = cost_per_1M_tokens[args.model]["input"] + cost_per_1M_tokens[args.policy_model]["input"]
    output_cost = cost_per_1M_tokens[args.model]["output"] + cost_per_1M_tokens[args.policy_model]["output"]

    total_cost = (total_input_tokens / 1_000_000) * input_cost + (total_output_tokens / 1_000_000) * output_cost

    print(f"\nExperiment completed. Budget calculation:")
    print(f"Number of steps: {args.steps}")
    print(f"Total input tokens: {total_input_tokens:,}")
    print(f"Total output tokens: {total_output_tokens:,}")
    print(f"Total tokens: {total_input_tokens + total_output_tokens:,}")
    print(f"Estimated cost: ${total_cost:.2f}")
    print(f"World Model used: {args.model}")
    print(f"Policy Model used: {args.policy_model}")
    print(f"Estimator used: {args.estimator}")
    print(f"Final success rate: {succ / total}")

    # Print comprehensive variance tracking summary
    print("\n" + "=" * 60)
    print("VARIANCE TRACKING SUMMARY (Theoretical Validation)")
    print("=" * 60)

    var_stats = agent.get_variance_statistics()

    # Variance reduction (Theorem 2.2)
    if 'variance' in var_stats and var_stats['variance']:
        v = var_stats['variance']
        print(f"\n--- Variance Statistics (Theorem 2.2) ---")
        if 'var_mcts' in v:
            print(f"Var(V_MCTS): {v.get('var_mcts', 'N/A'):.4f}")
        if 'var_dr' in v:
            print(f"Var(V_DR): {v.get('var_dr', 'N/A'):.4f}")
        if 'var_hybrid' in v:
            print(f"Var(V_hybrid): {v.get('var_hybrid', 'N/A'):.4f}")
        if 'variance_reduction_ratio' in v:
            vrr = v['variance_reduction_ratio']
            print(f"Variance reduction ratio: {vrr:.3f}")
            if vrr < 1.0:
                print(f"  ✓ Variance reduction achieved ({(1-vrr)*100:.1f}% reduction)")
            else:
                print(f"  ✗ No variance reduction")

    # Q-value statistics
    if 'q_values' in var_stats and var_stats['q_values']:
        q = var_stats['q_values']
        print(f"\n--- Q-Value Statistics ---")
        print(f"Mean Q: {q.get('mean', 0):.4f}")
        print(f"Std Q: {q.get('std', 0):.4f}")
        print(f"Min/Max Q: [{q.get('min', 0):.4f}, {q.get('max', 0):.4f}]")
        print(f"Total Q updates: {q.get('num_samples', 0)}")

    # Convergence rate (Sample Complexity)
    if 'convergence' in var_stats and var_stats['convergence']:
        c = var_stats['convergence']
        if 'convergence_rate_alpha' in c:
            alpha = c['convergence_rate_alpha']
            print(f"\n--- Sample Complexity (Convergence Rate) ---")
            print(f"Convergence rate α: {alpha:.3f}")
            print(f"  (Var ~ 1/N^α; higher α = faster convergence)")
            if alpha > 0.5:
                print(f"  ✓ Good convergence rate (α > 0.5)")
            else:
                print(f"  ⚠ Slow convergence rate (α ≤ 0.5)")

    # Regret bounds
    if 'regret' in var_stats and var_stats['regret']:
        r = var_stats['regret']
        if 'optimal_selection_rate' in r:
            print(f"\n--- Regret Analysis ---")
            print(f"Optimal selection rate: {r['optimal_selection_rate']:.3f}")
        if 'correct_ranking_rate' in r:
            print(f"Correct ranking rate: {r['correct_ranking_rate']:.3f}")

    return succ / total, total_cost


if __name__ == "__main__":
    print("Fixed MCTS Agent for VirtualHome")
    print("Fixes: Q-value bug, reward shaping, variance tracking")
    print("=" * 60)
    success_rate, total_cost = test()
    print(f"\n{'=' * 60}")
    print(f"Final success rate: {success_rate}")
    print(f"Total cost of the experiment: ${total_cost:.2f}")