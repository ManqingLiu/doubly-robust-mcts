#!/usr/bin/env python3

# Suppress TensorFlow warnings
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=info, 2=warning, 3=error

import argparse
import time
import torch
import numpy as np
import json
from typing import Dict, List, Tuple

from gsm8k_env import GSM8KEnvironment, GSM8KMCTS
from mmlu_env import MMLUEnvironment, MMLUMCTS
from reasoning_mcts_agent import EnhancedReasoningMCTSAgent, RStarMathAgent  # Use the enhanced agent
from reasoning_llm_policy import ReasoningLLMPolicy

# Import new algorithms
from ments_bts_dents import MENTS, BTS, DENTS
from gsm8k_game_adapter import BoltzmannAgent


def parse_args():
    parser = argparse.ArgumentParser()

    # Experiment settings
    parser.add_argument('--task', default='gsm8k', choices=['gsm8k', 'mmlu'],
                        help='Task to evaluate on')
    parser.add_argument('--num_problems', default=100, type=int,
                        help='Number of problems to evaluate')
    parser.add_argument('--max_steps', default=10, type=int,
                        help='Maximum reasoning steps per problem')

    # MCTS settings
    parser.add_argument('--simulation_num', default=10, type=int,
                        help='Number of MCTS simulations')
    parser.add_argument('--exploration_constant', default=2.0, type=float)
    parser.add_argument('--max_depth', default=10, type=int)
    parser.add_argument('--simulation_per_act', default=1, type=int)
    parser.add_argument('--discount_factor', default=0.95, type=float)

    # Model settings
    parser.add_argument('--model', default="gpt-4o-mini", type=str,
                        help='World model')
    parser.add_argument('--policy_model', default="gpt-4o", type=str,
                        help='Policy model')

    # Estimator settings - UPDATED with new options
    parser.add_argument('--estimators', nargs='+',
                        default=['mcts', 'is', 'dr', 'dr_var'],
                        choices=['mcts', 'is', 'is_var', 'dr', 'dr_var', 'dr_beta0',
                                 'maxmcts_lambda05', 'rstar_math', 'ments', 'bts', 'dents'],
                        help='Estimators to compare. Options:\n'
                             '  mcts: Standard MCTS (β=1)\n'
                             '  is: Importance Sampling with heuristic beta\n'
                             '  is_var: IS with variance-minimizing beta (β*)\n'
                             '  dr: Doubly Robust with heuristic beta\n'
                             '  dr_var: DR with variance-minimizing beta (MCTS-DR-beta-star)\n'
                             '  dr_beta0: DR with fixed β=0 (MCTS-DR-beta0)\n'
                             '  maxmcts_lambda05: MaxMCTS with λ=0.5\n'
                             '  rstar_math: rStar-Math (Guan et al., 2025)\n'
                             '  ments, bts, dents: Boltzmann exploration algorithms')
    parser.add_argument('--kfold', default=2, type=int)
    parser.add_argument('--alpha', default=0, type=float)
    parser.add_argument('--beta_base', default=0.25, type=float,
                        help='Base beta for heuristic or fallback for variance-minimizing')
    parser.add_argument('--lambda_param', default=0.05, type=float,
                        help='Decay parameter for heuristic beta')
    parser.add_argument('--temperature', default=1.0, type=float,
                        help='Temperature for softmax')

    # MaxMCTS settings
    parser.add_argument('--maxmcts_lambda', default=0.5, type=float,
                        help='Lambda parameter for MaxMCTS (0=max backup, 1=MC, 0.5=balanced)')

    # rStar-Math settings (Guan et al., 2025)
    parser.add_argument('--rstar_num_rollouts', default=8, type=int,
                        help='Number of rollouts per step for rStar-Math')
    parser.add_argument('--rstar_num_candidates', default=5, type=int,
                        help='Number of candidate actions for rStar-Math')
    parser.add_argument('--rstar_ppm_weight', default=0.3, type=float,
                        help='Weight for PPM score in rStar-Math action selection (0-1)')
    parser.add_argument('--rstar_use_code_verification', action='store_true',
                        help='Enable code verification in rStar-Math')
    parser.add_argument('--rstar_use_ppm', action='store_true', default=False,
                        help='Enable PPM scoring (slower, uses LLM). Default: False for speed')
    parser.add_argument('--rstar_ppm_num_samples', default=1, type=int,
                        help='Number of LLM samples for PPM scoring (default 1 for speed)')
    parser.add_argument('--rstar_max_depth', default=3, type=int,
                        help='Max depth for rStar-Math MCTS simulation (default 3 for speed)')

    # Variance-minimizing beta settings
    parser.add_argument('--use_variance_beta', action='store_true',
                        help='Use variance-minimizing beta instead of heuristic')
    parser.add_argument('--variance_window_size', default=50, type=int,
                        help='Window size for online variance tracking')
    parser.add_argument('--variance_min_samples', default=5, type=int,
                        help='Minimum samples before using variance-minimizing beta')

    # Other settings
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--round', default=0, type=int)
    parser.add_argument('--bonus_constant', default=1, type=int)
    parser.add_argument('--save_results', default=True, type=bool)
    parser.add_argument('--results_dir', default='reasoning_results', type=str)
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed beta statistics')

    # MMLU specific
    parser.add_argument('--mmlu_subjects', nargs='+',
                        default=['abstract_algebra', 'anatomy', 'computer_security'],
                        help='MMLU subjects to evaluate')

    return parser.parse_args()


class ReasoningEvaluator:
    """Evaluator for reasoning tasks with cost tracking"""

    def __init__(self, args):
        self.args = args
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Cost tracking (per 1M tokens)
        self.cost_per_1M_tokens = {
            "gpt-4o-mini": {"input": 0.150, "output": 0.600},
            "gpt-4o": {"input": 2.5, "output": 10},
            "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
        }

        # Initialize environments
        if args.task == 'gsm8k':
            self.env = GSM8KEnvironment(max_steps=args.max_steps, llm_model=args.model)
            self.env_wrapper = GSM8KMCTS
        elif args.task == 'mmlu':
            self.env = MMLUEnvironment(max_steps=args.max_steps, subject=args.mmlu_subjects)
            self.env_wrapper = MMLUMCTS
        else:
            raise ValueError(f"Unknown task: {args.task}")

        # Create results directory
        os.makedirs(args.results_dir, exist_ok=True)

    def evaluate_estimator(self, estimator_type: str) -> Dict:
        """Evaluate single estimator type"""
        # Determine if this is a variance-minimizing variant
        use_variance_beta = estimator_type.endswith('_var')

        # Parse estimator type
        if estimator_type == 'dr_beta0':
            base_estimator = 'dr_beta0'
            display_name = "MCTS-DR-β0 (β=0, pure DR)"
        elif estimator_type == 'maxmcts_lambda05':
            base_estimator = 'maxmcts'
            display_name = "MaxMCTS(λ=0.5)"
        elif estimator_type == 'rstar_math':
            base_estimator = 'rstar_math'
            display_name = "rStar-Math (Guan et al., 2025)"
        else:
            base_estimator = estimator_type.replace('_var', '') if use_variance_beta else estimator_type
            display_name = f"{estimator_type.upper()}" + (" (Variance-min β*)" if use_variance_beta else "")

        print(f"\n=== Evaluating {display_name} ===")

        results = {
            'estimator': estimator_type,
            'task': self.args.task,
            'use_variance_beta': use_variance_beta,
            'beta_base': self.args.beta_base,
            'successes': 0,
            'total_problems': 0,
            'success_rate': 0.0,
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_cost': 0.0,
            'avg_steps': 0.0,
            'beta_stats': {'mean': 0, 'std': 0, 'min': 0, 'max': 0},
            'beta_usage_stats': {'variance_based': 0, 'fallback': 0, 'total': 0},
            'problems': [],
            # New efficiency and variance metrics
            'success_rate_per_simulation': 0.0,  # Efficiency: success_rate / simulation_num
            'q_value_stats': {'mean': 0, 'std': 0, 'variance': 0, 'min': 0, 'max': 0},
            'cost_normalized_success': 0.0,  # Successes per dollar
            'simulation_efficiency': 0.0,  # Successes per total simulations
            # Time metrics
            'total_time': 0.0,  # Total time for all problems
            'avg_time_per_problem': 0.0,  # Average time per problem
            'avg_time_per_success': 0.0,  # Average time per successful solve
        }

        # Initialize LLM policy for token tracking
        llm_policy = None
        if base_estimator in ['is', 'dr', 'dr_beta0', 'maxmcts', 'rstar_math']:
            task_type = self.args.task
            llm_policy = ReasoningLLMPolicy(device=self.device, model=self.args.policy_model, task_type=task_type)
            llm_policy.reset_token_usage()

        # Collect all beta values across problems for statistics
        all_beta_values = []
        all_q_values = []  # For rStar-Math Q-value tracking
        total_beta_usage_stats = {'variance_based': 0, 'fallback': 0, 'total': 0}

        for problem_idx in range(self.args.num_problems):
            print(f"\nProblem {problem_idx + 1}/{self.args.num_problems}")

            # Reset environment
            env_wrapper = self.env_wrapper(self.env, llm_policy, self.args)

            if self.args.task == 'gsm8k':
                obs, valid_actions = env_wrapper.reset(problem_idx)
            else:  # mmlu
                subject = self.args.mmlu_subjects[problem_idx % len(self.args.mmlu_subjects)]
                obs, valid_actions = env_wrapper.reset(problem_idx, subject)

            # Create agent based on estimator type
            if base_estimator == 'mcts':
                agent = EnhancedReasoningMCTSAgent(
                    self.args, env_wrapper,
                    estimator='q-value',
                    use_llm=False,
                    use_variance_beta=False  # Standard MCTS doesn't use beta
                )
            elif base_estimator in ['is', 'dr']:
                agent = EnhancedReasoningMCTSAgent(
                    self.args, env_wrapper,
                    estimator=base_estimator,
                    kfold=self.args.kfold,
                    alpha=self.args.alpha,
                    beta_base=self.args.beta_base,
                    lambda_param=self.args.lambda_param,
                    temperature=self.args.temperature,
                    use_variance_beta=use_variance_beta,
                    use_llm=False
                )
            elif base_estimator == 'dr_beta0':
                # MCTS-DR with β=0 (pure DR)
                agent = EnhancedReasoningMCTSAgent(
                    self.args, env_wrapper,
                    estimator='dr_beta0',
                    kfold=self.args.kfold,
                    alpha=self.args.alpha,
                    beta_base=0.0,  # Fixed β=0
                    lambda_param=self.args.lambda_param,
                    temperature=self.args.temperature,
                    use_variance_beta=False,  # No variance-minimizing for fixed beta
                    use_llm=False
                )
            elif base_estimator == 'maxmcts':
                # MaxMCTS with lambda-return
                agent = EnhancedReasoningMCTSAgent(
                    self.args, env_wrapper,
                    estimator='maxmcts',
                    kfold=self.args.kfold,
                    alpha=self.args.alpha,
                    beta_base=self.args.beta_base,
                    lambda_param=self.args.lambda_param,
                    temperature=self.args.temperature,
                    use_variance_beta=False,
                    maxmcts_lambda=self.args.maxmcts_lambda,
                    use_llm=False
                )
            elif base_estimator == 'rstar_math':
                # rStar-Math (Guan et al., 2025)
                agent = RStarMathAgent(
                    self.args, env_wrapper,
                    use_llm=True,
                    exploration_constant=self.args.exploration_constant,
                    num_rollouts=self.args.rstar_num_rollouts,
                    num_candidates=self.args.rstar_num_candidates,
                    ppm_weight=self.args.rstar_ppm_weight,
                    use_code_verification=self.args.rstar_use_code_verification,
                    use_ppm=self.args.rstar_use_ppm,
                    ppm_num_samples=self.args.rstar_ppm_num_samples,
                    rstar_max_depth=self.args.rstar_max_depth
                )
            elif base_estimator == 'ments':
                agent = BoltzmannAgent(MENTS, env_wrapper, self.args)
            elif base_estimator == 'bts':
                agent = BoltzmannAgent(BTS, env_wrapper, self.args)
            elif base_estimator == 'dents':
                agent = BoltzmannAgent(DENTS, env_wrapper, self.args)
            else:
                raise ValueError(f"Unknown estimator type: {base_estimator}")

            # Run episode
            problem_result = self.run_episode(agent, env_wrapper, obs, valid_actions, problem_idx)

            # Collect beta statistics if applicable
            if hasattr(agent, 'beta_history') and agent.beta_history:
                all_beta_values.extend(agent.beta_history)
                problem_result['beta_mean'] = np.mean(agent.beta_history)
                problem_result['beta_std'] = np.std(agent.beta_history)

                # Collect beta usage stats
                if hasattr(agent, 'get_beta_usage_stats'):
                    usage_stats = agent.get_beta_usage_stats()
                    total_beta_usage_stats['variance_based'] += usage_stats.get('variance_based', 0)
                    total_beta_usage_stats['fallback'] += usage_stats.get('fallback', 0)
                    total_beta_usage_stats['total'] += usage_stats.get('total', 0)

                if self.args.verbose and use_variance_beta:
                    print(f"  Beta stats for this problem: mean={problem_result['beta_mean']:.3f}, "
                          f"std={problem_result['beta_std']:.3f}")

            # Collect Q-value statistics for rStar-Math and other methods
            if hasattr(agent, 'q_value_history') and agent.q_value_history:
                all_q_values.extend(agent.q_value_history)
                problem_result['q_value_mean'] = np.mean(agent.q_value_history)
                problem_result['q_value_std'] = np.std(agent.q_value_history)
                problem_result['q_value_variance'] = np.var(agent.q_value_history)
                if self.args.verbose:
                    print(f"  Q-value stats: mean={problem_result['q_value_mean']:.3f}, "
                          f"std={problem_result['q_value_std']:.3f}, "
                          f"var={problem_result['q_value_variance']:.3f}")

            results['problems'].append(problem_result)

            # Update aggregated results
            results['successes'] += problem_result['success']
            results['total_problems'] += 1
            results['total_input_tokens'] += problem_result['input_tokens']
            results['total_output_tokens'] += problem_result['output_tokens']
            results['avg_steps'] += problem_result['steps']
            results['total_time'] += problem_result['time']

            print(f"Success: {problem_result['success']}, Steps: {problem_result['steps']}, "
                  f"Time: {problem_result['time']:.2f}s")

        # Calculate final metrics
        results['success_rate'] = results['successes'] / results['total_problems']
        results['avg_steps'] = results['avg_steps'] / results['total_problems']

        # Calculate beta statistics if applicable
        if all_beta_values:
            results['beta_stats'] = {
                'mean': np.mean(all_beta_values),
                'std': np.std(all_beta_values),
                'min': np.min(all_beta_values),
                'max': np.max(all_beta_values),
                'total_samples': len(all_beta_values)
            }

            # Add beta usage stats
            results['beta_usage_stats'] = total_beta_usage_stats
            if total_beta_usage_stats['total'] > 0:
                results['beta_usage_stats']['variance_percentage'] = (
                        total_beta_usage_stats['variance_based'] / total_beta_usage_stats['total'] * 100
                )
                results['beta_usage_stats']['fallback_percentage'] = (
                        total_beta_usage_stats['fallback'] / total_beta_usage_stats['total'] * 100
                )

            if self.args.verbose:
                print(f"\nOverall Beta Statistics for {display_name}:")
                print(f"  Mean: {results['beta_stats']['mean']:.3f}")
                print(f"  Std:  {results['beta_stats']['std']:.3f}")
                print(f"  Min:  {results['beta_stats']['min']:.3f}")
                print(f"  Max:  {results['beta_stats']['max']:.3f}")
                print(f"  Total samples: {results['beta_stats']['total_samples']}")

                if use_variance_beta:
                    print(f"  Variance-based β*: {results['beta_usage_stats'].get('variance_percentage', 0):.1f}%")
                    print(f"  Fallback usage: {results['beta_usage_stats'].get('fallback_percentage', 0):.1f}%")

        # Calculate cost
        model_costs = self.cost_per_1M_tokens.get(self.args.model, self.cost_per_1M_tokens["gpt-4o-mini"])

        if base_estimator in ['ments', 'bts', 'dents']:
            results['total_cost'] = (
                    (results['total_input_tokens'] / 1_000_000) * model_costs["input"] +
                    (results['total_output_tokens'] / 1_000_000) * model_costs["output"]
            )
        else:
            policy_costs = self.cost_per_1M_tokens.get(self.args.policy_model, self.cost_per_1M_tokens["gpt-4o-mini"])
            results['total_cost'] = (
                    (results['total_input_tokens'] / 1_000_000) * policy_costs["input"] +
                    (results['total_output_tokens'] / 1_000_000) * policy_costs["output"]
            )

        # Cost-normalized success rate
        results['cost_normalized_success'] = results['successes'] / max(results['total_cost'], 0.001)

        # New efficiency metrics
        # Success rate per simulation (how efficiently we use simulation budget)
        results['success_rate_per_simulation'] = results['success_rate'] / self.args.simulation_num

        # Simulation efficiency (successes per total simulations across all problems)
        total_simulations = results['total_problems'] * self.args.simulation_num
        results['simulation_efficiency'] = results['successes'] / max(total_simulations, 1)

        # Time metrics
        results['avg_time_per_problem'] = results['total_time'] / max(results['total_problems'], 1)
        results['avg_time_per_success'] = results['total_time'] / max(results['successes'], 1)

        # Q-value statistics (for rStar-Math and debugging)
        if all_q_values:
            results['q_value_stats'] = {
                'mean': np.mean(all_q_values),
                'std': np.std(all_q_values),
                'variance': np.var(all_q_values),
                'min': np.min(all_q_values),
                'max': np.max(all_q_values),
                'total_samples': len(all_q_values)
            }

            if self.args.verbose:
                print(f"\nOverall Q-value Statistics for {display_name}:")
                print(f"  Mean: {results['q_value_stats']['mean']:.3f}")
                print(f"  Std:  {results['q_value_stats']['std']:.3f}")
                print(f"  Variance: {results['q_value_stats']['variance']:.3f}")
                print(f"  Range: [{results['q_value_stats']['min']:.3f}, {results['q_value_stats']['max']:.3f}]")

        # Print efficiency summary
        if self.args.verbose:
            print(f"\nEfficiency Metrics for {display_name}:")
            print(f"  Success rate per simulation: {results['success_rate_per_simulation']:.4f}")
            print(f"  Simulation efficiency: {results['simulation_efficiency']:.4f}")
            print(f"  Avg time per problem: {results['avg_time_per_problem']:.2f}s")
            print(f"  Avg time per success: {results['avg_time_per_success']:.2f}s")

        return results

    def run_episode(self, agent, env_wrapper, initial_obs, initial_valid_actions, problem_idx):
        """Run single episode and track metrics"""
        start_time = time.time()

        # Reset environment token tracking
        if hasattr(env_wrapper.env, 'reset_token_usage'):
            env_wrapper.env.reset_token_usage()

        history = []
        obs = initial_obs
        valid_actions = initial_valid_actions
        done = False
        steps = 0

        while not done and steps < self.args.max_steps:
            # Get action from agent
            if hasattr(agent, 'search'):
                action = agent.search(obs, history, steps, valid_actions, done)
            else:
                # Fallback to direct policy
                goal = env_wrapper.get_goal()
                action = agent.llm_policy.act(history, obs, valid_actions, goal)

            # Execute action
            obs, reward, done, history, valid_actions = env_wrapper.step(action)
            steps += 1

            print(f"  Step {steps}: {action}")

            if done:
                break

        # Check success
        success = (reward > 0) if done else False

        # Get tokens from environment
        if hasattr(env_wrapper.env, 'get_token_usage'):
            tokens = env_wrapper.env.get_token_usage()
            input_tokens = tokens["input"]
            output_tokens = tokens["output"]
        else:
            input_tokens = output_tokens = 0

        elapsed_time = time.time() - start_time

        return {
            'problem_idx': problem_idx,
            'success': success,
            'steps': steps,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'time': elapsed_time,
            'final_reward': reward if done else 0
        }

    def run_comparison(self):
        """Run comparison across all estimators"""
        all_results = {}

        for estimator in self.args.estimators:
            all_results[estimator] = self.evaluate_estimator(estimator)

        # Print summary
        self.print_summary(all_results)

        # Save results
        if self.args.save_results:
            self.save_results(all_results)

        return all_results

    def print_summary(self, all_results):
        """Print comparison summary"""
        print("\n" + "=" * 130)
        print(f"RESULTS SUMMARY - {self.args.task.upper()}")
        print("=" * 130)

        # Table header - expanded with new metrics
        print(
            f"{'Method':<18} {'Success':<10} {'Steps':<8} {'Time/Prob':<10} "
            f"{'Succ/Sim':<10} {'Q-Var':<10} {'Cost':<10} {'Cost/Succ':<10} {'Type':<15}")
        print("-" * 130)

        for estimator, results in all_results.items():
            cost_per_success = results['total_cost'] / max(results['successes'], 1)

            # Determine beta type description
            if estimator == 'dr_beta0':
                beta_type = "Fixed β=0"
            elif estimator == 'maxmcts_lambda05':
                beta_type = f"λ={self.args.maxmcts_lambda}"
            elif estimator == 'rstar_math':
                beta_type = "PPM-guided"
            elif results.get('use_variance_beta', False):
                beta_type = "Var-min β*"
            elif 'dr' in estimator or 'is' in estimator:
                beta_type = "Heuristic"
            else:
                beta_type = "N/A"

            # Get Q-value variance (for comparison)
            q_var = results.get('q_value_stats', {}).get('variance', 0)
            q_var_str = f"{q_var:.4f}" if q_var > 0 else "N/A"

            print(f"{estimator.upper():<18} "
                  f"{results['success_rate']:.3f}{'':>4} "
                  f"{results['avg_steps']:.1f}{'':>4} "
                  f"{results['avg_time_per_problem']:.1f}s{'':>4} "
                  f"{results['success_rate_per_simulation']:.4f}{'':>2} "
                  f"{q_var_str:<10} "
                  f"${results['total_cost']:.2f}{'':>3} "
                  f"${cost_per_success:.2f}{'':>4} "
                  f"{beta_type:<15}")

        # Efficiency comparison table
        print("\n" + "=" * 130)
        print("EFFICIENCY METRICS COMPARISON")
        print("=" * 130)
        print(f"{'Method':<18} {'Success Rate':<12} {'Succ/Sim':<12} {'Sim Eff':<12} "
              f"{'Time/Prob':<12} {'Time/Succ':<12} {'Cost-Norm':<12}")
        print("-" * 130)

        for estimator, results in all_results.items():
            print(f"{estimator.upper():<18} "
                  f"{results['success_rate']:.3f}{'':>6} "
                  f"{results['success_rate_per_simulation']:.5f}{'':>4} "
                  f"{results['simulation_efficiency']:.5f}{'':>4} "
                  f"{results['avg_time_per_problem']:.2f}s{'':>5} "
                  f"{results['avg_time_per_success']:.2f}s{'':>5} "
                  f"{results['cost_normalized_success']:.2f}{'':>5}")

        print("\nDetailed Metrics:")
        for estimator, results in all_results.items():
            print(f"\n{estimator.upper()}:")
            print(f"  Success Rate: {results['success_rate']:.1%}")
            print(f"  Successes: {results['successes']}/{results['total_problems']}")
            print(f"  Average Steps: {results['avg_steps']:.1f}")
            print(f"  Total Tokens: {results['total_input_tokens'] + results['total_output_tokens']:,}")
            print(f"  Total Cost: ${results['total_cost']:.2f}")
            print(f"  Cost-Normalized Success: {results['cost_normalized_success']:.1f} successes/$")

            # Time metrics
            print(f"  Time Metrics:")
            print(f"    Total time: {results['total_time']:.1f}s")
            print(f"    Avg time/problem: {results['avg_time_per_problem']:.2f}s")
            print(f"    Avg time/success: {results['avg_time_per_success']:.2f}s")

            # Efficiency metrics
            print(f"  Efficiency Metrics:")
            print(f"    Success rate per simulation: {results['success_rate_per_simulation']:.5f}")
            print(f"    Simulation efficiency: {results['simulation_efficiency']:.5f}")

            # Print beta statistics if available
            if results['beta_stats']['mean'] > 0:
                print(f"  Beta Statistics:")
                print(f"    Mean: {results['beta_stats']['mean']:.3f}")
                print(f"    Std:  {results['beta_stats']['std']:.3f}")
                print(f"    Range: [{results['beta_stats']['min']:.3f}, {results['beta_stats']['max']:.3f}]")

                # Print beta usage stats for variance-minimizing
                if results.get('use_variance_beta') and results.get('beta_usage_stats'):
                    print(f"    Variance-based β*: {results['beta_usage_stats'].get('variance_percentage', 0):.1f}%")
                    print(f"    Fallback usage: {results['beta_usage_stats'].get('fallback_percentage', 0):.1f}%")

            # Print Q-value statistics if available
            if results.get('q_value_stats', {}).get('variance', 0) > 0:
                print(f"  Q-value Statistics:")
                print(f"    Mean: {results['q_value_stats']['mean']:.3f}")
                print(f"    Std:  {results['q_value_stats']['std']:.3f}")
                print(f"    Variance: {results['q_value_stats']['variance']:.4f}")
                print(f"    Range: [{results['q_value_stats']['min']:.3f}, {results['q_value_stats']['max']:.3f}]")

        # Compare beta strategies if both present
        self.compare_beta_strategies(all_results)

    def compare_beta_strategies(self, all_results):
        """Compare different beta strategies"""
        print("\n" + "=" * 100)
        print("BETA STRATEGY COMPARISON")
        print("=" * 100)

        # Compare DR variants
        dr_variants = ['dr', 'dr_var', 'dr_beta0']
        available_dr = [v for v in dr_variants if v in all_results]

        if len(available_dr) > 1:
            print(f"\nDR Estimator Comparison:")
            for variant in available_dr:
                results = all_results[variant]
                if variant == 'dr':
                    desc = "Heuristic β"
                elif variant == 'dr_var':
                    desc = "Variance-min β*"
                else:  # dr_beta0
                    desc = "Fixed β=0"
                print(f"  {variant.upper()} ({desc}):")
                print(f"    Success Rate: {results['success_rate']:.1%}")
                if results['beta_stats']['mean'] > 0:
                    print(f"    Beta: mean={results['beta_stats']['mean']:.3f}")

        # Compare IS variants
        for base_estimator in ['is']:
            heuristic_key = base_estimator
            variance_key = f"{base_estimator}_var"

            if heuristic_key in all_results and variance_key in all_results:
                h_results = all_results[heuristic_key]
                v_results = all_results[variance_key]

                print(f"\n{base_estimator.upper()} Comparison:")
                print(f"  Heuristic Beta:")
                print(f"    Success Rate: {h_results['success_rate']:.1%}")
                print(f"    Beta: {self.args.beta_base} * exp(-{self.args.lambda_param} * N)")

                print(f"  Variance-minimizing Beta:")
                print(f"    Success Rate: {v_results['success_rate']:.1%}")
                print(f"    Beta: Adaptive (mean={v_results['beta_stats']['mean']:.3f})")

                # Calculate improvement
                if h_results['success_rate'] > 0:
                    improvement = (v_results['success_rate'] - h_results['success_rate']) / h_results[
                        'success_rate'] * 100
                    if improvement > 0:
                        print(f"  ✓ Variance-min shows {improvement:.1f}% improvement")
                    else:
                        print(f"  ✗ Heuristic performs {-improvement:.1f}% better")

        # Compare with MaxMCTS if present
        if 'maxmcts_lambda05' in all_results and 'mcts' in all_results:
            print(f"\nMaxMCTS vs Standard MCTS:")
            mcts_results = all_results['mcts']
            maxmcts_results = all_results['maxmcts_lambda05']
            print(f"  MCTS: {mcts_results['success_rate']:.1%}")
            print(f"  MaxMCTS(λ={self.args.maxmcts_lambda}): {maxmcts_results['success_rate']:.1%}")

        # Compare with rStar-Math if present
        if 'rstar_math' in all_results:
            print(f"\nrStar-Math Comparison (Guan et al., 2025):")
            rstar_results = all_results['rstar_math']
            print(f"  rStar-Math: {rstar_results['success_rate']:.1%}")

            # Compare against other methods
            comparisons = []
            if 'mcts' in all_results:
                comparisons.append(('MCTS', all_results['mcts']['success_rate']))
            if 'dr_var' in all_results:
                comparisons.append(('MCTS-DR-β*', all_results['dr_var']['success_rate']))
            if 'maxmcts_lambda05' in all_results:
                comparisons.append(('MaxMCTS', all_results['maxmcts_lambda05']['success_rate']))

            for name, rate in comparisons:
                if rate > 0:
                    diff = (rstar_results['success_rate'] - rate) / rate * 100
                    symbol = "✓" if diff > 0 else "✗"
                    print(f"  {symbol} vs {name}: {diff:+.1f}%")

    def save_results(self, all_results):
        """Save results to JSON file"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{self.args.task}_variance_beta_{timestamp}_results.json"
        filepath = os.path.join(self.args.results_dir, filename)

        # Add experiment configuration
        experiment_config = {
            'args': vars(self.args),
            'timestamp': timestamp,
            'results': all_results
        }

        with open(filepath, 'w') as f:
            json.dump(experiment_config, f, indent=2)

        print(f"\nResults saved to: {filepath}")


def main():
    args = parse_args()

    # Set seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    import random
    random.seed(args.seed)

    print(f"Starting {args.task.upper()} evaluation...")
    print(f"Estimators: {args.estimators}")
    print(f"Problems: {args.num_problems}")
    print(f"Simulations: {args.simulation_num}")
    print(f"Models: World={args.model}, Policy={args.policy_model}")

    # Print beta configuration
    if any('dr' in e or 'is' in e for e in args.estimators):
        print(f"\nBeta Configuration:")
        print(f"  Base beta: {args.beta_base}")
        print(f"  Lambda (decay): {args.lambda_param}")

        if any(e.endswith('_var') for e in args.estimators):
            print(f"  Variance-minimizing enabled for: {[e for e in args.estimators if e.endswith('_var')]}")
            print(f"  Window size: {args.variance_window_size}")
            print(f"  Min samples: {args.variance_min_samples}")

        if 'dr_beta0' in args.estimators:
            print(f"  MCTS-DR-β0 (pure DR with β=0) enabled")

    if 'maxmcts_lambda05' in args.estimators:
        print(f"\nMaxMCTS Configuration:")
        print(f"  Lambda: {args.maxmcts_lambda}")

    if 'rstar_math' in args.estimators:
        print(f"\nrStar-Math Configuration (Guan et al., 2025):")
        print(f"  Num rollouts: {args.rstar_num_rollouts}")
        print(f"  Num candidates: {args.rstar_num_candidates}")
        print(f"  PPM weight: {args.rstar_ppm_weight}")
        print(f"  Max depth: {args.rstar_max_depth} (simulation tree depth)")
        print(f"  Use PPM: {args.rstar_use_ppm} (set --rstar_use_ppm for LLM-based scoring)")
        print(f"  PPM num samples: {args.rstar_ppm_num_samples}")
        print(f"  Code verification: {args.rstar_use_code_verification}")
        if not args.rstar_use_ppm:
            print(f"  NOTE: PPM disabled for speed. Using uniform action probs.")

    evaluator = ReasoningEvaluator(args)
    results = evaluator.run_comparison()

    return results


if __name__ == "__main__":
    results = main()