#!/usr/bin/env python3
"""
Comprehensive MCTS Algorithm Comparison on Go
Compares: MCTS-DR, MCTS-naive, MCTS-IS, MENTS, BTS, DENTS, MaxMCTS(λ), DR-MCTS-NN, AlphaZero

Metrics:
- Win rates with 95% confidence intervals
- Elo ratings
- Head-to-head performance matrices

Features:
- Support for multiple rollout values to analyze variance and performance scaling
- Star topology for efficient comparison against a baseline algorithm
- Round-robin tournament for full pairwise comparison
- Target policy sensitivity analysis with different π_e definitions
- Neural network enhanced algorithms

Usage:
  # Include neural algorithms
  python Go_comparison_enhanced.py --algorithms MCTS MCTS-DR-betaStar DR-MCTS-NN AlphaZero --rollouts 20 50 --games 30

  # Neural vs classical comparison
  python Go_comparison_enhanced.py --algorithms MCTS-DR-betaStar DR-MCTS-NN AlphaZero --rollouts 50 --games 50

  # Full comparison with all algorithms
  python Go_comparison_enhanced.py --rollouts 20 50 100 --games 50
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from collections import defaultdict
from scipy import stats
import itertools
import json
from datetime import datetime
import time
import sys
import os
import argparse
import random

# Add project root to path for imports
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Import game and algorithms
from src.core.Games import SmallGo, AtariBreakout
from src.baselines.game_adapter import GameAdapter
from src.core.MCTS_class import MCTS_naive, MCTS_IS, MCTS_DR, MaxMCTS
from src.baselines.boltzmann_mcts import MENTS, BTS, DENTS

# Import Atari-optimized MCTS-DR
try:
    from src.core.MCTS_DR_Atari import MCTS_DR_Atari

    ATARI_DR_AVAILABLE = True
except ImportError:
    print("Warning: MCTS_DR_Atari not found. Atari-optimized algorithms unavailable.")
    print("Copy MCTS_DR_Atari_Fixed.py to src/core/MCTS_DR_Atari.py")
    ATARI_DR_AVAILABLE = False

# Import neural enhanced algorithms
try:
    from src.core.neural_enhanced_mcts import DR_MCTS_Neural, AlphaZero_MCTS

    NEURAL_ALGORITHMS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Neural algorithms not available: {e}")
    print("Only classical algorithms will be available.")
    NEURAL_ALGORITHMS_AVAILABLE = False


class EloRatingSystem:
    """Elo rating system for algorithm comparison"""

    def __init__(self, K=32, initial_rating=1500):
        """
        Args:
            K: Maximum rating change per game
            initial_rating: Starting rating for all players
        """
        self.K = K
        self.initial_rating = initial_rating
        self.ratings = {}

    def initialize_player(self, player_name):
        """Initialize a player with default rating"""
        if player_name not in self.ratings:
            self.ratings[player_name] = self.initial_rating

    def expected_score(self, rating_a, rating_b):
        """Calculate expected score for player A against player B"""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))

    def update_ratings(self, player_a, player_b, score_a):
        """
        Update ratings after a game.

        Args:
            player_a: Name of player A
            player_b: Name of player B
            score_a: Actual score for player A (1=win, 0.5=draw, 0=loss)
        """
        self.initialize_player(player_a)
        self.initialize_player(player_b)

        rating_a = self.ratings[player_a]
        rating_b = self.ratings[player_b]

        expected_a = self.expected_score(rating_a, rating_b)
        expected_b = self.expected_score(rating_b, rating_a)

        # Update ratings
        self.ratings[player_a] = rating_a + self.K * (score_a - expected_a)
        self.ratings[player_b] = rating_b + self.K * ((1 - score_a) - expected_b)

    def get_ratings(self):
        """Get current ratings as dict"""
        return dict(sorted(self.ratings.items(), key=lambda x: x[1], reverse=True))

    def get_ratings_dataframe(self):
        """Get ratings as pandas DataFrame"""
        ratings_list = [
            {'Algorithm': name, 'Elo Rating': rating}
            for name, rating in self.get_ratings().items()
        ]
        return pd.DataFrame(ratings_list)


class AlgorithmComparison:
    """Framework for comparing MCTS algorithms including neural variants"""

    def __init__(
            self,
            game_type='go',
            board_size=5,
            rollouts=100,
            n_games_per_matchup=50,
            debug=False,
            atari_width=7,
            atari_height=10,
            atari_brick_rows=3,
            device='cpu'  # Added device parameter for neural networks
    ):
        """
        Args:
            game_type: 'go' or 'atari'
            board_size: Go board size (only for Go)
            rollouts: Number of MCTS rollouts per move (single int or list of ints)
            n_games_per_matchup: Games per algorithm pair
            debug: Print debug info
            atari_width: Atari game width (only for Atari)
            atari_height: Atari game height (only for Atari)
            atari_brick_rows: Number of brick rows (only for Atari)
            device: Device for neural networks ('cpu' or 'cuda')
        """
        self.game_type = game_type
        self.board_size = board_size
        self.atari_width = atari_width
        self.atari_height = atari_height
        self.atari_brick_rows = atari_brick_rows
        self.device = device
        # Support both single value and list of values
        self.rollouts_list = [rollouts] if isinstance(rollouts, int) else rollouts
        self.rollouts = rollouts  # Keep for backwards compatibility
        self.n_games_per_matchup = n_games_per_matchup
        self.debug = debug

        # Results storage - now organized by rollout value
        self.results = {
            'matchup_results': [],  # Individual game results
            'win_rates': {},  # Win rates by algorithm pair and rollout value
            'head_to_head': {},  # Head-to-head matrices by rollout value
        }

        # Elo rating system - will be per rollout value
        self.elo_systems = {}

    def create_game_instance(self):
        """Create a new game instance based on game_type"""
        if self.game_type == 'go':
            return SmallGo(self.board_size)
        elif self.game_type == 'atari':
            return AtariBreakout(self.atari_width, self.atari_height, self.atari_brick_rows)
        else:
            raise ValueError(f"Unknown game type: {self.game_type}")

    def create_algorithm(self, algo_name: str, game_instance, rollouts=None, lambda_values=None):
        """Create algorithm instance - includes neural algorithms"""
        # Use provided rollouts or fall back to default
        if rollouts is None:
            rollouts = self.rollouts if isinstance(self.rollouts, int) else self.rollouts_list[0]

        # Wrap game for MENTS/BTS/DENTS
        if algo_name in ['MENTS', 'BTS', 'DENTS']:
            game = GameAdapter(game_instance)
        else:
            game = game_instance

        # Create only the requested algorithm (efficient)
        if algo_name == 'MCTS':
            return MCTS_naive(game=game, rollouts=rollouts, debug=self.debug)

        elif algo_name == 'MCTS-IS':
            return MCTS_IS(game=game, rollouts=rollouts, debug=self.debug)

        elif algo_name == 'MCTS-DR-beta0':
            return MCTS_DR(game=game, rollouts=rollouts, beta_base=0.0, debug=self.debug)

        elif algo_name == 'MCTS-DR-beta1':
            return MCTS_DR(game=game, rollouts=rollouts, beta_base=1.0, debug=self.debug)

        elif algo_name == 'MCTS-DR-betaStar':
            return MCTS_DR(game=game, rollouts=rollouts,
                           use_variance_beta=True, target_policy_type='softmax', debug=self.debug)

        elif algo_name == 'MCTS-DR-Atari':
            return MCTS_DR_Atari(game=game, rollouts=rollouts, use_variance_beta=True, debug=self.debug)

        # Target policy sensitivity variants
        elif algo_name == 'MCTS-DR-epsilon_greedy':
            return MCTS_DR(game=game, rollouts=rollouts,
                           use_variance_beta=True, target_policy_type='epsilon_greedy',
                           epsilon=0.2, debug=self.debug)

        elif algo_name == 'MCTS-DR-visit_based':
            return MCTS_DR(game=game, rollouts=rollouts,
                           use_variance_beta=True, target_policy_type='visit_based',
                           debug=self.debug)

        elif algo_name == 'MCTS-DR-ucb_based':
            return MCTS_DR(game=game, rollouts=rollouts,
                           use_variance_beta=True, target_policy_type='ucb_based',
                           debug=self.debug)

        elif algo_name == 'MENTS':
            # Note: MENTS doesn't have debug parameter
            return MENTS(game=game, rollouts=rollouts, alpha=1.0)

        elif algo_name == 'BTS':
            # Note: BTS doesn't have debug parameter
            return BTS(game=game, rollouts=rollouts, alpha=1.0)

        elif algo_name == 'DENTS':
            # Note: DENTS doesn't have debug parameter
            return DENTS(game=game, rollouts=rollouts, alpha=1.0, beta_init=1.0)

        # Neural Network Enhanced Algorithms
        elif algo_name == 'DR-MCTS-NN':
            if not NEURAL_ALGORITHMS_AVAILABLE:
                raise ValueError("Neural algorithms not available. Check import of neural_enhanced_mcts.py")

            return DR_MCTS_Neural(
                game=game,
                rollouts=rollouts,
                beta_base=0.5,
                use_variance_beta=True,
                use_nn=True,
                nn_weight=0.3,
                board_size=self.board_size,
                hidden_size=128,
                device=self.device,
                track_variance=True,
                debug=self.debug
            )

        elif algo_name == 'AlphaZero':
            if not NEURAL_ALGORITHMS_AVAILABLE:
                raise ValueError("Neural algorithms not available. Check import of neural_enhanced_mcts.py")

            return AlphaZero_MCTS(
                game=game,
                rollouts=rollouts,
                board_size=self.board_size,
                hidden_size=256,
                num_res_blocks=2,
                device=self.device,
                debug=self.debug
            )

        # Atari-optimized MCTS-DR variants (with intermediate reward capture + global variance)
        elif algo_name == 'MCTS-DR-Atari-beta0':
            if not ATARI_DR_AVAILABLE:
                raise ValueError(
                    "MCTS_DR_Atari not available. Copy MCTS_DR_Atari_Fixed.py to src/core/MCTS_DR_Atari.py")
            return MCTS_DR_Atari(
                game=game, rollouts=rollouts,
                beta_base=0.0, use_variance_beta=False,
                gamma=0.99, use_intermediate_rewards=True,
                debug=self.debug
            )

        elif algo_name == 'MCTS-DR-Atari-beta1':
            if not ATARI_DR_AVAILABLE:
                raise ValueError(
                    "MCTS_DR_Atari not available. Copy MCTS_DR_Atari_Fixed.py to src/core/MCTS_DR_Atari.py")
            return MCTS_DR_Atari(
                game=game, rollouts=rollouts,
                beta_base=1.0, use_variance_beta=False,
                gamma=0.99, use_intermediate_rewards=True,
                debug=self.debug
            )

        elif algo_name == 'MCTS-DR-Atari-betaStar':
            if not ATARI_DR_AVAILABLE:
                raise ValueError(
                    "MCTS_DR_Atari not available. Copy MCTS_DR_Atari_Fixed.py to src/core/MCTS_DR_Atari.py")
            return MCTS_DR_Atari(
                game=game, rollouts=rollouts,
                beta_base=0.3,  # Fallback favors DR for high-variance single-player
                use_variance_beta=True,
                gamma=0.99, use_intermediate_rewards=True,
                debug=self.debug
            )

        elif algo_name == 'MCTS-DR-Atari-gamma999':
            if not ATARI_DR_AVAILABLE:
                raise ValueError(
                    "MCTS_DR_Atari not available. Copy MCTS_DR_Atari_Fixed.py to src/core/MCTS_DR_Atari.py")
            # Extended horizon variant (10x longer planning)
            return MCTS_DR_Atari(
                game=game, rollouts=rollouts,
                beta_base=0.3, use_variance_beta=True,
                gamma=0.999, use_intermediate_rewards=True,
                debug=self.debug
            )

        # Check if it's a MaxMCTS variant
        elif algo_name.startswith('MaxMCTS-lambda'):
            # Extract lambda value from algorithm name
            lam_str = algo_name.replace('MaxMCTS-lambda', '')
            try:
                # Convert back to float (e.g., "05" -> 0.5, "0" -> 0.0)
                if '.' not in lam_str:
                    # Add decimal point if needed (e.g., "05" -> "0.5")
                    if len(lam_str) > 1 and lam_str[0] == '0':
                        lam_str = '0.' + lam_str[1:]
                lam = float(lam_str)
                return MaxMCTS(game=game, rollouts=rollouts,
                               lambda_param=lam, debug=self.debug)
            except ValueError:
                raise ValueError(f"Invalid MaxMCTS algorithm name: {algo_name}")

        else:
            available_algos = [
                'MCTS', 'MCTS-IS', 'MCTS-DR-beta0', 'MCTS-DR-beta1', 'MCTS-DR-betaStar',
                'MCTS-DR-epsilon_greedy', 'MCTS-DR-visit_based', 'MCTS-DR-ucb_based',
                'MENTS', 'BTS', 'DENTS', 'MaxMCTS-lambda<X>',
                # Atari-optimized variants
                'MCTS-DR-Atari-beta0', 'MCTS-DR-Atari-beta1',
                'MCTS-DR-Atari-betaStar', 'MCTS-DR-Atari-gamma999'
            ]
            if NEURAL_ALGORITHMS_AVAILABLE:
                available_algos.extend(['DR-MCTS-NN', 'AlphaZero'])

            raise ValueError(
                f"Unknown algorithm: {algo_name}\n"
                f"Available: {', '.join(available_algos)}"
            )

    def play_game(
            self,
            algo1_name: str,
            algo2_name: str,
            game_num: int,
            rollouts=None,
            lambda_values=None
    ):
        """
        Play a single game between two algorithms

        Args:
            algo1_name, algo2_name: Algorithm names
            game_num: Game number for tracking
            rollouts: Number of rollouts used
            lambda_values: Lambda values (for MaxMCTS tracking)

        Returns:
            Dict with game result
        """
        # Use provided rollouts or fall back to default
        if rollouts is None:
            rollouts = self.rollouts if isinstance(self.rollouts, int) else self.rollouts_list[0]

        # Create fresh game and algorithms for this game
        game = self.create_game_instance()
        algo1 = self.create_algorithm(algo1_name, game, rollouts, lambda_values)
        algo2 = self.create_algorithm(algo2_name, game, rollouts, lambda_values)

        # Track game progress
        move_count = 0
        max_moves = 200  # Prevent infinite games

        # Start timing
        start_time = time.time()

        # Keep track of times for each player
        algo1_total_time = 0.0
        algo2_total_time = 0.0

        try:
            while not game.game_over() and move_count < max_moves:
                current_state = game.get_state()

                # Determine current algorithm based on game's current player
                if game.current_player == 1:  # Black (Player 1)
                    current_algo = algo1
                    algo_name = algo1_name
                    is_player1 = True
                else:  # White (Player 2)
                    current_algo = algo2
                    algo_name = algo2_name
                    is_player1 = False

                # Time the move
                move_start_time = time.time()
                try:
                    action = current_algo.search(current_state)
                except Exception as e:
                    if self.debug:
                        print(f"Error in {algo_name} search: {e}")
                    # Choose random action as fallback
                    available_actions = game.available_moves()
                    if available_actions:
                        action = random.choice(available_actions)
                    else:
                        break  # No moves available

                move_time = time.time() - move_start_time

                # Track timing
                if is_player1:
                    algo1_total_time += move_time
                else:
                    algo2_total_time += move_time

                # Validate and make the move
                available_actions = game.available_moves()
                if not available_actions:
                    if self.debug:
                        print(f"No valid actions available at move {move_count}")
                    break

                if action not in available_actions:
                    if self.debug:
                        print(f"Invalid action {action} from {algo_name}, choosing random")
                    action = random.choice(available_actions)

                # Make the move directly on the game
                game.make_move(action)
                move_count += 1

                # Progress indicator for long games
                if self.debug and move_count % 20 == 0:
                    print(f"  Move {move_count}, current player: {game.current_player}")

            # Get game result
            score = game.calculate_score()

            # Determine winner based on score
            if score > 0:
                winner = algo1_name  # Player 1 (Black) wins
                winner_score = score
            elif score < 0:
                winner = algo2_name  # Player 2 (White) wins
                winner_score = abs(score)
            else:
                winner = 'Draw'
                winner_score = 0

        except Exception as e:
            if self.debug:
                print(f"Exception during game: {e}")
            # Default to draw in case of error
            winner = 'Draw'
            winner_score = 0
            score = 0

        total_time = time.time() - start_time

        # Collect beta usage statistics (if algorithms support it)
        beta_stats = {}

        # Check algo1 for beta usage stats
        if hasattr(algo1, 'get_beta_usage_stats'):
            beta_stats[f'{algo1_name}_beta_usage'] = algo1.get_beta_usage_stats()

        # Check algo2 for beta usage stats
        if hasattr(algo2, 'get_beta_usage_stats'):
            beta_stats[f'{algo2_name}_beta_usage'] = algo2.get_beta_usage_stats()

        # Create result dictionary
        result = {
            'game_num': game_num,
            'algo1': algo1_name,
            'algo2': algo2_name,
            'winner': winner,
            'score': score,
            'winner_score': winner_score,
            'move_count': move_count,
            'total_time': total_time,
            'algo1_time': algo1_total_time,
            'algo2_time': algo2_total_time,
            'rollouts': rollouts
        }

        # Add beta stats if available
        result.update(beta_stats)

        # Train neural networks if applicable (after the game)
        if hasattr(algo1, 'train_value_network'):
            try:
                algo1.train_value_network(epochs=1, batch_size=32)
            except Exception as e:
                if self.debug:
                    print(f"Error training {algo1_name} network: {e}")

        if hasattr(algo2, 'train_value_network'):
            try:
                algo2.train_value_network(epochs=1, batch_size=32)
            except Exception as e:
                if self.debug:
                    print(f"Error training {algo2_name} network: {e}")

        return result

    def run_matchup(self, algo1_name, algo2_name, rollouts, lambda_values=None):
        """
        Run all games for a single matchup with enhanced progress tracking

        Args:
            algo1_name, algo2_name: Names of algorithms to compare
            rollouts: Number of rollouts for this matchup
            lambda_values: Lambda values for MaxMCTS algorithms
        """
        print(f"🎯 Matchup: {algo1_name} vs {algo2_name} (rollouts={rollouts})")

        # Track results for this matchup
        results = []

        # Run games with alternating first player
        for game_idx in range(self.n_games_per_matchup):
            # Play the game (algorithm creation and assignment handled inside play_game)
            result = self.play_game(algo1_name, algo2_name, game_idx, rollouts, lambda_values)

            results.append(result)
            self.results['matchup_results'].append(result)

            # Update ELO ratings
            if rollouts in self.elo_systems:
                elo_system = self.elo_systems[rollouts]

                # Determine score for ELO update
                if result['winner'] == result['algo1']:
                    score_algo1 = 1.0
                elif result['winner'] == result['algo2']:
                    score_algo1 = 0.0
                else:  # Draw
                    score_algo1 = 0.5

                elo_system.update_ratings(result['algo1'], result['algo2'], score_algo1)

            # Progress indicator
            if (game_idx + 1) % 10 == 0:
                print(f"   Completed {game_idx + 1}/{self.n_games_per_matchup} games")

        # Calculate and print matchup statistics
        results_df = pd.DataFrame(results)
        wins_algo1 = len(results_df[results_df['winner'] == algo1_name])
        wins_algo2 = len(results_df[results_df['winner'] == algo2_name])
        draws = len(results_df[results_df['winner'] == 'Draw'])

        win_rate_algo1 = wins_algo1 / self.n_games_per_matchup

        # Calculate 95% confidence interval (Wilson score interval)
        ci_lower, ci_upper = self._wilson_confidence_interval(
            wins_algo1, self.n_games_per_matchup, 0.95
        )

        stats_dict = {
            'algo1': algo1_name,
            'algo2': algo2_name,
            'wins_algo1': wins_algo1,
            'wins_algo2': wins_algo2,
            'draws': draws,
            'win_rate_algo1': win_rate_algo1,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'avg_score': results_df['score'].mean(),
            'avg_moves': results_df['move_count'].mean(),
            'avg_game_time': results_df['total_time'].mean()  # Added game timing
        }

        # Aggregate beta usage statistics if available
        beta_stats_aggregated = self._aggregate_beta_stats(results)
        if beta_stats_aggregated:
            stats_dict['beta_usage'] = beta_stats_aggregated

        print(f"\n{algo1_name} wins: {wins_algo1} ({win_rate_algo1 * 100:.1f}%)")
        print(f"{algo2_name} wins: {wins_algo2} ({(1 - win_rate_algo1) * 100:.1f}%)")
        print(f"Draws: {draws}")
        print(f"95% CI for {algo1_name} win rate: [{ci_lower * 100:.1f}%, {ci_upper * 100:.1f}%]")
        print(f"Avg game time: {stats_dict['avg_game_time']:.1f} seconds")

        # Print beta usage statistics if available
        if beta_stats_aggregated:
            print(f"\nBeta Usage Statistics:")
            for algo_key, stats in beta_stats_aggregated.items():
                print(f"  {algo_key}:")
                print(f"    Variance-based β*: {stats['variance_percentage']:.1f}%")
                print(f"    Fallback (heuristic): {stats['fallback_percentage']:.1f}%")
                print(f"    Total decisions: {stats['total']}")

        return stats_dict

    def _wilson_confidence_interval(self, successes, trials, confidence=0.95):
        """
        Calculate Wilson score confidence interval.
        More accurate than normal approximation for win rates.
        """
        if trials == 0:
            return 0.0, 0.0

        p = successes / trials
        z = stats.norm.ppf((1 + confidence) / 2)

        denominator = 1 + z ** 2 / trials
        center = (p + z ** 2 / (2 * trials)) / denominator
        margin = z * np.sqrt((p * (1 - p) / trials + z ** 2 / (4 * trials ** 2))) / denominator

        return max(0, center - margin), min(1, center + margin)

    def _aggregate_beta_stats(self, results: List[Dict]) -> Dict:
        """
        Aggregate beta usage statistics across multiple games.

        Args:
            results: List of game results from run_matchup

        Returns:
            Dictionary with aggregated beta statistics per algorithm
        """
        aggregated = {}

        for result in results:
            # Check for beta usage stats in result
            for key, value in result.items():
                if key.endswith('_beta_usage') and isinstance(value, dict):
                    algo_name = key.replace('_beta_usage', '')

                    if algo_name not in aggregated:
                        aggregated[algo_name] = {
                            'variance_based': 0,
                            'fallback': 0,
                            'total': 0
                        }

                    # Accumulate stats
                    aggregated[algo_name]['variance_based'] += value.get('variance_based', 0)
                    aggregated[algo_name]['fallback'] += value.get('fallback', 0)
                    aggregated[algo_name]['total'] += value.get('total', 0)

        # Calculate percentages
        for algo_name, stats in aggregated.items():
            if stats['total'] > 0:
                stats['variance_percentage'] = (stats['variance_based'] / stats['total']) * 100
                stats['fallback_percentage'] = (stats['fallback'] / stats['total']) * 100
            else:
                stats['variance_percentage'] = 0.0
                stats['fallback_percentage'] = 0.0

        return aggregated

    def run_full_tournament(self, algorithms: List[str], lambda_values=None, star_algorithm=None):
        """
        Run round-robin tournament with all algorithm pairs, across multiple rollout values.

        Args:
            algorithms: List of algorithm names to compare
            lambda_values: List of lambda values for MaxMCTS variants
            star_algorithm: If specified, only this algorithm competes against all others
                          (star topology instead of round-robin)
        """
        print(f"\n{'=' * 60}")
        if star_algorithm:
            print(f"Starting Star Tournament (all vs {star_algorithm})")
        else:
            print(f"Starting Full Round-Robin Tournament")
        print(f"Algorithms: {algorithms}")
        print(f"Games per matchup: {self.n_games_per_matchup}")
        print(f"Board size: {self.board_size}x{self.board_size}")
        print(f"Rollout values: {self.rollouts_list}")
        print(f"Device: {self.device}")
        if lambda_values:
            print(f"MaxMCTS lambda values: {lambda_values}")

        # Check for neural algorithms and provide warnings about runtime
        neural_algos = [algo for algo in algorithms if algo in ['DR-MCTS-NN', 'AlphaZero']]
        if neural_algos:
            print(f"\n⚠️  NEURAL ALGORITHMS DETECTED: {neural_algos}")
            print(f"   Neural algorithms are significantly slower than classical ones.")
            print(f"   Expected runtime will be much longer than classical-only tournaments.")

        # Calculate and display total work
        if star_algorithm:
            n_matchups = len(algorithms) - 1
        else:
            n_matchups = len(list(itertools.combinations(algorithms, 2)))

        total_games = n_matchups * self.n_games_per_matchup * len(self.rollouts_list)
        print(f"\n📊 Tournament Overview:")
        print(f"   • Rollout values to test: {len(self.rollouts_list)}")
        print(f"   • Matchups per rollout: {n_matchups}")
        print(f"   • Games per matchup: {self.n_games_per_matchup}")
        print(f"   • TOTAL GAMES: {total_games}")
        print(f"\n💡 Tip: Results saved after each rollout value completes!")
        print(f"   Check results/intermediate/ for ongoing results")
        print(f"{'=' * 60}\n")

        # Run tournament for each rollout value
        tournament_start_time = time.time()
        rollout_times = []

        for rollout_idx, rollouts in enumerate(self.rollouts_list, 1):
            rollout_start_time = time.time()

            print(f"\n{'=' * 80}")
            print(f"ROLLOUT VALUE {rollout_idx}/{len(self.rollouts_list)}: {rollouts} ROLLOUTS")

            # Show time estimates if we have history
            if rollout_times:
                avg_time_per_rollout = sum(rollout_times) / len(rollout_times)
                remaining_rollouts = len(self.rollouts_list) - rollout_idx + 1
                estimated_remaining_mins = (avg_time_per_rollout * remaining_rollouts) / 60
                elapsed_mins = (time.time() - tournament_start_time) / 60
                print(f"⏱️  Elapsed: {elapsed_mins:.1f} min | Estimated remaining: {estimated_remaining_mins:.1f} min")

            print(f"{'=' * 80}\n")

            # Initialize Elo ratings for this rollout value
            self.elo_systems[rollouts] = EloRatingSystem(K=32, initial_rating=1500)
            for algo in algorithms:
                self.elo_systems[rollouts].initialize_player(algo)

            # Run matchups
            matchup_stats = []

            if star_algorithm:
                # Star topology: only star_algorithm plays against others
                if star_algorithm not in algorithms:
                    raise ValueError(f"Star algorithm '{star_algorithm}' not in algorithm list")

                other_algorithms = [a for a in algorithms if a != star_algorithm]

                print(f"Star topology: {star_algorithm} will play against {len(other_algorithms)} other algorithms")
                print(f"Total matchups: {len(other_algorithms)}")
                print(f"Total games: {len(other_algorithms) * self.n_games_per_matchup}\n")

                for other_algo in other_algorithms:
                    stats = self.run_matchup(star_algorithm, other_algo, rollouts, lambda_values)
                    matchup_stats.append(stats)
            else:
                # Round-robin: all pairs
                n_matchups = len(list(itertools.combinations(algorithms, 2)))
                print(f"Round-robin: {len(algorithms)} algorithms")
                print(f"Total matchups: {n_matchups}")
                print(f"Total games: {n_matchups * self.n_games_per_matchup}\n")

                for algo1, algo2 in itertools.combinations(algorithms, 2):
                    stats = self.run_matchup(algo1, algo2, rollouts, lambda_values)
                    matchup_stats.append(stats)

            # Store stats for this rollout value
            if 'matchup_stats_by_rollouts' not in self.results:
                self.results['matchup_stats_by_rollouts'] = {}
            self.results['matchup_stats_by_rollouts'][rollouts] = matchup_stats

            # Print intermediate summary for this rollout value
            self._print_rollout_summary(rollouts, algorithms)

            # Save intermediate results
            self._save_intermediate_results(rollouts)

            # Track timing
            rollout_time = time.time() - rollout_start_time
            rollout_times.append(rollout_time)
            print(f"\n✅ Rollout {rollouts} completed in {rollout_time / 60:.1f} minutes")

        # Create final summary
        self._create_summary()

        total_time = time.time() - tournament_start_time
        print(f"\n🏁 Tournament completed in {total_time / 3600:.2f} hours")

        return self.results

    def _print_rollout_summary(self, rollouts, algorithms):
        """Print summary for a specific rollout value"""
        print(f"\n{'=' * 60}")
        print(f"SUMMARY FOR {rollouts} ROLLOUTS")
        print(f"{'=' * 60}")

        # ELO ratings
        if rollouts in self.elo_systems:
            print(f"\n🏆 Current ELO Rankings:")
            print("-" * 40)
            elo_df = self.elo_systems[rollouts].get_ratings_dataframe()
            for _, row in elo_df.iterrows():
                algo_type = "🧠" if row['Algorithm'] in ['DR-MCTS-NN', 'AlphaZero'] else "🎲"
                print(f"{algo_type} {row['Algorithm']:20s}: {row['Elo Rating']:6.1f}")

        # Print timing information
        rollout_results = [r for r in self.results['matchup_results'] if r.get('rollouts') == rollouts]
        if rollout_results:
            avg_game_time = np.mean([r['total_time'] for r in rollout_results])
            neural_times = [r['total_time'] for r in rollout_results
                            if any(neural in [r['algo1'], r['algo2']] for neural in ['DR-MCTS-NN', 'AlphaZero'])]
            classical_times = [r['total_time'] for r in rollout_results
                               if not any(neural in [r['algo1'], r['algo2']] for neural in ['DR-MCTS-NN', 'AlphaZero'])]

            print(f"\n⏱️ Timing Summary:")
            print(f"   Average game time: {avg_game_time:.1f}s")
            if neural_times:
                print(f"   Neural games avg: {np.mean(neural_times):.1f}s ({len(neural_times)} games)")
            if classical_times:
                print(f"   Classical games avg: {np.mean(classical_times):.1f}s ({len(classical_times)} games)")

    def _save_intermediate_results(self, rollouts):
        """Save intermediate results for a completed rollout value"""
        output_dir = 'results/intermediate'
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        print(f"💾 Saving intermediate results to {output_dir}/")

        # Save Elo ratings
        if 'elo_ratings_by_rollouts' in self.results and rollouts in self.results['elo_ratings_by_rollouts']:
            elo_df = self.results['elo_ratings_by_rollouts'][rollouts]
            elo_file = f'{output_dir}/elo_ratings_rollouts{rollouts}_{timestamp}.csv'
            elo_df.to_csv(elo_file, index=False)
            print(f"   ✓ {elo_file}")

        # Save matchup stats
        if 'matchup_stats_by_rollouts' in self.results and rollouts in self.results['matchup_stats_by_rollouts']:
            stats_df = pd.DataFrame(self.results['matchup_stats_by_rollouts'][rollouts])
            stats_file = f'{output_dir}/matchup_stats_rollouts{rollouts}_{timestamp}.csv'
            stats_df.to_csv(stats_file, index=False)
            print(f"   ✓ {stats_file}")

        # Save cumulative detailed results (all games so far)
        results_df = pd.DataFrame(self.results['matchup_results'])
        results_file = f'{output_dir}/detailed_results_cumulative_{timestamp}.csv'
        results_df.to_csv(results_file, index=False)
        print(f"   ✓ {results_file}")

        print(f"✓ Intermediate results saved! You can inspect them while tournament continues.\n")

    def _create_summary(self):
        """Create summary statistics and visualizations"""
        print(f"\n{'=' * 80}")
        print("TOURNAMENT SUMMARY ACROSS ALL ROLLOUT VALUES")
        print(f"{'=' * 80}\n")

        # Print summary for each rollout value
        for rollouts in self.rollouts_list:
            print(f"\n{'=' * 60}")
            print(f"RESULTS FOR {rollouts} ROLLOUTS")
            print(f"{'=' * 60}\n")

            # Elo ratings for this rollout value
            if rollouts in self.elo_systems:
                print("Final Elo Ratings:")
                print("-" * 40)
                elo_df = self.elo_systems[rollouts].get_ratings_dataframe()
                for _, row in elo_df.iterrows():
                    algo_type = "🧠" if row['Algorithm'] in ['DR-MCTS-NN', 'AlphaZero'] else "🎲"
                    print(f"{algo_type} {row['Algorithm']:20s}: {row['Elo Rating']:6.1f}")
                print()

                # Store Elo ratings
                if 'elo_ratings_by_rollouts' not in self.results:
                    self.results['elo_ratings_by_rollouts'] = {}
                self.results['elo_ratings_by_rollouts'][rollouts] = elo_df

            # Win rate matrix for this rollout value
            if 'matchup_stats_by_rollouts' in self.results and rollouts in self.results['matchup_stats_by_rollouts']:
                print("Win Rate Matrix (row vs column):")
                print("-" * 40)
                win_rate_matrix = self._create_win_rate_matrix(rollouts)
                print(win_rate_matrix)
                print()

                # Store win rate matrix
                if 'win_rate_matrix_by_rollouts' not in self.results:
                    self.results['win_rate_matrix_by_rollouts'] = {}
                self.results['win_rate_matrix_by_rollouts'][rollouts] = win_rate_matrix

    def _create_win_rate_matrix(self, rollouts=None):
        """Create win rate matrix from matchup results

        Args:
            rollouts: If specified, create matrix for this rollout value only
        """
        if rollouts is not None:
            # Get matchup stats for specific rollout value
            matchup_stats = self.results.get('matchup_stats_by_rollouts', {}).get(rollouts, [])
        else:
            # Legacy: get all matchup stats
            matchup_stats = self.results.get('matchup_stats', [])

        # Get all algorithms
        algorithms = sorted(list(set(
            [s['algo1'] for s in matchup_stats] +
            [s['algo2'] for s in matchup_stats]
        )))

        # Create matrix
        matrix = pd.DataFrame(
            np.nan,
            index=algorithms,
            columns=algorithms
        )

        # Fill matrix
        for stats in matchup_stats:
            algo1 = stats['algo1']
            algo2 = stats['algo2']
            win_rate = stats['win_rate_algo1']

            matrix.loc[algo1, algo2] = win_rate * 100
            matrix.loc[algo2, algo1] = (1 - win_rate) * 100

        # Diagonal is 50%
        for algo in algorithms:
            matrix.loc[algo, algo] = 50.0

        return matrix

    def save_results(self, output_dir='results'):
        """Save results to files"""
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save results for each rollout value
        for rollouts in self.rollouts_list:
            # Save Elo ratings for this rollout value
            if 'elo_ratings_by_rollouts' in self.results and rollouts in self.results['elo_ratings_by_rollouts']:
                elo_df = self.results['elo_ratings_by_rollouts'][rollouts]
                elo_df.to_csv(f'{output_dir}/elo_ratings_rollouts{rollouts}_{timestamp}.csv', index=False)

            # Save win rate matrix for this rollout value
            if 'win_rate_matrix_by_rollouts' in self.results and rollouts in self.results[
                'win_rate_matrix_by_rollouts']:
                win_matrix = self.results['win_rate_matrix_by_rollouts'][rollouts]
                win_matrix.to_csv(f'{output_dir}/win_rate_matrix_rollouts{rollouts}_{timestamp}.csv')

            # Save matchup stats for this rollout value
            if 'matchup_stats_by_rollouts' in self.results and rollouts in self.results['matchup_stats_by_rollouts']:
                stats_df = pd.DataFrame(self.results['matchup_stats_by_rollouts'][rollouts])
                stats_df.to_csv(f'{output_dir}/matchup_stats_rollouts{rollouts}_{timestamp}.csv', index=False)

        # Save detailed results (all rollout values combined)
        results_df = pd.DataFrame(self.results['matchup_results'])
        results_df.to_csv(f'{output_dir}/detailed_results_{timestamp}.csv', index=False)

        print(f"\nResults saved to {output_dir}/")

    def plot_results(self, output_dir='results'):
        """Create visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Create plots for each rollout value
        for rollouts in self.rollouts_list:
            if 'elo_ratings_by_rollouts' not in self.results or rollouts not in self.results['elo_ratings_by_rollouts']:
                continue

            # Plot ELO ratings
            elo_df = self.results['elo_ratings_by_rollouts'][rollouts]
            plt.figure(figsize=(12, 8))

            # Color neural algorithms differently
            colors = ['red' if algo in ['DR-MCTS-NN', 'AlphaZero'] else 'blue' for algo in elo_df['Algorithm']]

            plt.barh(elo_df['Algorithm'], elo_df['Elo Rating'], color=colors, alpha=0.7)
            plt.xlabel('ELO Rating')
            plt.title(f'Algorithm ELO Ratings (Rollouts={rollouts})')
            plt.axvline(x=1500, color='black', linestyle='--', alpha=0.5, label='Initial Rating')

            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='blue', alpha=0.7, label='Classical'),
                               Patch(facecolor='red', alpha=0.7, label='Neural')]
            plt.legend(handles=legend_elements)

            plt.tight_layout()
            plt.savefig(f'{output_dir}/elo_ratings_rollouts{rollouts}_{timestamp}.png', dpi=300, bbox_inches='tight')
            plt.close()

            # Plot win rate matrix if available
            if 'win_rate_matrix_by_rollouts' in self.results and rollouts in self.results[
                'win_rate_matrix_by_rollouts']:
                win_matrix = self.results['win_rate_matrix_by_rollouts'][rollouts]

                plt.figure(figsize=(10, 8))
                sns.heatmap(win_matrix, annot=True, fmt='.1f', cmap='RdBu_r', center=50,
                            square=True, linewidths=0.5, cbar_kws={"shrink": .8})
                plt.title(f'Win Rate Matrix (Rollouts={rollouts})\nRow vs Column')
                plt.ylabel('Algorithm (Row)')
                plt.xlabel('Algorithm (Column)')
                plt.tight_layout()
                plt.savefig(f'{output_dir}/win_rate_matrix_rollouts{rollouts}_{timestamp}.png', dpi=300,
                            bbox_inches='tight')
                plt.close()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="""
Enhanced MCTS Algorithm Comparison including Neural Networks

Examples:
  # Compare all algorithms with neural variants
  python Go_comparison_enhanced.py --rollouts 20 50 --games 30

  # Neural vs classical comparison  
  python Go_comparison_enhanced.py --algorithms MCTS-DR-betaStar DR-MCTS-NN AlphaZero --games 50

  # Quick test with classical only
  python Go_comparison_enhanced.py --algorithms MCTS MCTS-DR-betaStar --rollouts 20 --games 10

  # Test different lambda values
  python Go_comparison_enhanced.py --lambda-values 0.0 0.3 0.5 0.7

  # Star topology (only MCTS-DR-betaStar vs all others)
  python Go_comparison_enhanced.py --star-algorithm MCTS-DR-betaStar --games 50

Available algorithms:
  Classical: MCTS, MCTS-IS, MCTS-DR-beta0, MCTS-DR-betaStar, MENTS, BTS, DENTS
  Neural: DR-MCTS-NN, AlphaZero
  MaxMCTS variants: MaxMCTS-lambda<X> (generated from --lambda-values)
        """
    )

    parser.add_argument(
        '--algorithms',
        nargs='+',
        default=None,
        help='Algorithms to compare (default: all available algorithms)'
    )

    parser.add_argument(
        '--game-type',
        type=str,
        choices=['go', 'atari'],
        default='go',
        help='Game type to use: go or atari (default: go)'
    )

    parser.add_argument(
        '--board-size',
        type=int,
        default=5,
        help='Go board size (default: 5, only for Go)'
    )

    parser.add_argument(
        '--atari-width',
        type=int,
        default=7,
        help='Atari game width (default: 7, only for Atari)'
    )

    parser.add_argument(
        '--atari-height',
        type=int,
        default=10,
        help='Atari game height (default: 10, only for Atari)'
    )

    parser.add_argument(
        '--atari-brick-rows',
        type=int,
        default=3,
        help='Number of brick rows in Atari (default: 3, only for Atari)'
    )

    parser.add_argument(
        '--rollouts',
        nargs='+',
        type=int,
        default=[100],
        help='Number of MCTS rollouts per move. Can specify single value or multiple values (default: 100). Example: --rollouts 50 100 200'
    )

    parser.add_argument(
        '--games',
        type=int,
        default=50,
        dest='n_games_per_matchup',
        help='Number of games per matchup (default: 50)'
    )

    parser.add_argument(
        '--lambda-values',
        nargs='+',
        type=float,
        default=[0.0, 0.5],
        help='Lambda values for MaxMCTS variants (default: 0.0 0.5)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Output directory for results (default: results/)'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )

    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip generating plots'
    )

    parser.add_argument(
        '--star-algorithm',
        type=str,
        default=None,
        help='Run star topology: only this algorithm competes against all others (e.g., MCTS-DR-betaStar). Much faster than round-robin.'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device for neural networks (default: cpu)'
    )

    return parser.parse_args()


def get_all_algorithms(lambda_values):
    """Get list of all available algorithms including MaxMCTS variants and neural algorithms"""
    base_algorithms = [
        'MCTS',
        'MCTS-IS',
        'MCTS-DR-beta0',
        'MCTS-DR-betaStar',
        'MCTS-DR-epsilon_greedy',  # Target policy variant
        'MCTS-DR-visit_based',  # Target policy variant
        'MCTS-DR-ucb_based',  # Target policy variant
        'MENTS',
        'BTS',
        'DENTS',
    ]

    # Add Atari-optimized variants if available
    if ATARI_DR_AVAILABLE:
        base_algorithms.extend([
            'MCTS-DR-Atari-beta0',
            'MCTS-DR-Atari-beta1',
            'MCTS-DR-Atari-betaStar',
            'MCTS-DR-Atari-gamma999',
        ])

    # Add neural algorithms if available
    if NEURAL_ALGORITHMS_AVAILABLE:
        base_algorithms.extend(['DR-MCTS-NN', 'AlphaZero'])

    # Add MaxMCTS variants
    maxmcts_algorithms = []
    for lam in lambda_values:
        lam_str = str(lam).replace('.', '')
        maxmcts_algorithms.append(f'MaxMCTS-lambda{lam_str}')

    return base_algorithms + maxmcts_algorithms


def estimate_runtime(algorithms, rollouts_list, games_per_matchup):
    """Estimate tournament runtime based on algorithm types"""
    neural_algos = [algo for algo in algorithms if algo in ['DR-MCTS-NN', 'AlphaZero']]
    classical_algos = [algo for algo in algorithms if algo not in neural_algos]

    print(f"\n⏱️ RUNTIME ESTIMATION:")
    print(f"{'=' * 50}")
    print(f"Classical algorithms: {len(classical_algos)} ({classical_algos})")
    print(f"Neural algorithms: {len(neural_algos)} ({neural_algos})")

    # Calculate matchup breakdown
    n_classical_matchups = len(classical_algos) * (len(classical_algos) - 1) // 2
    n_neural_matchups = len(neural_algos) * (len(neural_algos) - 1) // 2
    n_mixed_matchups = len(classical_algos) * len(neural_algos)

    total_matchups = n_classical_matchups + n_neural_matchups + n_mixed_matchups

    print(f"\nMatchup breakdown per rollout:")
    print(f"  Classical vs Classical: {n_classical_matchups} matchups")
    print(f"  Neural vs Neural: {n_neural_matchups} matchups")
    print(f"  Classical vs Neural: {n_mixed_matchups} matchups")
    print(f"  Total matchups: {total_matchups}")

    # Time estimates (based on your data)
    # Non-neural: ~0.24 min/game
    # Neural: ~2.0 min/game
    classical_time_per_game = 0.24  # minutes
    neural_time_per_game = 2.0  # minutes

    games_per_rollout = total_matchups * games_per_matchup

    # Calculate time per rollout
    classical_games = n_classical_matchups * games_per_matchup
    neural_games = (n_neural_matchups + n_mixed_matchups) * games_per_matchup

    classical_time = classical_games * classical_time_per_game
    neural_time = neural_games * neural_time_per_game
    total_time_per_rollout = classical_time + neural_time

    total_time_hours = (total_time_per_rollout * len(rollouts_list)) / 60

    print(f"\nTime estimates per rollout:")
    print(f"  Classical games: {classical_games} × {classical_time_per_game} min = {classical_time:.1f} min")
    print(f"  Neural games: {neural_games} × {neural_time_per_game} min = {neural_time:.1f} min")
    print(f"  Total per rollout: {total_time_per_rollout:.1f} min ({total_time_per_rollout / 60:.1f} hours)")

    print(f"\nTotal estimated runtime:")
    print(f"  For {len(rollouts_list)} rollout values: {total_time_hours:.1f} hours")

    if total_time_hours > 24:
        print(f"  ⚠️  Warning: Estimated runtime > 24 hours!")
        print(f"  Consider reducing games per matchup or using star topology.")

    return total_time_hours


def main():
    """Run tournament"""
    args = parse_args()

    # Check PyTorch availability for neural networks
    try:
        import torch
        torch_available = True
        if args.device == 'cuda' and not torch.cuda.is_available():
            print("CUDA requested but not available, falling back to CPU")
            args.device = 'cpu'
    except ImportError:
        torch_available = False
        if args.algorithms and any(algo in args.algorithms for algo in ['DR-MCTS-NN', 'AlphaZero']):
            print("Error: PyTorch not available but neural algorithms requested")
            print("Install PyTorch or remove neural algorithms from the list")
            return
        args.device = 'cpu'

    # Get algorithm list
    if args.algorithms:
        # Use specified algorithms
        algorithms = args.algorithms
        # Validate algorithms
        all_valid = get_all_algorithms(args.lambda_values)
        for algo in algorithms:
            if algo not in all_valid:
                print(f"Error: Unknown algorithm '{algo}'")
                print(f"Available algorithms: {all_valid}")
                return
    else:
        # Use all algorithms
        algorithms = get_all_algorithms(args.lambda_values)

    # Update title based on game type
    game_title = "Go" if args.game_type == 'go' else "Atari Breakout"

    print("=" * 60)
    print(f"ENHANCED MCTS Algorithm Comparison on {game_title}")
    print("=" * 60)

    if args.game_type == 'go':
        print(f"Board size: {args.board_size}x{args.board_size}")
    else:
        print(f"Atari dimensions: {args.atari_width}x{args.atari_height}")
        print(f"Brick rows: {args.atari_brick_rows}")

    print(f"Rollout values: {args.rollouts}")
    print(f"Games per matchup (per rollout value): {args.n_games_per_matchup}")
    print(f"Device: {args.device}")

    if args.star_algorithm:
        # Star topology
        n_matchups = len(algorithms) - 1
        print(f"Tournament type: STAR (all vs {args.star_algorithm})")
        print(f"Matchups per rollout value: {n_matchups}")
    else:
        # Round-robin
        n_matchups = len(list(itertools.combinations(algorithms, 2)))
        print(f"Tournament type: Round-robin (all pairs)")
        print(f"Matchups per rollout value: {n_matchups}")

    total_games = n_matchups * args.n_games_per_matchup * len(args.rollouts)
    print(f"Total games (across all rollout values): {total_games}")
    print(f"Lambda values: {args.lambda_values}")
    print(f"Algorithms ({len(algorithms)}):")
    for algo in algorithms:
        algo_type = "🧠" if algo in ['DR-MCTS-NN', 'AlphaZero'] else "🎲"
        print(f"  {algo_type} {algo}")
    print("=" * 60)

    # Estimate runtime
    if not args.star_algorithm:  # Only estimate for full round-robin
        estimate_runtime(algorithms, args.rollouts, args.n_games_per_matchup)

    # Create comparison framework
    comparison = AlgorithmComparison(
        game_type=args.game_type,
        board_size=args.board_size,
        rollouts=args.rollouts,
        n_games_per_matchup=args.n_games_per_matchup,
        debug=args.debug,
        atari_width=args.atari_width,
        atari_height=args.atari_height,
        atari_brick_rows=args.atari_brick_rows,
        device=args.device
    )

    # Run tournament
    results = comparison.run_full_tournament(
        algorithms,
        lambda_values=args.lambda_values,
        star_algorithm=args.star_algorithm
    )

    # Save results
    comparison.save_results(output_dir=args.output_dir)

    # Generate plots unless disabled
    if not args.no_plots:
        comparison.plot_results(output_dir=args.output_dir)

    print("\n" + "=" * 60)
    print("Tournament Complete!")
    print(f"Results saved to {args.output_dir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()