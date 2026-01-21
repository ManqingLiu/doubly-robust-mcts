# game_adapter.py
"""
Optimized Game adapter for MENTS/BTS/DENTS with SmallGo
"""

import numpy as np
import hashlib


class GameAdapter:
    """Optimized adapter to make SmallGo work with MENTS/BTS/DENTS algorithms"""

    def __init__(self, game_instance):
        """
        Initialize adapter with a SmallGo instance

        Args:
            game_instance: Instance of SmallGo from DR-MCTS framework
        """
        self.game = game_instance
        self._state_cache = {}
        self._reward_cache = {}
        self._valid_actions_cache = {}
        self._next_state_cache = {}

    def get_state_hash(self, state):
        """Convert state to hashable representation - OPTIMIZED"""
        if isinstance(state, dict):
            # Use Zobrist hashing if available (much faster)
            if 'zobrist_hash' in state:
                return state['zobrist_hash']

            # Faster hashing using tuple of key elements
            # Instead of converting entire numpy array to string
            board_tuple = tuple(state['board'].flatten()) if isinstance(state['board'], np.ndarray) else tuple(
                state['board'])
            hash_tuple = (
                state['current_player'],
                state['passes'],
                board_tuple,
                state.get('move_count', 0)
            )
            return hash(hash_tuple)
        else:
            # For other state formats
            return hash(str(state))

    def get_valid_actions(self, state):
        """Get list of valid actions from current state - CACHED"""
        state_hash = self.get_state_hash(state)

        if state_hash in self._valid_actions_cache:
            return self._valid_actions_cache[state_hash]

        # Create a temporary game with the given state
        temp_game = self.game.clone()
        temp_game.set_state(state)

        # Get available moves and cache them
        valid_actions = temp_game.available_moves()
        self._valid_actions_cache[state_hash] = valid_actions

        return valid_actions

    def is_terminal(self, state):
        """Check if state is terminal"""
        return self.game.is_terminal(state)

    def get_next_state(self, state, action):
        """Get next state after taking action - CACHED"""
        state_hash = self.get_state_hash(state)
        cache_key = (state_hash, action)

        if cache_key in self._next_state_cache:
            return self._next_state_cache[cache_key]

        next_state = self.game.make_move_from_state(state, action)

        # Only cache if cache size is reasonable
        if len(self._next_state_cache) < 10000:
            self._next_state_cache[cache_key] = next_state

        return next_state

    def get_reward(self, state):
        """Get reward for terminal state - CACHED"""
        state_hash = self.get_state_hash(state)

        if state_hash in self._reward_cache:
            return self._reward_cache[state_hash]

        score = self.game.get_score_from_state(state)

        # Normalize score to [-1, 1] range
        if score > 0:
            reward = 1.0
        elif score < 0:
            reward = -1.0
        else:
            reward = 0.0

        self._reward_cache[state_hash] = reward
        return reward

    def get_immediate_reward(self, state_hash, action):
        """Get immediate reward (0 for non-terminal states in Go)"""
        return 0.0

    def get_current_player(self, state):
        """Get current player"""
        return self.game.get_current_player(state)

    def clear_caches(self):
        """Clear caches to prevent memory issues"""
        if len(self._valid_actions_cache) > 50000:
            self._valid_actions_cache.clear()
        if len(self._next_state_cache) > 50000:
            self._next_state_cache.clear()