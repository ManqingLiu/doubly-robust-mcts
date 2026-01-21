# gsm8k_game_adapter.py
"""
Adapter to make GSM8K environment compatible with MENTS/BTS/DENTS algorithms
"""

import hashlib
import json
import copy


class GSM8KGameAdapter:
    """Adapts GSM8K environment to the game interface expected by MENTS/BTS/DENTS"""

    def __init__(self, env_wrapper):
        """
        Initialize adapter with GSM8K environment wrapper
        Args:
            env_wrapper: GSM8KMCTS instance
        """
        self.env_wrapper = env_wrapper
        self.env = env_wrapper.env

        # Cache for state hashes
        self.state_cache = {}

        # Store initial state for resetting
        self.initial_obs = None
        self.initial_valid_actions = None

    def reset(self, problem_idx=None):
        """Reset the environment"""
        obs, valid_actions = self.env_wrapper.reset(problem_idx)
        self.initial_obs = obs
        self.initial_valid_actions = valid_actions
        return self._create_state(obs, [], False)

    def _create_state(self, obs, history, done):
        """Create a state representation"""
        return {
            'observation': obs,
            'history': history.copy() if history else [],
            'done': done,
            'step_count': len(history)
        }

    def get_state_hash(self, state):
        """Get unique hash for a state"""
        # Create a unique string representation
        if isinstance(state, dict):
            state_str = json.dumps({
                'step_count': state.get('step_count', 0),
                'done': state.get('done', False),
                'history_len': len(state.get('history', [])),
                # Include action sequence for uniqueness
                'actions': [step.get('action', '') for step in state.get('history', [])]
            }, sort_keys=True)
        else:
            state_str = str(state)

        # Return hash
        return hashlib.md5(state_str.encode()).hexdigest()

    def get_valid_actions(self, state):
        """Get valid actions for current state"""
        if state['done']:
            return []

        # Reconstruct environment state
        self._restore_env_state(state)
        return self.env._get_valid_actions()

    def get_next_state(self, state, action):
        """Get next state after taking action"""
        # Save current environment state
        saved_state = self._save_env_state()

        # Restore to the given state
        self._restore_env_state(state)

        # Take action
        obs, reward, done, history, valid_actions = self.env_wrapper.step(action)

        # Create new state
        next_state = self._create_state(obs, history, done)

        # Restore original environment state
        self._load_env_state(saved_state)

        return next_state

    def is_terminal(self, state):
        """Check if state is terminal"""
        return state.get('done', False) or state.get('step_count', 0) >= self.env.max_steps

    def get_reward(self, state):
        """Get reward for terminal state"""
        if not self.is_terminal(state):
            return 0

        # Restore environment to this state
        self._restore_env_state(state)

        # Extract predicted answer and check
        predicted_answer = self.env._extract_predicted_answer()
        if predicted_answer is not None and abs(predicted_answer - self.env.correct_answer) < 1e-6:
            return 10  # Success
        else:
            return -1  # Failure

    def get_immediate_reward(self, node, action):
        """Get immediate reward for taking action from node
        For GSM8K, we use small step penalties to encourage efficiency"""
        return -0.1  # Small penalty per step

    def _save_env_state(self):
        """Save current environment state"""
        return {
            'reasoning_chain': copy.deepcopy(self.env.reasoning_chain),
            'step_count': self.env.step_count,
            'done': self.env.done
        }

    def _load_env_state(self, saved_state):
        """Load saved environment state"""
        self.env.reasoning_chain = copy.deepcopy(saved_state['reasoning_chain'])
        self.env.step_count = saved_state['step_count']
        self.env.done = saved_state['done']

    def _restore_env_state(self, state):
        """Restore environment to match the given state"""
        # Reset to initial state
        self.env.reset(self.env_wrapper.initial_problem_idx)

        # Replay actions from history
        for step in state.get('history', []):
            if 'action' in step:
                # Execute action without going through wrapper
                self.env.step(step['action'])


class BoltzmannAgent:
    """Wrapper to make MENTS/BTS/DENTS algorithms compatible with the evaluation framework"""

    def __init__(self, algorithm_class, env_wrapper, args):
        """
        Initialize Boltzmann agent
        Args:
            algorithm_class: MENTS, BTS, or DENTS class
            env_wrapper: GSM8KMCTS instance
            args: Command line arguments
        """
        self.env_wrapper = env_wrapper
        self.args = args

        # Create game adapter
        self.game = GSM8KGameAdapter(env_wrapper)

        # Initialize the algorithm
        self.algorithm = algorithm_class(
            game=self.game,
            rollouts=args.simulation_num,
            c=args.exploration_constant,
            alpha=args.temperature,  # Use temperature as alpha
            epsilon=1.0  # Default epsilon for exploration
        )

        # For DENTS, set beta_init
        if hasattr(self.algorithm, 'beta_init'):
            self.algorithm.beta_init = args.beta_base

    def search(self, observation, history, cur_depth, valid_actions, done):
        """
        Search for best action (compatible with ReasoningMCTSAgent interface)
        """
        # Create state representation
        state = self.game._create_state(observation, history, done)

        # Run MCTS search
        best_action = self.algorithm.search(state)

        return best_action if best_action is not None else valid_actions[0]