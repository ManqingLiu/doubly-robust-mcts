import json
import re
import random
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from datasets import load_dataset
from openai import OpenAI
import os


class GSM8KEnvironment:
    """Environment wrapper for GSM8K math reasoning tasks with LLM integration"""

    def __init__(self, dataset_split='test', max_steps=20, llm_model='gpt-4o-mini'):
        self.dataset = load_dataset("gsm8k", "main")[dataset_split]
        self.max_steps = max_steps
        self.current_problem = None
        self.current_question = None
        self.correct_answer = None
        self.reasoning_chain = []
        self.step_count = 0
        self.done = False
        self.llm_model = llm_model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        # print API key for debugging
        print(f"Using OpenAI API Key: {os.getenv('OPENAI_API_KEY')}")

        # Add token tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def get_token_usage(self):
        """Return token usage statistics"""
        return {
            "input": self.total_input_tokens,
            "output": self.total_output_tokens
        }

    def reset_token_usage(self):
        """Reset token counters"""
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def reset(self, problem_idx=None):
        """Reset environment with a new problem"""
        if problem_idx is None:
            problem_idx = random.randint(0, len(self.dataset) - 1)

        problem = self.dataset[problem_idx]
        self.current_question = problem['question']
        self.correct_answer = self._extract_answer(problem['answer'])
        self.reasoning_chain = []
        self.step_count = 0
        self.done = False

        # Initial observation
        obs = {
            'question': self.current_question,
            'reasoning_chain': [],
            'current_step': 0
        }

        valid_actions = self._get_valid_actions()
        return obs, valid_actions

    def _extract_answer(self, answer_text):
        """Extract numerical answer from GSM8K answer text"""
        # GSM8K answers typically end with #### NUMBER
        match = re.search(r'#### (\d+(?:\.\d+)?)', answer_text)
        if match:
            return float(match.group(1))

        # Fallback: look for numbers in the text
        numbers = re.findall(r'\d+(?:\.\d+)?', answer_text)
        if numbers:
            return float(numbers[-1])

        return None

    def _get_valid_actions(self):
        """Get valid reasoning actions for current state"""
        if self.done:
            return []

        # Don't allow provide_final_answer until we've done some reasoning
        if self.step_count == 0:
            return [
                "identify_key_information",
                "set_up_equation",
                "perform_calculation",
                "break_down_problem",
                "check_intermediate_result"
            ]

        return [
            "identify_key_information",
            "set_up_equation",
            "perform_calculation",
            "break_down_problem",
            "check_intermediate_result",
            "provide_final_answer"
        ]

    def _execute_reasoning_action(self, action):
        """Use LLM to execute the reasoning action and generate actual mathematical work"""

        # Build context from reasoning chain
        context = f"Question: {self.current_question}\n\n"
        if self.reasoning_chain:
            context += "Work so far:\n"
            for step in self.reasoning_chain:
                context += f"Step {step['step']}: {step['reasoning']}\n"
            context += "\n"

        # Create action-specific prompts
        action_prompts = {
            "identify_key_information": "Identify and list the key numbers and relationships in this problem. What information is given and what needs to be found?",
            "set_up_equation": "Based on the information identified, set up the mathematical equation(s) needed to solve this problem. Show the equation clearly.",
            "perform_calculation": "Perform the necessary calculations step by step. Show your work clearly.",
            "break_down_problem": "Break this problem into smaller, manageable sub-problems. List each sub-problem that needs to be solved.",
            "check_intermediate_result": "Check if the current calculations and reasoning make sense. Verify the intermediate results.",
            "provide_final_answer": "Based on all the work above, provide the final numerical answer to the problem. State it clearly as a single number."
        }

        prompt = f"{context}Now, {action_prompts.get(action, 'Continue solving the problem.')}\n\nProvide a clear, concise response:"

        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system",
                     "content": "You are a math tutor solving problems step by step. Be precise and show your work clearly."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=2049
            )

            # TRACK TOKENS HERE
            if hasattr(response, 'usage'):
                self.total_input_tokens += response.usage.prompt_tokens
                self.total_output_tokens += response.usage.completion_tokens

            reasoning_text = response.choices[0].message.content.strip()
            return reasoning_text

        except Exception as e:
            print(f"Error calling LLM: {e}")
            return f"[Error executing {action}]"

    def step(self, action):
        """Execute action and return new state"""
        if self.done:
            return self._get_observation(), 0, True, self.reasoning_chain, []

        self.step_count += 1

        # Execute the action using LLM to generate actual reasoning
        reasoning_text = self._execute_reasoning_action(action)

        # Add to reasoning chain with actual reasoning
        self.reasoning_chain.append({
            'step': self.step_count,
            'action': action,
            'reasoning': reasoning_text
        })

        # Check for termination conditions
        reward = 0
        if action == "provide_final_answer" or self.step_count >= self.max_steps:
            # Evaluate the final answer
            predicted_answer = self._extract_predicted_answer()
            if predicted_answer is not None and abs(predicted_answer - self.correct_answer) < 1e-6:
                reward = 10  # Success
            else:
                reward = -1  # Failure
            self.done = True
        else:
            # Small step penalty to encourage efficiency
            reward = -0.1

        obs = self._get_observation()
        valid_actions = self._get_valid_actions()

        return obs, reward, self.done, self.reasoning_chain, valid_actions

    def _get_observation(self):
        """Get current observation"""
        return {
            'question': self.current_question,
            'reasoning_chain': self.reasoning_chain.copy(),
            'current_step': self.step_count,
            'done': self.done
        }

    def _extract_predicted_answer(self):
        """Extract predicted numerical answer from reasoning chain"""
        # Look through the entire reasoning chain for numbers
        for step in reversed(self.reasoning_chain):
            reasoning = step.get('reasoning', '')

            # For final answer action, look for explicit answer statements
            if step.get('action') == 'provide_final_answer':
                # Look for patterns like "answer is X", "= X", "X is the answer"
                patterns = [
                    r'answer\s*(?:is|:)\s*(\d+(?:\.\d+)?)',
                    r'=\s*(\d+(?:\.\d+)?)\s*(?:$|\.|,|\s)',
                    r'(\d+(?:\.\d+)?)\s*(?:is|are)\s*the\s*answer',
                    r'final\s*answer\s*(?:is|:)\s*(\d+(?:\.\d+)?)',
                    r'therefore\s*(?:,|\s)\s*(\d+(?:\.\d+)?)'
                ]

                for pattern in patterns:
                    match = re.search(pattern, reasoning, re.IGNORECASE)
                    if match:
                        try:
                            return float(match.group(1))
                        except ValueError:
                            continue

            # General number extraction as fallback
            numbers = re.findall(r'\b\d+(?:\.\d+)?\b', reasoning)
            if numbers and step.get('action') in ['perform_calculation', 'provide_final_answer']:
                try:
                    # Return the last number found in calculation/answer steps
                    return float(numbers[-1])
                except ValueError:
                    continue

        return None

    def get_state_text(self):
        """Get text representation of current state"""
        text = f"Question: {self.current_question}\n\n"
        text += "Reasoning so far:\n"
        for step in self.reasoning_chain:
            text += f"Step {step['step']} ({step['action']}): {step['reasoning']}\n"
        return text

    def get_action_text(self, action):
        """Convert action to text description"""
        action_descriptions = {
            "identify_key_information": "Identify the key information and numbers in the problem",
            "set_up_equation": "Set up an equation or mathematical relationship",
            "perform_calculation": "Perform a mathematical calculation",
            "break_down_problem": "Break the problem into smaller sub-problems",
            "check_intermediate_result": "Check if the current result makes sense",
            "provide_final_answer": "Provide the final numerical answer"
        }
        return action_descriptions.get(action, action)


class GSM8KMCTS:
    """MCTS wrapper for GSM8K environment"""

    def __init__(self, env, llm_model, args):
        self.env = env
        self.llm_model = llm_model
        self.args = args
        self.goal_spec = None
        self.task_goal = None
        self.history = []
        # Store the initial problem state for resetting
        self.initial_problem_idx = None

    def reset(self, problem_idx=None):
        """Reset for new problem"""
        self.initial_problem_idx = problem_idx
        obs, valid_actions = self.env.reset(problem_idx)
        self.history = []
        return obs, valid_actions

    def get_goal(self):
        """Get goal description for current problem"""
        return f"Solve this math problem step by step and find the numerical answer: {self.env.current_question}"

    def get_valid_action(self, obs):
        """Get valid actions for current state"""
        return self.env._get_valid_actions()

    def step(self, action):
        """Execute action in environment"""
        obs, reward, done, history, valid_actions = self.env.step(action)
        self.history = history
        return obs, reward, done, history, valid_actions

    def get_observations_text(self):
        """Get text observation for LLM"""
        return self.env.get_state_text()

    def check_progress(self, state, goal_spec):
        """Check if problem is solved correctly"""
        if not self.env.done:
            return 0

        predicted_answer = self.env._extract_predicted_answer()
        if predicted_answer is not None and abs(predicted_answer - self.env.correct_answer) < 1e-6:
            return 10
        return -1

    def reset_to_state(self, history_snapshot):
        """Reset environment to a specific state (for MCTS simulation)"""
        # Reset to initial problem
        self.env.reset(self.initial_problem_idx)

        # Replay actions to reach the desired state
        for step in history_snapshot:
            if 'action' in step:
                self.env.step(step['action'])

        self.history = self.env.reasoning_chain.copy()

        obs = self.env._get_observation()
        valid_actions = self.env._get_valid_actions()
        return obs, valid_actions