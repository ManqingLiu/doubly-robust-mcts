import json
import random
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from datasets import load_dataset


class MMLUEnvironment:
    """Environment wrapper for MMLU reasoning tasks"""

    def __init__(self, dataset_split='test', subject='all', max_steps=10):
        self.max_steps = max_steps
        self.subject = subject

        # Load MMLU dataset
        if subject == 'all':
            # Load a subset of subjects for efficiency
            self.subjects = ['abstract_algebra', 'anatomy', 'astronomy', 'business_ethics',
                             'clinical_knowledge', 'computer_security', 'econometrics', 'geography']
        else:
            self.subjects = [subject] if isinstance(subject, str) else subject

        self.datasets = {}
        for subj in self.subjects:
            try:
                self.datasets[subj] = load_dataset("cais/mmlu", subj)[dataset_split]
            except:
                print(f"Warning: Could not load subject {subj}")

        self.current_problem = None
        self.current_question = None
        self.current_choices = None
        self.correct_answer = None
        self.current_subject = None
        self.reasoning_chain = []
        self.step_count = 0
        self.done = False

    def reset(self, problem_idx=None, subject=None):
        """Reset environment with a new problem"""
        # Select subject
        if subject is None:
            self.current_subject = random.choice(list(self.datasets.keys()))
        else:
            self.current_subject = subject

        dataset = self.datasets[self.current_subject]

        # Select problem
        if problem_idx is None:
            problem_idx = random.randint(0, len(dataset) - 1)

        problem = dataset[problem_idx]
        self.current_question = problem['question']
        self.current_choices = problem['choices']
        self.correct_answer = problem['answer']  # 0, 1, 2, or 3
        self.reasoning_chain = []
        self.step_count = 0
        self.done = False

        # Initial observation
        obs = {
            'question': self.current_question,
            'choices': self.current_choices,
            'subject': self.current_subject,
            'reasoning_chain': [],
            'current_step': 0
        }

        valid_actions = self._get_valid_actions()
        return obs, valid_actions

    def _get_valid_actions(self):
        """Get valid reasoning actions for current state"""
        if self.done:
            return []

        actions = []

        # Reasoning step actions
        actions.extend([
            "analyze_question",
            "eliminate_wrong_choices",
            "apply_domain_knowledge",
            "compare_remaining_options",
            "verify_reasoning"
        ])

        # Answer selection actions
        actions.extend([
            "choose_A",
            "choose_B",
            "choose_C",
            "choose_D"
        ])

        return actions

    def step(self, action):
        """Execute action and return new state"""
        if self.done:
            return self._get_observation(), 0, True, self.reasoning_chain, []

        self.step_count += 1

        # Add action to reasoning chain
        reasoning_text = self._generate_reasoning_text(action)
        self.reasoning_chain.append({
            'step': self.step_count,
            'action': action,
            'reasoning': reasoning_text
        })

        # Check for termination
        reward = 0
        if action.startswith("choose_") or self.step_count >= self.max_steps:
            # Extract predicted answer
            if action.startswith("choose_"):
                predicted_answer = ord(action.split("_")[1]) - ord("A")  # Convert A,B,C,D to 0,1,2,3
            else:
                # If max steps reached without choice, random guess
                predicted_answer = random.randint(0, 3)

            # Evaluate answer
            if predicted_answer == self.correct_answer:
                reward = 10  # Success
            else:
                reward = -1  # Failure
            self.done = True

        obs = self._get_observation()
        valid_actions = self._get_valid_actions()

        return obs, reward, self.done, self.reasoning_chain, valid_actions

    def _generate_reasoning_text(self, action):
        """Generate reasoning text for an action"""
        action_templates = {
            "analyze_question": f"Let me carefully analyze what this question is asking about {self.current_subject}.",
            "eliminate_wrong_choices": "I'll eliminate choices that are clearly incorrect based on my analysis.",
            "apply_domain_knowledge": f"Applying my knowledge of {self.current_subject} to this problem.",
            "compare_remaining_options": "Comparing the remaining viable options to determine the best answer.",
            "verify_reasoning": "Let me double-check my reasoning to ensure I haven't made any errors.",
            "choose_A": f"Based on my analysis, I choose A: {self.current_choices[0]}",
            "choose_B": f"Based on my analysis, I choose B: {self.current_choices[1]}",
            "choose_C": f"Based on my analysis, I choose C: {self.current_choices[2]}",
            "choose_D": f"Based on my analysis, I choose D: {self.current_choices[3]}"
        }
        return action_templates.get(action, f"Performing action: {action}")

    def _get_observation(self):
        """Get current observation"""
        return {
            'question': self.current_question,
            'choices': self.current_choices,
            'subject': self.current_subject,
            'reasoning_chain': self.reasoning_chain.copy(),
            'current_step': self.step_count,
            'done': self.done
        }

    def get_state_text(self):
        """Get text representation of current state"""
        text = f"Subject: {self.current_subject.replace('_', ' ').title()}\n\n"
        text += f"Question: {self.current_question}\n\n"
        text += "Choices:\n"
        for i, choice in enumerate(self.current_choices):
            text += f"{chr(65 + i)}. {choice}\n"
        text += "\nReasoning so far:\n"
        for step in self.reasoning_chain:
            text += f"Step {step['step']}: {step['reasoning']}\n"
        return text

    def get_action_text(self, action):
        """Convert action to text description"""
        action_descriptions = {
            "analyze_question": "Carefully analyze what the question is asking",
            "eliminate_wrong_choices": "Eliminate choices that are clearly incorrect",
            "apply_domain_knowledge": "Apply domain-specific knowledge to the problem",
            "compare_remaining_options": "Compare the remaining viable options",
            "verify_reasoning": "Verify and double-check the reasoning",
            "choose_A": f"Choose A: {self.current_choices[0] if self.current_choices else 'A'}",
            "choose_B": f"Choose B: {self.current_choices[1] if self.current_choices else 'B'}",
            "choose_C": f"Choose C: {self.current_choices[2] if self.current_choices else 'C'}",
            "choose_D": f"Choose D: {self.current_choices[3] if self.current_choices else 'D'}"
        }
        return action_descriptions.get(action, action)


class MMLUMCTS:
    """MCTS wrapper for MMLU environment"""

    def __init__(self, env, llm_model, args):
        self.env = env
        self.llm_model = llm_model
        self.args = args
        self.goal_spec = None
        self.task_goal = None
        self.history = []

    def reset(self, problem_idx=None, subject=None):
        """Reset for new problem"""
        obs, valid_actions = self.env.reset(problem_idx, subject)
        self.history = []
        return obs, valid_actions

    def get_goal(self):
        """Get goal description for current problem"""
        return f"Answer this {self.env.current_subject.replace('_', ' ')} question correctly: {self.env.current_question}"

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

        # Check if last action was a correct choice
        if self.history:
            last_action = self.history[-1]['action']
            if last_action.startswith('choose_'):
                predicted_answer = ord(last_action.split("_")[1]) - ord("A")
                if predicted_answer == self.env.correct_answer:
                    return 10
        return 0