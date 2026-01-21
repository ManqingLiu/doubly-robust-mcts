from openai import OpenAI
import numpy as np
import os
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers import util as st_utils
import json
import time
import random
import backoff

LAMBDA = 0.5


@backoff.on_exception(backoff.expo, Exception)
def completions_with_backoff(model, **kwargs):
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY")
    )
    return client.chat.completions.create(**kwargs)


class ReasoningLLMPolicy:
    """LLM Policy adapted for reasoning tasks like GSM8K and MMLU"""

    def __init__(self, device, model='gpt-4o-mini', task_type='gsm8k'):
        self.device = device
        self.model = model
        self.task_type = task_type
        self.sampling_params = {
            "max_tokens": 150,
            "temperature": 0.7,
            "top_p": 0.9,
            "n": 5,
            "presence_penalty": 0.3,
            "frequency_penalty": 0.3,
            "stop": ['\n\n']
        }

        # Task-specific prompts
        if task_type == 'gsm8k':
            self.prompt_begin = self._get_gsm8k_prompt()
        elif task_type == 'mmlu':
            self.prompt_begin = self._get_mmlu_prompt()
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        self.translation_lm = SentenceTransformer('stsb-roberta-large').to(self.device)
        self.prompt_buffer = {}
        self.token_usage = {"input": 0, "output": 0}

    def _get_gsm8k_prompt(self):
        return """You are solving a math word problem step by step. You need to reason through the problem systematically.

Available reasoning actions:
- identify_key_information: Identify the key numbers and relationships in the problem
- set_up_equation: Set up mathematical equations or relationships
- perform_calculation: Perform specific calculations
- break_down_problem: Break complex problems into simpler sub-problems  
- check_intermediate_result: Verify intermediate calculations make sense
- provide_final_answer: Give the final numerical answer

Example:
Question: Sarah has 24 apples. She gives away 1/3 of them to her friends and then buys 12 more apples. How many apples does she have now?

Previous actions: identify_key_information
Current reasoning: Sarah starts with 24 apples. She gives away 1/3 of them, which is 24 ÷ 3 = 8 apples.
Next best action: perform_calculation

Now help with the following problem:"""

    def _get_mmlu_prompt(self):
        return """You are answering a multiple choice question systematically. Reason through the options carefully.

Available reasoning actions:
- analyze_question: Carefully analyze what the question is asking
- eliminate_wrong_choices: Eliminate options that are clearly incorrect
- apply_domain_knowledge: Apply relevant knowledge to the problem
- compare_remaining_options: Compare viable options to find the best
- verify_reasoning: Double-check your reasoning process
- choose_A, choose_B, choose_C, choose_D: Select your final answer

Example:
Question: Which of the following is the capital of France?
A) London  B) Berlin  C) Paris  D) Madrid
Subject: Geography

Previous actions: analyze_question
Current reasoning: This is asking for the capital city of France, which is a basic geography fact.
Next best action: apply_domain_knowledge

Now help with the following problem:"""

    def track_token_usage(self, response):
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        self.token_usage["input"] += input_tokens
        self.token_usage["output"] += output_tokens

    def reset_token_usage(self):
        self.token_usage = {"input": 0, "output": 0}

    def get_token_usage(self):
        return self.token_usage

    def find_most_similar(self, query_str, corpus_embedding):
        query_embedding = self.translation_lm.encode(query_str, convert_to_tensor=True,
                                                     device=self.device, show_progress_bar=False)
        cos_scores = st_utils.pytorch_cos_sim(query_embedding, corpus_embedding)[0].detach().cpu().numpy()
        most_similar_idx = np.argmax(cos_scores)
        return most_similar_idx

    def calculate_emperical_prob(self, history, observation, valid_action_list, instruction,
                                 done_reward, step_reward, discount_factor):
        """Calculate empirical probability distribution over actions"""
        if not isinstance(observation, str):
            observation = self.get_observation_text(observation)

        # Convert history to text
        if len(history) > 0:
            hist_text = [f"Step {i + 1}: {step.get('action', '')}" for i, step in enumerate(history)]
        else:
            hist_text = []

        # Create embeddings for valid actions
        valid_action_embedding = self.translation_lm.encode(valid_action_list, convert_to_tensor=True,
                                                            show_progress_bar=False, device=self.device)

        # Generate reasoning prompt
        task_prompt = self._create_reasoning_prompt(instruction, observation, hist_text)

        # Get LLM suggestions
        samples, num_steps, is_done = self.ground_actions(task_prompt, valid_action_embedding, valid_action_list)

        if samples is None:
            # Fallback to uniform distribution
            return np.ones(len(valid_action_list)) / len(valid_action_list), 0

        # Calculate predicted value
        pred_value = self.trivial_pred_value_function(history, num_steps, is_done, done_reward,
                                                      step_reward, discount_factor)

        # Count action occurrences
        action_count = {}
        for action in samples:
            if action not in action_count:
                action_count[action] = 0
            action_count[action] += 1

        # Create probability distribution
        empirical_prob = []
        for action in valid_action_list:
            if action in action_count:
                empirical_prob.append(LAMBDA * action_count[action] / len(samples) +
                                      (1 - LAMBDA) / len(valid_action_list))
            else:
                empirical_prob.append((1 - LAMBDA) / len(valid_action_list))

        return np.array(empirical_prob), pred_value

    def _create_reasoning_prompt(self, instruction, observation, history):
        """Create reasoning prompt for the LLM"""
        prompt = f"{self.prompt_begin}\n\n"
        prompt += f"Problem: {instruction}\n\n"
        prompt += f"Current state: {observation}\n\n"

        if history:
            prompt += f"Previous actions: {', '.join(history)}\n\n"
        else:
            prompt += "Previous actions: None\n\n"

        prompt += "What is the most logical next action to take?"
        return prompt

    def ground_actions(self, task_prompt, valid_action_embedding, valid_actions):
        """Generate and ground actions using LLM"""
        try_times = 0
        while try_times < 10:
            try:
                samples = self.query_llm(task_prompt)
                break
            except Exception as e:
                try_times += 1
                time.sleep(5)
                if try_times >= 10:
                    print(f"Failed to get LLM response after 10 tries: {e}")
                    return None, None, None

        actions = []
        num_of_steps = []
        is_done = []

        for sample in samples:
            if not sample:  # Skip empty samples
                continue

            # Find most similar valid action
            most_similar_idx = self.find_most_similar(sample[0], valid_action_embedding)

            # Check if reasoning chain suggests completion
            if any(word in sample[-1].lower() for word in ["done", "final", "answer", "complete"]):
                is_done.append(True)
            else:
                is_done.append(False)

            num_of_steps.append(len(sample))
            translated_action = valid_actions[most_similar_idx]
            actions.append(translated_action)

        return actions, num_of_steps, is_done

    def query_llm(self, task_prompt):
        """Query LLM with reasoning prompt"""
        if task_prompt in self.prompt_buffer:
            return self.prompt_buffer[task_prompt]

        response = completions_with_backoff(
            model=self.model,
            messages=[{
                "role": "system",
                "content": task_prompt,
            }],
            **self.sampling_params
        )

        self.track_token_usage(response)

        # Parse responses
        generated_samples = []
        for i in range(self.sampling_params['n']):
            if i < len(response.choices):
                content = response.choices[i].message.content.strip()
                # Split into reasoning steps
                steps = [step.strip() for step in content.split('.') if step.strip()]
                generated_samples.append(steps)
            else:
                generated_samples.append([])

        self.prompt_buffer[task_prompt] = generated_samples
        return generated_samples

    def get_observation_text(self, obs):
        """Convert observation to text"""
        if isinstance(obs, dict):
            if 'question' in obs:
                text = f"Question: {obs['question']}\n"
                if 'choices' in obs:
                    text += "Choices:\n"
                    for i, choice in enumerate(obs['choices']):
                        text += f"{chr(65 + i)}. {choice}\n"
                if 'reasoning_chain' in obs:
                    text += "Current reasoning:\n"
                    for step in obs['reasoning_chain']:
                        text += f"- {step.get('reasoning', '')}\n"
                return text
        return str(obs)

    def act(self, history, observation, valid_action_list, instruction):
        """Select single action (for direct policy use)"""
        probs, _ = self.calculate_emperical_prob(history, observation, valid_action_list,
                                                 instruction, 10, 0, 0.95)
        # Sample action based on probabilities
        action_idx = np.random.choice(len(valid_action_list), p=probs)
        return valid_action_list[action_idx]

    def trivial_pred_value_function(self, history, num_of_steps, is_done, done_reward, step_reward, discount_factor):
        """Simple value function for predicted returns"""
        pred_value_functions = []
        for i in range(len(num_of_steps)):
            value = 0
            for j in range(num_of_steps[i]):
                value += step_reward * (discount_factor ** j)
            if is_done[i]:
                value += done_reward * (discount_factor ** num_of_steps[i])
            pred_value_functions.append(value)

        if pred_value_functions:
            return sum(pred_value_functions) / len(pred_value_functions)
        return 0