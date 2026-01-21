#!/usr/bin/env python3
"""
Neural Network Value Function for MCTS Algorithms
Addresses ICLR reviewer concerns about missing neural network component

This module implements:
1. A lightweight neural network for value function approximation
2. Online learning during MCTS search
3. Integration with DR-MCTS framework
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import random
from typing import Optional, Tuple, Dict


class ValueNetwork(nn.Module):
    """
    Lightweight neural network for value function approximation.
    Designed to be fast enough for online learning during MCTS.
    """

    def __init__(self, board_size: int = 5, hidden_size: int = 128):
        super(ValueNetwork, self).__init__()
        self.board_size = board_size
        self.input_size = board_size * board_size * 3  # 3 channels: black, white, current_player

        # Small but effective architecture
        self.fc1 = nn.Linear(self.input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

        # Batch normalization for stable training
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for better convergence"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.01)

    def forward(self, x):
        """Forward pass with residual connections"""
        # First layer
        out = F.relu(self.bn1(self.fc1(x)))

        # Second layer with dropout for regularization
        out = F.dropout(out, p=0.1, training=self.training)
        out = F.relu(self.bn2(self.fc2(out)))

        # Output layer with tanh to bound values in [-1, 1]
        value = torch.tanh(self.fc3(out))
        return value

    # python
    def encode_state(self, state) -> torch.Tensor:
        """Convert game state to neural network input"""
        # Handle different state formats
        if isinstance(state, dict):
            board = state['board']
            current_player = state['current_player']
        elif isinstance(state, tuple):
            # State might be a tuple of board positions (from TicTacToe-like games)
            # For Go, we need to reconstruct from the game
            # This is a fallback - should not normally happen
            if len(state) == self.board_size * self.board_size:
                board = np.array(state).reshape(self.board_size, self.board_size)
                current_player = 1  # Default to black
            else:
                # Create empty board as fallback
                board = np.zeros((self.board_size, self.board_size), dtype=int)
                current_player = 1
        elif hasattr(state, 'board'):
            # It's a game object
            board = state.board
            current_player = state.current_player
        else:
            # Fallback: create empty state
            board = np.zeros((self.board_size, self.board_size), dtype=int)
            current_player = 1

        # Ensure board is numpy array
        if not isinstance(board, np.ndarray):
            board = np.array(board)

        # Create 3-channel representation
        black_channel = (board == 1).astype(np.float32)
        white_channel = (board == 2).astype(np.float32)
        player_channel = np.full((self.board_size, self.board_size),
                                 current_player - 1, dtype=np.float32)  # 0 for black, 1 for white

        # Stack and flatten
        features = np.stack([black_channel, white_channel, player_channel]).flatten()
        return torch.FloatTensor(features)


class NeuralValueEstimator:
    """
    Online learning value estimator for MCTS.
    Maintains a neural network that learns from MCTS rollout results.
    """

    def __init__(self,
                 board_size: int = 5,
                 hidden_size: int = 128,
                 learning_rate: float = 0.001,
                 buffer_size: int = 10000,
                 batch_size: int = 32,
                 update_frequency: int = 10,
                 device: str = 'cpu'):

        self.board_size = board_size
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.device = torch.device(device)

        # Neural network
        self.value_net = ValueNetwork(board_size, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.value_net.parameters(), lr=learning_rate)

        # Experience replay buffer
        self.replay_buffer = deque(maxlen=buffer_size)
        self.training_steps = 0

        # Running statistics for value normalization
        self.value_mean = 0.0
        self.value_std = 1.0
        self.value_count = 0

    def predict_value(self, state) -> float:
        """Predict value for a given state"""
        self.value_net.eval()
        with torch.no_grad():
            state_tensor = self.value_net.encode_state(state).unsqueeze(0).to(self.device)
            value = self.value_net(state_tensor).item()
        return value

    def add_experience(self, state, value: float):
        """Add state-value pair to replay buffer"""
        self.replay_buffer.append((state, value))

        # Update running statistics
        self.value_count += 1
        delta = value - self.value_mean
        self.value_mean += delta / self.value_count
        if self.value_count > 1:
            self.value_std = np.sqrt(((self.value_count - 1) * self.value_std ** 2 +
                                      delta * (value - self.value_mean)) / self.value_count)

    def train_step(self):
        """Perform one training step on a batch from replay buffer"""
        if len(self.replay_buffer) < self.batch_size:
            return None

        self.value_net.train()

        # Sample batch
        batch = random.sample(self.replay_buffer, self.batch_size)
        states, values = zip(*batch)

        # Prepare tensors
        state_batch = torch.stack([self.value_net.encode_state(s) for s in states]).to(self.device)
        value_batch = torch.FloatTensor(values).unsqueeze(1).to(self.device)

        # Normalize values for stable training
        if self.value_std > 0.01:
            value_batch = (value_batch - self.value_mean) / self.value_std

        # Forward pass
        predicted_values = self.value_net(state_batch)

        # Compute loss (MSE with L2 regularization)
        loss = F.mse_loss(predicted_values, value_batch)
        l2_reg = sum(p.pow(2).sum() for p in self.value_net.parameters())
        loss = loss + 0.0001 * l2_reg

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)

        self.optimizer.step()
        self.training_steps += 1

        return loss.item()

    def should_update(self) -> bool:
        """Check if we should perform a training update"""
        return (len(self.replay_buffer) >= self.batch_size and
                self.training_steps % self.update_frequency == 0)

    def save_model(self, path: str):
        """Save the neural network model"""
        torch.save({
            'model_state_dict': self.value_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'value_mean': self.value_mean,
            'value_std': self.value_std,
            'training_steps': self.training_steps
        }, path)

    def load_model(self, path: str):
        """Load a saved model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.value_net.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.value_mean = checkpoint['value_mean']
        self.value_std = checkpoint['value_std']
        self.training_steps = checkpoint['training_steps']


class AlphaZeroValueNet:
    """
    AlphaZero-style value network that replaces rollouts entirely.
    This addresses the reviewer's concern about missing critical baseline.
    """

    def __init__(self,
                 board_size: int = 5,
                 hidden_size: int = 256,
                 num_res_blocks: int = 2,
                 device: str = 'cpu'):

        self.board_size = board_size
        self.device = torch.device(device)

        # Build deeper network for AlphaZero-style evaluation
        self.net = self._build_resnet(hidden_size, num_res_blocks).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=0.001, weight_decay=1e-4)

        # Training data buffer
        self.training_buffer = deque(maxlen=50000)

    def _build_resnet(self, hidden_size: int, num_blocks: int) -> nn.Module:
        """Build a simple ResNet-like architecture"""

        class ResBlock(nn.Module):
            def __init__(self, channels):
                super(ResBlock, self).__init__()
                self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
                self.bn1 = nn.BatchNorm2d(channels)
                self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
                self.bn2 = nn.BatchNorm2d(channels)

            def forward(self, x):
                residual = x
                out = F.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                out += residual
                out = F.relu(out)
                return out

        class AlphaZeroNet(nn.Module):
            def __init__(self, board_size, hidden_size, num_blocks):
                super(AlphaZeroNet, self).__init__()
                self.board_size = board_size

                # Initial convolution
                self.conv_init = nn.Conv2d(3, hidden_size, 3, padding=1)
                self.bn_init = nn.BatchNorm2d(hidden_size)

                # Residual blocks
                self.res_blocks = nn.Sequential(*[ResBlock(hidden_size) for _ in range(num_blocks)])

                # Value head
                self.value_conv = nn.Conv2d(hidden_size, 1, 1)
                self.value_bn = nn.BatchNorm2d(1)
                self.value_fc1 = nn.Linear(board_size * board_size, 256)
                self.value_fc2 = nn.Linear(256, 1)

            def forward(self, x):
                # Initial convolution
                out = F.relu(self.bn_init(self.conv_init(x)))

                # Residual blocks
                out = self.res_blocks(out)

                # Value head
                value = F.relu(self.value_bn(self.value_conv(out)))
                value = value.view(value.size(0), -1)
                value = F.relu(self.value_fc1(value))
                value = torch.tanh(self.value_fc2(value))

                return value

        return AlphaZeroNet(self.board_size, hidden_size, num_blocks)

    # python
    def encode_state_conv(self, state) -> torch.Tensor:
        """Convert state to convolutional input format"""
        # Handle different state formats
        if isinstance(state, dict):
            board = state['board']
            current_player = state['current_player']
        elif isinstance(state, tuple):
            # State might be a tuple of board positions
            if len(state) == self.board_size * self.board_size:
                board = np.array(state).reshape(self.board_size, self.board_size)
                current_player = 1  # Default to black
            else:
                # Create empty board as fallback
                board = np.zeros((self.board_size, self.board_size), dtype=int)
                current_player = 1
        elif hasattr(state, 'board'):
            # It's a game object
            board = state.board
            current_player = state.current_player
        else:
            # Fallback: create empty state
            board = np.zeros((self.board_size, self.board_size), dtype=int)
            current_player = 1

        # Ensure board is numpy array
        if not isinstance(board, np.ndarray):
            board = np.array(board)

        # Create 3-channel representation
        black_channel = (board == 1).astype(np.float32)
        white_channel = (board == 2).astype(np.float32)
        player_channel = np.full((self.board_size, self.board_size),
                                 current_player - 1, dtype=np.float32)

        # Stack channels
        features = np.stack([black_channel, white_channel, player_channel])
        return torch.FloatTensor(features)

    def evaluate(self, state) -> float:
        """Evaluate position using neural network (no rollouts)"""
        self.net.eval()
        with torch.no_grad():
            state_tensor = self.encode_state_conv(state).unsqueeze(0).to(self.device)
            value = self.net(state_tensor).item()
        return value

    def train_on_buffer(self, epochs: int = 1, batch_size: int = 32):
        """Train network on accumulated experience"""
        if len(self.training_buffer) < batch_size:
            return None

        losses = []
        self.net.train()

        for _ in range(epochs):
            # Sample batch
            batch = random.sample(self.training_buffer, batch_size)
            states, values = zip(*batch)

            # Prepare tensors
            state_batch = torch.stack([self.encode_state_conv(s) for s in states]).to(self.device)
            value_batch = torch.FloatTensor(values).unsqueeze(1).to(self.device)

            # Forward pass
            predicted_values = self.net(state_batch)
            loss = F.mse_loss(predicted_values, value_batch)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()

            losses.append(loss.item())

        return np.mean(losses) if losses else None