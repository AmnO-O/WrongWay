"""PyTorch Dual-Head ResNet Architecture for Quoridor.

Input: (B, 8, 9, 9) board tensor in canonical perspective.
Outputs:
- Policy logits: (B, 209) distribution over discrete actions.
- Value scalar: (B, 1) in range [-1, +1] evaluating position win probability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ACTIONS = 209  # 81 pawn destinations + 64 H walls + 64 V walls


class ResidualBlock(nn.Module):
    """Standard ResNet block with Batch Normalization."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class QuoridorNet(nn.Module):
    """Dual-head AlphaZero network for Quoridor."""
    def __init__(self, in_channels: int = 8, hidden_dim: int = 64, num_res_blocks: int = 3):
        super().__init__()
        
        # Initial Convolution
        self.conv_in = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(hidden_dim)
        
        # Residual Backbone
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_res_blocks)
        ])
        
        # Policy Head (π)
        self.policy_conv = nn.Conv2d(hidden_dim, 8, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(8)
        self.policy_fc = nn.Linear(8 * 9 * 9, NUM_ACTIONS)
        
        # Value Head (v)
        self.value_conv = nn.Conv2d(hidden_dim, 4, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(4)
        self.value_fc1 = nn.Linear(4 * 9 * 9, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # Backbone
        h = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.res_blocks:
            h = block(h)
            
        # Policy prediction
        p = F.relu(self.policy_bn(self.policy_conv(h)))
        p = p.flatten(1)
        policy_logits = self.policy_fc(p)
        
        # Value prediction
        v = F.relu(self.value_bn(self.value_conv(h)))
        v = v.flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))
        
        return policy_logits, value
