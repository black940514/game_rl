import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


class ActorCritic(nn.Module):
    """Actor-Critic 네트워크 (Policy와 Value 함수를 동시에 학습)"""

    def __init__(self, input_shape, n_actions, hidden_dim=256):
        super(ActorCritic, self).__init__()

        # 입력이 이미지인 경우 (H, W, C)
        if len(input_shape) == 3:
            self.is_image = True
            h, w, c = input_shape

            # CNN feature extractor
            self.conv = nn.Sequential(
                nn.Conv2d(c, 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten()
            )

            # CNN 출력 크기 계산
            with torch.no_grad():
                dummy_input = torch.zeros(1, c, h, w)
                conv_output_size = self.conv(dummy_input).shape[1]

            self.feature_dim = conv_output_size
        else:
            # 입력이 벡터인 경우
            self.is_image = False
            self.feature_dim = input_shape[0]
            self.fc_input = nn.Linear(self.feature_dim, hidden_dim)

        # Shared layers
        self.fc_shared = nn.Sequential(
            nn.Linear(self.feature_dim if self.is_image else hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Actor head (policy)
        self.actor = nn.Linear(hidden_dim, n_actions)

        # Critic head (value function)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """Forward pass"""
        if self.is_image:
            # 이미지 입력: (B, H, W, C) -> (B, C, H, W)
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x)
            if x.dim() == 3:
                x = x.unsqueeze(0)
            x = x.permute(0, 3, 1, 2)
            x = self.conv(x)
        else:
            # 벡터 입력
            if isinstance(x, np.ndarray):
                x = torch.FloatTensor(x)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            x = F.relu(self.fc_input(x))

        x = self.fc_shared(x)

        # Policy logits와 value
        logits = self.actor(x)
        value = self.critic(x)

        return logits, value

    def act(self, state, deterministic=False):
        """주어진 state에서 action을 선택"""
        logits, value = self.forward(state)

        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)

        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action.item(), log_prob, entropy, value

    def evaluate(self, states, actions):
        """주어진 state-action 쌍을 평가 (학습 시 사용)"""
        logits, values = self.forward(states)

        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, values
