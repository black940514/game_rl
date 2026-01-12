import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from models import ActorCritic


class PPOMemory:
    """PPO 학습을 위한 경험 메모리"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

    def add(self, state, action, log_prob, value, reward, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()

    def get(self):
        return (
            self.states,
            self.actions,
            self.log_probs,
            self.values,
            self.rewards,
            self.dones
        )


class PPO:
    """Proximal Policy Optimization 알고리즘"""

    def __init__(
        self,
        input_shape,
        n_actions,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        # Actor-Critic 네트워크
        self.model = ActorCritic(input_shape, n_actions).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.memory = PPOMemory()

    def select_action(self, state, deterministic=False):
        """Action 선택"""
        self.model.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(self.device)
            action, log_prob, entropy, value = self.model.act(state_tensor, deterministic)

        return action, log_prob.cpu().item(), value.cpu().item()

    def store_transition(self, state, action, log_prob, value, reward, done):
        """경험 저장"""
        self.memory.add(state, action, log_prob, value, reward, done)

    def compute_gae(self, rewards, values, dones, next_value):
        """Generalized Advantage Estimation 계산"""
        advantages = []
        gae = 0

        values = values + [next_value]

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]

        return advantages, returns

    def update(self, n_epochs=4, batch_size=64):
        """PPO 업데이트"""
        self.model.train()

        # 메모리에서 데이터 가져오기
        states, actions, old_log_probs, values, rewards, dones = self.memory.get()

        # 마지막 state의 value 계산 (bootstrap)
        with torch.no_grad():
            last_state = torch.FloatTensor(states[-1]).to(self.device)
            _, last_value = self.model(last_state)
            last_value = last_value.cpu().item()

        # GAE 계산
        advantages, returns = self.compute_gae(rewards, values, dones, last_value)

        # Tensor로 변환
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # Advantage normalization
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 여러 epoch 동안 학습
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0

        for _ in range(n_epochs):
            # 미니배치로 나누기
            indices = np.arange(len(states))
            np.random.shuffle(indices)

            for start in range(0, len(states), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]

                # 배치 데이터
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # 현재 policy로 평가
                log_probs, entropy, values = self.model.evaluate(batch_states, batch_actions)

                # Policy loss (clipped surrogate objective)
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.MSELoss()(values.squeeze(), batch_returns)

                # Entropy bonus (exploration)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                # Backpropagation
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1

        # 메모리 초기화
        self.memory.clear()

        return {
            'loss': total_loss / n_updates,
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates
        }

    def save(self, path):
        """모델 저장"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")

    def load(self, path):
        """모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {path}")
