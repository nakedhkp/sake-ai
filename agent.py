import math
import os
import random
from collections import deque

import numpy as np
import torch

from game import ACTIONS, BLOCK_SIZE
from model import build_model
from search import can_reach_tail, get_reachable_space

STATE_SIZE = 11
ACTION_SIZE = 3


class Agent:


    def __init__(
        self,
        model_name=None,
        mask_mode=None,
        lr=0.0,
        gamma=0.0,
        batch_size=1,
        memory_capacity=1,
        eps_start=0.0,
        eps_end=0.0,
        eps_decay=1,
        hidden_size=128,
        device=None,
        is_test=False,
        algo_name=None,
        input_channels=5,   
        grid_h=11,          
        grid_w=11           
    ):
        if algo_name is None:
            algo_name = model_name
        if algo_name is None:
            raise ValueError("algo_name is required")

        self.model_name = algo_name
        self.algo_name = algo_name
        self.mask_mode = mask_mode
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.memory_capacity = memory_capacity
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.hidden_size = hidden_size
        self.mask_trigger_count = 0
        self.n_games = 0
        self.total_steps = 0
        self.memory = deque(maxlen=memory_capacity)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    
        self.policy_net = build_model(
            algo_name, 
            hidden_size=hidden_size,
            input_channels=input_channels,
            grid_h=grid_h,
            grid_w=grid_w
        ).to(self.device)
        self.target_net = build_model(
            algo_name, 
            hidden_size=hidden_size,
            input_channels=input_channels,
            grid_h=grid_h,
            grid_w=grid_w
        ).to(self.device)
        self.update_target_network()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = torch.nn.SmoothL1Loss()

        self.epsilon = 0.0 if is_test else eps_start
        self.is_test = is_test

    # target_net = policy_net
    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

    def update_epsilon(self):
        self.epsilon = self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -1.0 * self.total_steps / self.eps_decay
        )

    def load(self, model_path, required=True):
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.policy_net.load_state_dict(state_dict)
            self.update_target_network()
            return True

        if required:
            raise FileNotFoundError(model_path)
        return False

    def save(self, model_path):
        self.policy_net.save(model_path)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_replay(self):
        if len(self.memory) < self.batch_size:
            return None

        mini_batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*mini_batch)

        states = torch.tensor(np.stack(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(np.array(actions), dtype=torch.long, device=self.device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.stack(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(np.array(dones), dtype=torch.float32, device=self.device)

        if actions.dim() > 1:
            actions = torch.argmax(actions, dim=1)

        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if "ddqn" in self.algo_name:
                next_policy_q = self.policy_net(next_states)
                next_actions = torch.argmax(next_policy_q, dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        return loss.item()

    def get_action(self, state, game, is_test=False):
        final_move = [0, 0, 0]
        explore = (not is_test) and random.random() < self.epsilon

        if explore:
            move = random.randint(0, ACTION_SIZE - 1)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                q_values = self.policy_net(state_tensor).squeeze(0)
            move = self._select_greedy_action(q_values, game)

        final_move[move] = 1
        return final_move

    def _select_greedy_action(self, q_values, game):
        if self.mask_mode != "safe":
            return int(torch.argmax(q_values).item())

        masked_q_values = q_values.clone()
        original_best = int(torch.argmax(q_values).item())
        mask_applied = False

        snake_length = len(game.snake)

        for action_index, action in enumerate(ACTIONS):
            next_head, _ = game.get_next_head(action)
            will_eat = game.food is not None and next_head == game.food
            
            # 【修复点 1】：判断碰撞时，只有当不吃食物时尾巴才会缩回。
            # 所以如果吃食物(will_eat=True)，尾巴留在原地，必须进行碰撞检测。
            if game.is_collision(next_head, check_tail=will_eat):
                masked_q_values[action_index] = -1e9
                mask_applied = True
                continue

            if will_eat:
                future_snake = [next_head] + game.snake  
            else:
                future_snake = [next_head] + game.snake[:-1]  

            future_snake_body = [
                (pt.x // BLOCK_SIZE, pt.y // BLOCK_SIZE) 
                for pt in future_snake
            ]
            
            start_point = (next_head.x // BLOCK_SIZE, next_head.y // BLOCK_SIZE)
            
            # 【修复点 2】：传入搜索算法时，只传入未来的蛇身(索引1及以后)，
            # 必须排掉未来的蛇头(索引0)，否则起点自己判定为障碍物，导致搜索直接返回0
            reachable_space = get_reachable_space(start_point, future_snake_body[1:], game.grid_w, game.grid_h)
            reach_tail = can_reach_tail(start_point, future_snake_body[1:], game.grid_w, game.grid_h)

            if reachable_space < snake_length and not reach_tail:
                masked_q_values[action_index] = -1e9
                mask_applied = True

        # 如果所有方向都被屏蔽（必死之局），就只好退回到原本的最好选择，等死
        if torch.all(masked_q_values <= -1e8):
            return original_best

        selected_action = int(torch.argmax(masked_q_values).item())
        if mask_applied and selected_action != original_best:
            self.mask_trigger_count += 1
        return selected_action