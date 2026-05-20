import argparse
import csv
import os
from collections import deque

import numpy as np

from agent import Agent
from game import SnakeGameAI

BATCH_SIZE = 64
LR = 1e-3
GAMMA = 0.99
EPS_START = 0.5
EPS_END = 0.001
EPS_DECAY = 50000
MEMORY_CAPACITY = 10000
TARGET_UPDATE = 200
HIDDEN_SIZE = 128
MAX_EPISODES = 500

RESULTS_DIR = "results"
MODEL_DIR = "model"


def build_exp_name(model_name, mask_mode, exp_name):
    if exp_name:
        return exp_name
    return f"{model_name}_{mask_mode}"


def init_csv(csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if os.path.exists(csv_path):
        backup = csv_path.replace(".csv", "_backup.csv")
        os.replace(csv_path, backup)
        print(f"[Warning] Existing CSV backed up to {backup}")
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Episode", "Steps", "Avg_Steps", "Score", "Death_Reason", "Mask_Triggers", "Epsilon"])


def append_result(csv_path, episode, steps, avg_steps, score, death_reason, mask_triggers, epsilon):
    death_label = death_reason or "none"
    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([episode, steps, f"{avg_steps:.2f}", score, death_label, mask_triggers, f"{epsilon:.6f}"])

def is_cnn_model(model_name):
    return model_name.startswith("cnn")

def get_game_state(game, model_name):
    if is_cnn_model(model_name):
        return game.get_binary_state(include_direction=True)
    return game.get_state()

def train(args):
    exp_name = build_exp_name(args.model, args.mask, args.exp_name)
    csv_path = os.path.join(RESULTS_DIR, f"{exp_name}.csv")
    latest_model_path = os.path.join(MODEL_DIR, f"{exp_name}_latest.pth")
    best_model_path = os.path.join(MODEL_DIR, f"{exp_name}_best.pth")
    init_csv(csv_path)

    game = SnakeGameAI(speed=args.speed, render=args.render)

    agent = Agent(
        algo_name=args.model,
        mask_mode=args.mask,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        memory_capacity=args.memory_capacity,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay=args.eps_decay,
        hidden_size=args.hidden_size,
        input_channels=5,
        grid_h=game.grid_h,
        grid_w=game.grid_w,
    )
    if args.resume:
        agent.load(args.resume, required=True)

    recent_scores = deque(maxlen=100)
    recent_survival_steps = deque(maxlen=100)
    death_counters = {"hit_wall": 0, "hit_self": 0, "starvation": 0}
    best_score = -1
    episode_steps = 0
    
    # 【新增点】初始化 training_gap_counter
    training_gap_counter = 0

    print(
        f"Training {args.model} with mask={args.mask} on {agent.device}. "
        f"episodes={args.episodes}, exp_name={exp_name}"
    )

    while agent.n_games < args.episodes:
        state_old = get_game_state(game, args.model)
        action = agent.get_action(state_old, game)

        reward, done, score, death_reason = game.play_step(action)
        
        state_new = get_game_state(game, args.model)

        use_training_gap = is_cnn_model(args.model) and args.mask == "none"

        # 1. 判断当前是否处于“之前的” Gap 剩余期
        in_gap = use_training_gap and training_gap_counter > 0

        # 2. 决定是否存储和训练
        # 【极其关键】：如果当前吃到了食物 (10.0) 或者死了 (done)，绝对不能丢弃经验！
        should_remember = (not in_gap) or (reward == 10.0) or done

        if should_remember:
            agent.remember(state_old, action, reward, state_new, done)
            agent.train_replay()
        
        # 3. 如果在 Gap 期间且没有发生特殊事件，则消耗一回合 Gap
        if in_gap and not (reward == 10.0 or done):
            training_gap_counter -= 1

        # 4. 如果当前步吃到了食物，开启“全新的” Gap 倒计时（用于屏蔽未来的步数）
        if use_training_gap and reward == 10.0:
            L = len(game.snake)
            if L <= 10:
                training_gap_counter = 6
            else:
                training_gap_counter = int(0.4 * L + 2)

        agent.total_steps += 1
        episode_steps += 1
        agent.update_epsilon()

        # 仅在实际进行了训练的回合，才检查并更新 target_network
        if should_remember and agent.total_steps % args.target_update == 0:
            agent.update_target_network()

        if done:
            agent.n_games += 1
            recent_scores.append(score)
            recent_survival_steps.append(episode_steps)
            
            # 死亡时重置 training_gap，避免影响下一局开局
            training_gap_counter = 0 
            
            if death_reason is not None:
                death_counters[death_reason] = death_counters.get(death_reason, 0) + 1

            if score > best_score:
                best_score = score
                agent.save(best_model_path)
            agent.save(latest_model_path)

            avg_score = float(np.mean(recent_scores))
            avg_survival_steps = float(np.mean(recent_survival_steps))
            append_result(
                csv_path,
                agent.n_games,
                episode_steps,
                avg_survival_steps,
                score,
                death_reason,
                agent.mask_trigger_count,
                agent.epsilon,
            )
            death_label = death_reason or "none"
            print(
                f"Episode {agent.n_games:3d} | Steps {episode_steps:4d} | "
                f"Score {score:3d} | Avg100 {avg_score:6.2f} | "
                f"AvgSteps100 {avg_survival_steps:6.2f} | Best {best_score:3d} | "
                f"Death {death_label:>10} | MaskTrig {agent.mask_trigger_count:5d} | "
                f"Epsilon {agent.epsilon:.4f} | Gap {training_gap_counter}"
            )

            episode_steps = 0
            game.reset()

    print(f"Finished {exp_name}. Best_Score={best_score}. Deaths={death_counters}. CSV={csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train modular DQN Snake experiments.")
    parser.add_argument("--model", choices=["dqn", "ddqn", "dueling_dqn", "dueling_ddqn", "cnn_dueling_ddqn"], default="dqn")
    parser.add_argument("--mask", choices=["none", "safe"], default="none")
    
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=MAX_EPISODES)
    parser.add_argument("--speed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--memory_capacity", type=int, default=MEMORY_CAPACITY)
    parser.add_argument("--target_update", type=int, default=TARGET_UPDATE)
    parser.add_argument("--hidden_size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--eps_start", type=float, default=EPS_START)
    parser.add_argument("--eps_end", type=float, default=EPS_END)
    parser.add_argument("--eps_decay", type=float, default=EPS_DECAY)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())