# test.py
import argparse

from agent import Agent
from game import SnakeGameAI

# --- 修改 test.py ---

# 1. 增加 helper 函数
def is_cnn_model(model_name):
    return model_name.startswith("cnn")

def get_game_state(game, model_name):
    if is_cnn_model(model_name):
        return game.get_binary_state(include_direction=True)
    return game.get_state()

def test(args):
    # 【修改点】先初始化 game
    game = SnakeGameAI(speed=args.speed, render=True)

    # 【修改点】建立 agent
    agent = Agent(
        algo_name=args.model,
        mask_mode=args.mask,
        lr=0.0,
        gamma=0.0,
        batch_size=1,
        memory_capacity=1,
        eps_start=0.0,
        eps_end=0.0,
        eps_decay=1,
        is_test=True,
        input_channels=5,
        grid_h=game.grid_h,
        grid_w=game.grid_w,
    )

    agent.load(args.resume, required=True)
    print(f"Start demo model={args.resume} | algo={args.model} | mask={args.mask}")

    while True:
        # 【修改点】使用 get_game_state
        state = get_game_state(game, args.model)
        action = agent.get_action(state, game, is_test=True)
        reward, done, score, death_reason = game.play_step(action)

        if done:
            print(f"Game over! score={score} | death_reason={death_reason or 'none'}")
            game.reset()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test/Demonstrate Snake AI.")
    # 【修改点】加入 cnn_dueling_ddqn
    parser.add_argument("--model", choices=["dqn", "ddqn", "dueling_dqn", "dueling_ddqn", "cnn_dueling_ddqn"], required=True)
    parser.add_argument("--mask", choices=["none", "safe"], required=True)
    parser.add_argument("--resume", type=str, required=True, help="Path to .pth file")
    parser.add_argument("--speed", type=int, default=15, help="Game speed (fps)")
    test(parser.parse_args())