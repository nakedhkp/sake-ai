import math
import random
import sys
from collections import namedtuple
from enum import Enum

import numpy as np
import pygame

pygame.init()
FONT = pygame.font.SysFont("arial", 24)


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x y")

BLOCK_SIZE = 40
WINDOW_SIZE = 440
DEFAULT_SPEED = 60
ACTIONS = ([1, 0, 0], [0, 1, 0], [0, 0, 1])

WHITE = (245, 245, 245)
RED = (220, 55, 55)
BLUE1 = (35, 93, 210)
BLUE2 = (69, 145, 245)
BLACK = (18, 18, 24)
GRID = (32, 32, 42)


class SnakeGameAI:
    def __init__(self, w=WINDOW_SIZE, h=WINDOW_SIZE, speed=DEFAULT_SPEED, render=True):
        if w % BLOCK_SIZE != 0 or h % BLOCK_SIZE != 0:
            raise ValueError("Window width and height must be divisible by BLOCK_SIZE.")

        self.w = w
        self.h = h
        self.speed = speed
        self.render = render
        self.grid_w = self.w // BLOCK_SIZE
        self.grid_h = self.h // BLOCK_SIZE
        self.max_cells = self.grid_w * self.grid_h
        self.max_distance = math.hypot(
            (self.grid_w - 1) * BLOCK_SIZE,
            (self.grid_h - 1) * BLOCK_SIZE,
        )

        self.display = None
        self.clock = pygame.time.Clock()
        if self.render:
            self._init_display()

        self.reset()

    def _init_display(self):
        if self.display is None:
            self.display = pygame.display.set_mode((self.w, self.h))
            pygame.display.set_caption("DQN Snake AI")

    def reset(self):
        center_x = (self.grid_w // 2) * BLOCK_SIZE
        center_y = (self.grid_h // 2) * BLOCK_SIZE

        self.direction = Direction.RIGHT
        self.head = Point(center_x, center_y)
    
        self.snake = [
            self.head,
            Point(center_x - BLOCK_SIZE, center_y),
            Point(center_x - 2 * BLOCK_SIZE, center_y),
        ]
        self.score = 0
        self.food = None
       
        self.frame_iteration = 0
        self.steps_since_food = 0
        self._place_food()

        if self.render:
            self._update_ui()

    def _place_food(self):
        free_cells = [
            Point(x, y)
            for x in range(0, self.w, BLOCK_SIZE)
            for y in range(0, self.h, BLOCK_SIZE)
            if Point(x, y) not in self.snake
        ]
        self.food = random.choice(free_cells) if free_cells else None

    def play_step(self, action):
        self.frame_iteration += 1
        self.steps_since_food += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        old_distance = self._normalized_food_distance(self.head)
        next_head, new_direction = self._get_next_head(action)
        will_eat = self.food is not None and next_head == self.food

        # 饥饿终止
        max_steps = max(100, 3 * len(self.snake))
        if self.steps_since_food > max_steps:
            return -10.0, True, self.score, "starvation"

        death_reason = self.get_collision_reason(next_head, check_tail=will_eat)
        if death_reason is not None:
            return -10.0, True, self.score, death_reason

        # 奖励函数
        new_distance = self._normalized_food_distance(next_head)
        reward = math.log((len(self.snake) + old_distance) / (len(self.snake) + new_distance))

        self.direction = new_direction
        self.head = next_head
        self.snake.insert(0, self.head)

        game_over = False
        if will_eat:
            self.score += 1
            reward = 10.0
            self.steps_since_food = 0
            self.frame_iteration = 0
            self._place_food()
            if self.food is None:
                game_over = True
        else:
            self.snake.pop()

        if self.render:
            self._update_ui()
            self.clock.tick(self.speed)

        return reward, game_over, self.score, None

    def is_collision(self, pt=None, check_tail=True):
        return self.get_collision_reason(pt, check_tail) is not None

    def get_collision_reason(self, pt=None, check_tail=True):
        if pt is None:
            pt = self.head
            body = self.snake[1:]
        else:
            body = self.snake if check_tail else self.snake[:-1]

        if pt.x < 0 or pt.x >= self.w or pt.y < 0 or pt.y >= self.h:
            return "hit_wall"

        if pt in body:
            return "hit_self"
        
        return None
    

    def _direction_to_index(self, direction):
        # UP=0, RIGHT=1, DOWN=2, LEFT=3
        mapping = {
            Direction.UP: 0,
            Direction.RIGHT: 1,
            Direction.DOWN: 2,
            Direction.LEFT: 3
        }
        return mapping[direction]

    def get_binary_state(self, include_direction=True, dtype=np.uint8):
        # 形状: (5, grid_h, grid_w)
        state = np.zeros((5, self.grid_h, self.grid_w), dtype=dtype)
        
        # Channel 0: 蛇头位置
        head_x, head_y = self.head.x // BLOCK_SIZE, self.head.y // BLOCK_SIZE
        if 0 <= head_x < self.grid_w and 0 <= head_y < self.grid_h:
            state[0, head_y, head_x] = 1
            
        # Channel 1: 蛇身位置 (不包含蛇头)
        for pt in self.snake[1:]:
            bx, by = pt.x // BLOCK_SIZE, pt.y // BLOCK_SIZE
            if 0 <= bx < self.grid_w and 0 <= by < self.grid_h:
                state[1, by, bx] = 1
                
        # Channel 2: 食物位置
        if self.food is not None:
            fx, fy = self.food.x // BLOCK_SIZE, self.food.y // BLOCK_SIZE
            if 0 <= fx < self.grid_w and 0 <= fy < self.grid_h:
                state[2, fy, fx] = 1
                
        # Channel 3 & 4: 方向通道 (铺满全图)
        if include_direction:
            direction_index = self._direction_to_index(self.direction)
            # Channel 3: axis 通道 (1 for RIGHT/LEFT, 0 for UP/DOWN)
            state[3, :, :] = int(direction_index % 2 == 1)
            # Channel 4: sign 通道 (1 for RIGHT/DOWN, 0 for UP/LEFT)
            state[4, :, :] = int(0 < direction_index < 3)
            
        return state

    def get_state(self):
        head = self.head

        straight_dir = self.direction
        right_dir = self._turn_direction(self.direction, right=True)
        left_dir = self._turn_direction(self.direction, right=False)

        straight_point = self._point_in_direction(head, straight_dir)
        right_point = self._point_in_direction(head, right_dir)
        left_point = self._point_in_direction(head, left_dir)

        eat_straight = self.food is not None and straight_point == self.food
        eat_right = self.food is not None and right_point == self.food
        eat_left = self.food is not None and left_point == self.food

        danger_straight = self.is_collision(straight_point, check_tail=eat_straight)
        danger_right = self.is_collision(right_point, check_tail=eat_right)
        danger_left = self.is_collision(left_point, check_tail=eat_left)

        state = [
            int(danger_straight),
            int(danger_right),
            int(danger_left),
            int(self.direction == Direction.LEFT),
            int(self.direction == Direction.DOWN),
            int(self.direction == Direction.RIGHT),
            int(self.direction == Direction.UP),
            int(self.food is not None and self.food.x > head.x),
            int(self.food is not None and self.food.x < head.x),
            int(self.food is not None and self.food.y > head.y),
            int(self.food is not None and self.food.y < head.y),
        ]
        return np.array(state, dtype=np.float32)

    def get_next_head(self, action):
        action = np.asarray(action, dtype=np.int32).tolist()
        if action == ACTIONS[0]:
            new_direction = self.direction
        elif action == ACTIONS[1]:
            new_direction = self._turn_direction(self.direction, right=True)
        elif action == ACTIONS[2]:
            new_direction = self._turn_direction(self.direction, right=False)
        else:
            raise ValueError("Action must be one-hot encoded as [1, 0, 0], [0, 1, 0], or [0, 0, 1].")

        return self._point_in_direction(self.head, new_direction), new_direction

    def _get_next_head(self, action):
        return self.get_next_head(action)

    @staticmethod
    def _turn_direction(direction, right=True):
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        index = clockwise.index(direction)
        offset = 1 if right else -1
        return clockwise[(index + offset) % len(clockwise)]

    @staticmethod
    def _point_in_direction(point, direction):
        x, y = point.x, point.y
        if direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif direction == Direction.UP:
            y -= BLOCK_SIZE
        return Point(x, y)

    def _normalized_food_distance(self, point):
        if self.food is None:
            return 0.0

        distance = math.hypot(point.x - self.food.x, point.y - self.food.y)
        normalized = distance / self.max_distance if self.max_distance else 0.0
        return min(1.0, max(0.0, normalized))

    def _update_ui(self):
        self._init_display()
        self.display.fill(BLACK)

        for x in range(0, self.w, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID, (x, 0), (x, self.h))
        for y in range(0, self.h, BLOCK_SIZE):
            pygame.draw.line(self.display, GRID, (0, y), (self.w, y))

        inset = max(4, BLOCK_SIZE // 5)
        inner_size = max(4, BLOCK_SIZE - 2 * inset)
        for index, pt in enumerate(self.snake):
            color = BLUE2 if index == 0 else BLUE1
            pygame.draw.rect(self.display, color, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(
                self.display,
                BLUE2,
                pygame.Rect(pt.x + inset, pt.y + inset, inner_size, inner_size),
            )

        if self.food is not None:
            pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        text = FONT.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(text, [8, 6])
        pygame.display.flip()
