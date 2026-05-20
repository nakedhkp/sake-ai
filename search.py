from collections import deque


def _as_cell(point):
    """将坐标系转换为网格坐标系的辅助函数"""
    if hasattr(point, "x") and hasattr(point, "y"):
        return point.x, point.y
    return point


def get_reachable_space(start_point, snake_body, grid_w, grid_h):
    """
    使用 BFS 搜索当前蛇头能够到达的连通空间格数
    :param start_point: 起点 (通常是未来的蛇头)
    :param snake_body: 障碍物列表 (未来的蛇身，不包括蛇头)
    """
    start_x, start_y = _as_cell(start_point)
    if (
        start_x < 0
        or start_x >= grid_w
        or start_y < 0
        or start_y >= grid_h
    ):
        return 0

    blocked = {_as_cell(point) for point in snake_body}
    if (start_x, start_y) in blocked:
        return 0

    queue = deque([(start_x, start_y)])
    visited = {(start_x, start_y)}
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))

    while queue:
        current_x, current_y = queue.popleft()
        for dx, dy in directions:
            next_point = (current_x + dx, current_y + dy)
            if (
                # 越界判断
                next_point[0] < 0
                or next_point[0] >= grid_w
                or next_point[1] < 0
                or next_point[1] >= grid_h
                # 撞蛇身判断
                or next_point in blocked
                # 重复访问判断
                or next_point in visited
            ):
                continue

            visited.add(next_point)
            queue.append(next_point)

    return len(visited)


def can_reach_tail(start_point, snake_body, grid_w, grid_h):
    """
    使用 BFS 搜索当前蛇头是否能接触到蛇尾（追尾存活策略）
    :param start_point: 起点 (通常是未来的蛇头)
    :param snake_body: 未来蛇身，用于确定尾部和障碍物
    """
    if not snake_body:
        return False

    start_x, start_y = _as_cell(start_point)
    # 取传进来的列表最后一个作为蛇尾
    tail = _as_cell(snake_body[-1])
    
    if (
        start_x < 0
        or start_x >= grid_w
        or start_y < 0
        or start_y >= grid_h
    ):
        return False

    # 寻找尾巴时，除了尾巴本身，蛇身其余部分视为障碍物
    blocked = {_as_cell(point) for point in snake_body[:-1]}
    if (start_x, start_y) in blocked:
        return False

    queue = deque([(start_x, start_y)])
    visited = {(start_x, start_y)}
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))

    while queue:
        current_x, current_y = queue.popleft()
        
        # 只要找到了尾巴的坐标，立即返回 True
        if (current_x, current_y) == tail:
            return True

        for dx, dy in directions:
            next_point = (current_x + dx, current_y + dy)
            if (
                next_point[0] < 0
                or next_point[0] >= grid_w
                or next_point[1] < 0
                or next_point[1] >= grid_h
                or next_point in blocked
                or next_point in visited
            ):
                continue

            visited.add(next_point)
            queue.append(next_point)

    return False