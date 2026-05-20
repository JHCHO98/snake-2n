import random
from collections import deque
from multiprocessing import Pool, cpu_count
import time


# ============ 격자 및 해밀턴 사이클 ============

def build_hamilton_cycle(n):
    cycle = []
    for c in range(n):
        cycle.append((0, c))
    for c in range(n - 1, -1, -1):
        cycle.append((1, c))
    return cycle


def get_neighbors(pos, n):
    r, c = pos
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 2 and 0 <= nc < n:
            neighbors.append((nr, nc))
    return neighbors


# ============ 전략 1: 해밀턴 순환 (양방향) ============

def hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index):
    head = snake[0]
    head_idx = cycle_index[head]
    food_idx = cycle_index[food]
    L = len(cycle)

    def try_direction(direction):
        path = []
        sim_snake = deque(snake)
        sim_set = set(snake_set)
        idx = head_idx

        while True:
            idx = (idx + direction) % L
            pos = cycle[idx]

            if pos in sim_set:
                return None

            path.append(pos)

            if pos == food:
                return path

            tail = sim_snake.pop()
            sim_set.discard(tail)
            sim_snake.appendleft(pos)
            sim_set.add(pos)

    cw_dist = (food_idx - head_idx) % L
    ccw_dist = (head_idx - food_idx) % L

    if cw_dist <= ccw_dist:
        first, second = +1, -1
    else:
        first, second = -1, +1

    path = try_direction(first)
    if path is not None:
        return path

    path = try_direction(second)
    if path is not None:
        return path

    raise RuntimeError("해밀턴 양방향 모두 막힘")


# ============ 전략 2: BFS 탐욕 ============

def bfs_strategy(snake, snake_set, food, n, cycle, cycle_index):
    head = snake[0]
    tail = snake[-1]

    queue = deque()
    queue.append((head, []))
    visited = {head}

    while queue:
        pos, path = queue.popleft()

        for npos in get_neighbors(pos, n):
            if npos in visited:
                continue
            if npos in snake_set and npos != tail:
                continue

            new_path = path + [npos]

            if npos == food:
                return new_path

            visited.add(npos)
            queue.append((npos, new_path))

    return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


# ============ 전략 3: 안전 BFS ============

def safe_bfs_strategy(snake, snake_set, food, n, cycle, cycle_index):
    head = snake[0]
    tail = snake[-1]

    queue = deque()
    queue.append((head, []))
    visited = {head}
    candidates = []
    found_dist = None

    while queue:
        pos, path = queue.popleft()

        if found_dist is not None and len(path) > found_dist:
            break

        for npos in get_neighbors(pos, n):
            if npos in visited:
                continue
            if npos in snake_set and npos != tail:
                continue

            new_path = path + [npos]

            if npos == food:
                candidates.append(new_path)
                found_dist = len(new_path)
                continue

            if found_dist is None or len(new_path) < found_dist:
                visited.add(npos)
                queue.append((npos, new_path))

    for path in candidates:
        if is_safe_after_eating(snake, snake_set, path, food, n, cycle, cycle_index):
            return path

    return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


def is_safe_after_eating(snake, snake_set, path, food, n, cycle, cycle_index):
    sim_snake = deque(snake)
    sim_set = set(snake_set)

    for pos in path:
        sim_snake.appendleft(pos)
        sim_set.add(pos)
        if pos == food:
            break
        else:
            old_tail = sim_snake.pop()
            sim_set.discard(old_tail)

    new_head = sim_snake[0]
    new_head_idx = cycle_index[new_head]
    L = len(cycle)

    for direction in [+1, -1]:
        next_idx = (new_head_idx + direction) % L
        next_pos = cycle[next_idx]
        if next_pos not in sim_set:
            return True

    return False


# ============ 게임 시뮬레이션 ============

def simulate_game(n, strategy_fn, cycle, cycle_index, seed):
    rng = random.Random(seed)
    total_cells = 2 * n
    snake = deque([(0, 0)])
    snake_set = {(0, 0)}
    total_moves = 0

    for _ in range(total_cells - 1):
        empty = []
        for r in range(2):
            for c in range(n):
                if (r, c) not in snake_set:
                    empty.append((r, c))

        if not empty:
            break

        food = rng.choice(empty)

        try:
            path = strategy_fn(snake, snake_set, food, n, cycle, cycle_index)
        except RuntimeError:
            return total_moves, False

        success = False
        for pos in path:
            if pos in snake_set and pos != snake[-1]:
                return total_moves, False

            snake.appendleft(pos)
            snake_set.add(pos)
            total_moves += 1

            if pos == food:
                success = True
                break
            else:
                tail = snake.pop()
                snake_set.discard(tail)

        if not success:
            return total_moves, False

    return total_moves, True


# ============ 워커 함수 (멀티프로세싱용) ============

# 전략 함수를 문자열로 매핑 (pickle 가능하도록)
STRATEGY_MAP = {
    "hamilton": hamilton_strategy,
    "bfs": bfs_strategy,
    "safe_bfs": safe_bfs_strategy,
}


def worker(args):
    """
    단일 워커: (n, strategy_name, game_seeds) → (총거리합, 생존수)
    """
    n, strategy_name, game_seeds = args
    strategy_fn = STRATEGY_MAP[strategy_name]
    cycle = build_hamilton_cycle(n)
    cycle_index = {pos: i for i, pos in enumerate(cycle)}

    total_dist = 0
    survivals = 0

    for seed in game_seeds:
        dist, survived = simulate_game(n, strategy_fn, cycle, cycle_index, seed)
        total_dist += dist
        if survived:
            survivals += 1

    return total_dist, survivals


def run_experiment_parallel(n_values, num_games=50000, num_workers=16):
    """16코어 병렬 실험"""

    strategy_names = ["hamilton", "bfs", "safe_bfs"]
    display_names = {
        "hamilton": "해밀턴(양방향)",
        "bfs": "BFS 탐욕",
        "safe_bfs": "안전 BFS",
    }

    # 시드 생성 (재현성)
    base_seeds = list(range(num_games))

    # 워커당 게임 수 분배
    chunk_size = (num_games + num_workers - 1) // num_workers
    seed_chunks = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, num_games)
        if start < end:
            seed_chunks.append(base_seeds[start:end])

    # 헤더
    print(f"{'n':>3} | ", end="")
    for sname in strategy_names:
        print(f"{display_names[sname]:>20} (생존율)", end="  | ")
    print()
    print("-" * 110)

    with Pool(num_workers) as pool:
        for n in n_values:
            t0 = time.time()
            print(f"{n:>3} | ", end="", flush=True)

            for sname in strategy_names:
                # 각 전략에 대해 워커들에게 분배
                jobs = [(n, sname, chunk) for chunk in seed_chunks]
                results = pool.map(worker, jobs)

                # 결과 합산
                total_dist = sum(r[0] for r in results)
                survivals = sum(r[1] for r in results)

                avg_dist = total_dist / num_games
                survival_rate = survivals / num_games * 100

                print(f"{avg_dist:>10.2f} ({survival_rate:>5.1f}%)", end="  | ")

            elapsed = time.time() - t0
            print(f" {elapsed:.1f}s")


# ============ 메인 ============

if __name__ == "__main__":
    print("=" * 110)
    print("2×n Snake Game 전략 비교 시뮬레이션")
    print(f"사용 코어: 16 (감지: {cpu_count()})")
    print("게임당 먹이 2n-1개, 시작위치 (0,0), 먹이 균등 랜덤")
    print("=" * 110)
    print()

    # 소규모 워밍업
    print("--- 워밍업 (1000 games) ---")
    run_experiment_parallel([2, 3, 4], num_games=1000, num_workers=16)

    print()
    print("--- 본 실험 (50000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5, 6, 8, 10, 15, 20],
        num_games=50000,
        num_workers=16,
    )

    print()
    print("--- 대규모 (100000 games, 큰 n) ---")
    run_experiment_parallel(
        [30, 50],
        num_games=100000,
        num_workers=16,
    )