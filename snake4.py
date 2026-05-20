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


# ============ 전략 3: 해밀턴 숏컷 v3 (수정된 안전 조건) ============

def shortcut_v3_strategy(snake, snake_set, food, n, cycle, cycle_index):
    """
    해밀턴 기반 숏컷.

    핵심 안전 조건:
    숏컷 후 뱀 몸통이 사이클상 단일 연속 구간을 유지해야 함.

    이걸 보장하는 방법:
    - 숏컷 경로가 사이클상 CW 방향으로만 전진 (건너뛰기 허용)
    - 건너뛴 칸이 모두 빈 칸
    - 먹이를 먹은 후 뱀 몸통의 사이클 인덱스가 연속 구간
    """
    head = snake[0]
    tail = snake[-1]
    head_idx = cycle_index[head]
    food_idx = cycle_index[food]
    L = len(cycle)
    snake_len = len(snake)

    # 해밀턴 CW 거리
    ham_cw_dist = (food_idx - head_idx) % L

    # BFS 최단경로
    bfs_path = _bfs_shortest(head, food, snake_set, tail, n)

    if bfs_path is not None and len(bfs_path) < ham_cw_dist:
        if _shortcut_safe_v3(snake, snake_set, bfs_path, food, n, cycle, cycle_index):
            return bfs_path

    # 숏컷 불가 → 해밀턴
    return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


def _bfs_shortest(start, goal, snake_set, tail, n):
    queue = deque()
    queue.append((start, []))
    visited = {start}

    while queue:
        pos, path = queue.popleft()

        for npos in get_neighbors(pos, n):
            if npos in visited:
                continue
            if npos in snake_set and npos != tail:
                continue

            new_path = path + [npos]
            if npos == goal:
                return new_path

            visited.add(npos)
            queue.append((npos, new_path))

    return None


def _shortcut_safe_v3(snake, snake_set, path, food, n, cycle, cycle_index):
    """
    안전 조건:
    1. 먹이를 먹은 후 뱀 몸통이 사이클상 연속 구간
    2. 먹은 후 해밀턴 CW로 전체 빈칸 순회 가능
    """
    L = len(cycle)

    # === 먹이 먹은 후 뱀 상태 시뮬레이션 ===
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

    # === 조건 1: 사이클상 연속 구간 확인 ===
    # 뱀 몸통의 사이클 인덱스 수집
    body_indices = []
    for pos in sim_snake:
        body_indices.append(cycle_index[pos])

    # 머리(body_indices[0])부터 CCW로 가면서 연속인지 확인
    # 뱀은 머리→꼬리 순서가 사이클상 연속 감소해야 함
    new_head_idx = body_indices[0]
    new_len = len(sim_snake)

    for i in range(new_len):
        expected_idx = (new_head_idx - i) % L
        if body_indices[i] != expected_idx:
            return False  # 비연속!

    # === 조건 2: CW로 빈칸 전부 순회 가능 ===
    idx = new_head_idx
    test_snake = deque(sim_snake)
    test_set = set(sim_set)

    free_cells = L - len(test_snake)
    for _ in range(free_cells):
        idx = (idx + 1) % L
        pos = cycle[idx]

        if pos in test_set:
            return False

        test_snake.appendleft(pos)
        test_set.add(pos)
        old_tail = test_snake.pop()
        test_set.discard(old_tail)

    return True


# ============ 전략 4: 적응형 숏컷 v3 ============

def adaptive_v3_strategy(snake, snake_set, food, n, cycle, cycle_index):
    L = len(cycle)
    snake_len = len(snake)
    free_ratio = (L - snake_len) / L

    if free_ratio > 0.5:
        return shortcut_v3_strategy(snake, snake_set, food, n, cycle, cycle_index)
    else:
        return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


# ============ 전략 5: 단방향 해밀턴 (baseline) ============

def hamilton_cw_only_strategy(snake, snake_set, food, n, cycle, cycle_index):
    head = snake[0]
    head_idx = cycle_index[head]
    food_idx = cycle_index[food]
    L = len(cycle)

    path = []
    sim_snake = deque(snake)
    sim_set = set(snake_set)
    idx = head_idx

    while True:
        idx = (idx + 1) % L
        pos = cycle[idx]

        if pos in sim_set:
            raise RuntimeError("단방향 해밀턴 막힘")

        path.append(pos)

        if pos == food:
            return path

        tail = sim_snake.pop()
        sim_set.discard(tail)
        sim_snake.appendleft(pos)
        sim_set.add(pos)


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


# ============ 멀티프로세싱 ============

STRATEGY_MAP = {
    "hamilton_cw": hamilton_cw_only_strategy,
    "hamilton": hamilton_strategy,
    "shortcut_v3": shortcut_v3_strategy,
    "adaptive_v3": adaptive_v3_strategy,
}


def worker(args):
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


def run_experiment_parallel(n_values, strategy_names, num_games=50000, num_workers=16):
    display_names = {
        "hamilton_cw": "해밀턴(CW)",
        "hamilton": "해밀턴(양방향)",
        "shortcut_v3": "숏컷v3",
        "adaptive_v3": "적응형v3",
    }

    base_seeds = list(range(num_games))

    chunk_size = (num_games + num_workers - 1) // num_workers
    seed_chunks = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, num_games)
        if start < end:
            seed_chunks.append(base_seeds[start:end])

    print(f"{'n':>3} |", end="")
    for sname in strategy_names:
        label = display_names.get(sname, sname)
        print(f" {label:>16} (생존율) |", end="")
    print()
    print("-" * (6 + 28 * len(strategy_names)))

    with Pool(num_workers) as pool:
        for n in n_values:
            t0 = time.time()
            print(f"{n:>3} |", end="", flush=True)

            for sname in strategy_names:
                jobs = [(n, sname, chunk) for chunk in seed_chunks]
                results = pool.map(worker, jobs)

                total_dist = sum(r[0] for r in results)
                survivals = sum(r[1] for r in results)

                avg_dist = total_dist / num_games
                survival_rate = survivals / num_games * 100

                print(f" {avg_dist:>10.2f} ({survival_rate:>5.1f}%) |", end="")

            elapsed = time.time() - t0
            print(f"  {elapsed:.1f}s")


# ============ 메인 ============

if __name__ == "__main__":
    print("=" * 130)
    print("2×n Snake Game 전략 비교 시뮬레이션 v3")
    print(f"핵심 수정: 숏컷 후 뱀 몸통 사이클 연속성 확인")
    print(f"사용 코어: 16 (감지: {cpu_count()})")
    print("=" * 130)
    print()

    all_strategies = ["hamilton_cw", "hamilton", "shortcut_v3", "adaptive_v3"]

    print("--- 워밍업 (2000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5],
        all_strategies,
        num_games=2000,
        num_workers=32,
    )

    print()
    print("--- 본 실험 (50000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5, 6, 8, 10, 15, 20],
        all_strategies,
        num_games=50000,
        num_workers=32,
    )

    print()
    print("--- 대규모 (100000 games) ---")
    run_experiment_parallel(
        [30, 50, 100],
        all_strategies,
        num_games=100000,
        num_workers=32,
    )