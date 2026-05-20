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


# ============ 전략 4: 해밀턴 숏컷 ============

def shortcut_strategy(snake, snake_set, food, n, cycle, cycle_index):
    """
    기본: 해밀턴 사이클을 따라감
    기회: BFS 최단경로가 존재하고, 먹이를 먹은 후에도
          해밀턴 사이클의 순서가 보존되면 숏컷 사용

    사이클 순서 보존 조건:
      해밀턴 사이클에서 뱀의 머리~꼬리가 연속 구간을 차지함.
      숏컷 후에도 머리~꼬리가 연속 구간이어야 함.

      구체적으로:
      - 현재 머리 사이클 인덱스: h
      - 현재 꼬리 사이클 인덱스: t (CW 방향 기준 h 뒤)
      - 먹이 사이클 인덱스: f

      CW 방향 기준, 뱀이 [t, t+1, ..., h] 구간 점유.
      빈 구간: [h+1, h+2, ..., t-1] (CW 기준)

      숏컷이 안전하려면:
      (1) BFS 경로가 빈 구간만 통과
      (2) 먹이를 먹은 후 머리가 f에 있을 때,
          새 머리 f에서 CW로 사이클을 따라가면 
          빈 구간의 나머지를 모두 방문할 수 있어야 함
      → f가 빈 구간 안에 있으면 OK (이건 자명: 먹이는 뱀 위에 없으니까)
      → 추가로: 경로가 사이클상 빈 구간의 순서를 "건너뛰기"만 하고 역행하지 않아야
    """
    head = snake[0]
    tail = snake[-1]
    head_idx = cycle_index[head]
    tail_idx = cycle_index[tail]
    food_idx = cycle_index[food]
    L = len(cycle)
    snake_len = len(snake)

    # 빈 구간: CW 방향으로 head 다음 ~ tail 전
    # 빈 구간 내 사이클 인덱스 집합
    def in_free_zone(idx):
        """idx가 빈 구간에 있는지 (CW 기준 head 뒤 ~ tail 앞)"""
        # CW: head → head+1 → ... → tail 이 뱀 몸통
        # 빈 구간: (head+1) ~ (tail-1) 을 CW반대로... 아니
        # 
        # 뱀은 CW 방향으로 머리가 앞, 꼬리가 뒤
        # 사이클상 뱀 점유: tail → tail+1 → ... → head (CW 방향)
        # 빈 구간: head+1 → head+2 → ... → tail-1 (CW 방향)
        dist_from_head = (idx - head_idx) % L
        free_zone_size = L - snake_len
        return 1 <= dist_from_head <= free_zone_size

    # 먹이가 빈 구간에 있는지 (당연히 있어야 함)
    if not in_free_zone(food_idx):
        # 이상한 상태 → 해밀턴 폴백
        return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)

    food_cw_dist = (food_idx - head_idx) % L  # CW로 head→food 거리

    # BFS로 최단 경로 찾기 (빈 칸만 통과)
    bfs_path = _bfs_shortest(head, food, snake_set, tail, n)

    if bfs_path is not None and len(bfs_path) < food_cw_dist:
        # 숏컷 후보 발견. 안전성 확인.
        if _shortcut_is_safe(snake, snake_set, bfs_path, food, n, cycle, cycle_index):
            return bfs_path

    # 숏컷 불가 → 해밀턴
    return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


def _bfs_shortest(start, goal, snake_set, tail, n):
    """BFS 최단경로 (현재 꼬리는 통과 가능)"""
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


def _shortcut_is_safe(snake, snake_set, path, food, n, cycle, cycle_index):
    head = snake[0]
    tail = snake[-1]
    head_idx = cycle_index[head]
    tail_idx = cycle_index[tail]
    L = len(cycle)
    snake_len = len(snake)

    # --- 조건 1: 경로상 칸들이 빈 구간에 있는지 ---
    for pos in path:
        if pos in snake_set and pos != tail:
            return False

    # --- 조건 3: 경로의 사이클 순서 비역행 ---
    prev_cw = 0
    for pos in path:
        cw = (cycle_index[pos] - head_idx) % L
        if cw < prev_cw:
            return False
        prev_cw = cw

    # --- 조건 2: 먹은 후 사이클 복귀 가능 ---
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

    new_head_idx = cycle_index[food]
    next_cw = cycle[(new_head_idx + 1) % L]
    if next_cw in sim_set:
        return False

    return True

# ============ 전략 5: 적응형 숏컷 (뱀 길이 기반) ============

def adaptive_shortcut_strategy(snake, snake_set, food, n, cycle, cycle_index):
    """
    뱀 길이가 짧을 때: 적극적 숏컷 (조건 완화)
    뱀 길이가 길 때: 보수적 (해밀턴만)

    임계값: 뱀 길이 < n 이면 숏컷 시도
    """
    L = len(cycle)
    snake_len = len(snake)

    # 빈 칸이 충분할 때만 숏컷 시도
    free_ratio = (L - snake_len) / L

    if free_ratio > 0.5:
        # 빈 칸 50% 이상 → 숏컷 시도
        return shortcut_strategy(snake, snake_set, food, n, cycle, cycle_index)
    else:
        # 빈 칸 적음 → 안전하게 해밀턴
        return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


# ============ 전략 6: 단방향 해밀턴 (baseline) ============

def hamilton_cw_only_strategy(snake, snake_set, food, n, cycle, cycle_index):
    """항상 CW 방향으로만 해밀턴 사이클 따라감"""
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


# ============ 워커 함수 (멀티프로세싱용) ============

STRATEGY_MAP = {
    "hamilton_cw": hamilton_cw_only_strategy,
    "hamilton": hamilton_strategy,
    "bfs": bfs_strategy,
    "safe_bfs": safe_bfs_strategy,
    "shortcut": shortcut_strategy,
    "adaptive": adaptive_shortcut_strategy,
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
        "bfs": "BFS탐욕",
        "safe_bfs": "안전BFS",
        "shortcut": "숏컷",
        "adaptive": "적응형숏컷",
    }

    base_seeds = list(range(num_games))

    chunk_size = (num_games + num_workers - 1) // num_workers
    seed_chunks = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, num_games)
        if start < end:
            seed_chunks.append(base_seeds[start:end])

    # 헤더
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
    print("2×n Snake Game 전략 비교 시뮬레이션 v2")
    print(f"사용 코어: 16 (감지: {cpu_count()})")
    print("=" * 130)
    print()

    all_strategies = ["hamilton_cw", "hamilton", "shortcut", "adaptive"]

    print("--- 워밍업 (2000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5],
        all_strategies,
        num_games=2000,
        num_workers=16,
    )

    print()
    print("--- 본 실험 (50000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5, 6, 8, 10, 15, 20],
        all_strategies,
        num_games=50000,
        num_workers=16,
    )

    print()
    print("--- 대규모 (100000 games) ---")
    run_experiment_parallel(
        [30, 50, 100],
        all_strategies,
        num_games=100000,
        num_workers=16,
    )