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


# ============ 전략 2: 해밀턴 숏컷 v3 (보수적 연속성 조건) ============

def shortcut_v3_strategy(snake, snake_set, food, n, cycle, cycle_index):
    head = snake[0]
    tail = snake[-1]
    head_idx = cycle_index[head]
    food_idx = cycle_index[food]
    L = len(cycle)

    ham_cw_dist = (food_idx - head_idx) % L
    bfs_path = _bfs_shortest(head, food, snake_set, tail, n)

    if bfs_path is not None and len(bfs_path) < ham_cw_dist:
        if _shortcut_safe_v3(snake, snake_set, bfs_path, food, n, cycle, cycle_index):
            return bfs_path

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
    L = len(cycle)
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

    body_indices = [cycle_index[pos] for pos in sim_snake]
    new_head_idx = body_indices[0]
    new_len = len(sim_snake)

    for i in range(new_len):
        expected_idx = (new_head_idx - i) % L
        if body_indices[i] != expected_idx:
            return False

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


# ============ 전략 3: 해밀턴 숏컷 v4 (초고속 차수 가지치기 탑재) ============

def shortcut_v4_strategy(snake, snake_set, food, n, cycle, cycle_index):
    head = snake[0]
    tail = snake[-1]
    head_idx = cycle_index[head]
    food_idx = cycle_index[food]
    L = len(cycle)

    ham_cw_dist = (food_idx - head_idx) % L
    bfs_path = _bfs_shortest(head, food, snake_set, tail, n)

    if bfs_path is not None and len(bfs_path) < ham_cw_dist:
        if _shortcut_safe_v4(snake, snake_set, bfs_path, food, n):
            return bfs_path

    return hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)


def _shortcut_safe_v4(snake, snake_set, path, food, n):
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
    tail = sim_snake[-1]

    empty_set = set()
    for r in range(2):
        for c in range(n):
            if (r, c) not in sim_set and (r, c) != new_head:
                empty_set.add((r, c))

    if not empty_set:
        return True

    target_len = len(empty_set)
    
    hr, hc = new_head
    start_nodes = [(hr+dr, hc+dc) for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)] 
                   if (hr+dr, hc+dc) in empty_set]
    if not start_nodes:
        return False

    # [핵심 최적화] 모든 빈칸들의 초기 유효 연결 차수(Effective Degree) 계산
    deg = {}
    for v in empty_set:
        d = 0
        vr, vc = v
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            nxt = (vr+dr, vc+dc)
            if nxt in empty_set:
                d += 1
            if nxt == new_head:
                d += 1
            if nxt == tail:
                d += 1
        deg[v] = d
        if d < 2:  # 진입/진출이 불가능한 고립 칸이 처음부터 존재하면 바로 실패 처리
            return False

    visited = set()

    def dfs(curr, count):
        if count == target_len:
            cr, cc = curr
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                if (cr+dr, cc+dc) == tail:
                    return True
            return False

        cr, cc = curr
        valid_moves = []
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            nxt = (cr+dr, cc+dc)
            if nxt in empty_set and nxt not in visited:
                valid_moves.append(nxt)

        if not valid_moves:
            return False

        # [핵심 최적화] 주변 노드의 차수 변화를 통한 초고속 가지치기(Pruning)
        # 내 선택으로 인해 유효 차수가 2 미만(즉, 1)으로 떨어지는 '고립 위기 노드'가 있는지 검사
        forced_move = None
        for v in valid_moves:
            if deg[v] < 3:
                if forced_move is not None:
                    return False  # 고립 위기 노드가 2개 이상 발생하면 이 길은 무조건 실패
                forced_move = v

        if forced_move is not None:
            moves_to_try = [forced_move]  # 무조건 고립 위기 노드를 구하러 가야 함 (강제 이동)
        else:
            # 폰 하이레벨 탐색법(Warnsdorff's rule): 차수가 가장 낮은 쪽부터 우선 탐색
            move_scores = []
            for m in valid_moves:
                move_scores.append((deg[m], m))
            move_scores.sort(key=lambda x: x[0])
            moves_to_try = [m for _, m in move_scores]

        for m in moves_to_try:
            # 다음 칸 이동에 따른 주변 칸 차수 갱신
            updated_neighbors = []
            for v in valid_moves:
                if v != m:
                    deg[v] -= 1
                    updated_neighbors.append(v)

            visited.add(m)
            if dfs(m, count + 1):
                return True
            
            # 백트래킹 (복원)
            visited.remove(m)
            for v in updated_neighbors:
                deg[v] += 1

        return False

    # 첫 번째 진입 노드 선택 및 가지치기
    for start in start_nodes:
        forced_start = None
        for v in start_nodes:
            if deg[v] < 3:
                if forced_start is not None:
                    return False
                forced_start = v
        
        if forced_start is not None and start != forced_start:
            continue

        updated_start_neighbors = []
        for v in start_nodes:
            if v != start:
                deg[v] -= 1
                updated_start_neighbors.append(v)

        visited.add(start)
        if dfs(start, 1):
            return True
        visited.remove(start)
        for v in updated_start_neighbors:
            deg[v] += 1

    return False


# ============ 전략 4: 단방향 해밀턴 (baseline) ============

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


# ============ 멀티프로세싱 워커 ============

STRATEGY_MAP = {
    "hamilton_cw": hamilton_cw_only_strategy,
    "hamilton": hamilton_strategy,
    "shortcut_v3": shortcut_v3_strategy,
    "shortcut_v4": shortcut_v4_strategy,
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


def run_experiment_parallel(n_values, strategy_names, num_games=50000, num_workers=32):
    display_names = {
        "hamilton_cw": "해밀턴(CW)",
        "hamilton": "해밀턴(양방향)",
        "shortcut_v3": "숏컷v3",
        "shortcut_v4": "숏컷v4(초고속)",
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
        print(f" {label:>18} (생존율) |", end="")
    print()
    print("-" * (6 + 30 * len(strategy_names)))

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

                print(f" {avg_dist:>12.2f} ({survival_rate:>5.1f}%) |", end="")

            elapsed = time.time() - t0
            print(f"  {elapsed:.1f}s")


# ============ 메인 ============

if __name__ == "__main__":
    print("=" * 130)
    print("2×n Snake Game 전략 비교 시뮬레이션 v4 (차수 가지치기 초고속 최적화 버전)")
    print(f"업데이트: _shortcut_safe_v4에 차수 추적 및 데드엔드 강제 컷오프 반영")
    print("=" * 130)
    print()

    all_strategies = ["hamilton_cw", "hamilton", "shortcut_v3", "shortcut_v4"]

    print("--- 워밍업 (2000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5],
        all_strategies,
        num_games=2000,
        num_workers=32,
    )

    print()
    print("--- 본 실험 (20000 games) ---")
    run_experiment_parallel(
        [2, 3, 4, 5, 6, 8, 10, 15, 20],
        all_strategies,
        num_games=20000,
        num_workers=32,
    )

    print()
    print("--- 대규모 점근 분석 (50000 games) ---")
    run_experiment_parallel(
        [30, 50, 100],
        all_strategies,
        num_games=50000,
        num_workers=32,
    )