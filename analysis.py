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


# ============ 해밀턴 전략 ============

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


# ============ BFS + 안전 조건 ============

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

    # 조건 1: 사이클상 연속 구간
    body_indices = [cycle_index[pos] for pos in sim_snake]
    new_head_idx = body_indices[0]
    new_len = len(sim_snake)

    for i in range(new_len):
        expected_idx = (new_head_idx - i) % L
        if body_indices[i] != expected_idx:
            return False

    # 조건 2: CW로 빈칸 전부 순회 가능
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


# ============ 통계 수집 시뮬레이션 ============

def simulate_with_stats(n, seed):
    """
    한 판 시뮬레이션 + 상세 통계 수집
    반환: {
        'total_moves': int,
        'survived': bool,
        'rounds': int,
        'shortcut_attempts': int,   # 숏컷 시도 (BFS < 해밀턴)
        'shortcut_safe': int,       # 안전 조건 통과
        'shortcut_used': int,       # 실제 사용
        'shortcut_savings': int,    # 아낀 총 칸수
        'per_length': {길이: {'ham_dist':[], 'used_dist':[], 'shortcut_count': int}}
    }
    """
    cycle = build_hamilton_cycle(n)
    cycle_index = {pos: i for i, pos in enumerate(cycle)}
    L = len(cycle)

    rng = random.Random(seed)
    total_cells = 2 * n
    snake = deque([(0, 0)])
    snake_set = {(0, 0)}
    total_moves = 0

    stats = {
        'shortcut_attempts': 0,
        'shortcut_safe': 0,
        'shortcut_used': 0,
        'shortcut_savings': 0,
        'per_length': {},
    }

    for food_round in range(total_cells - 1):
        empty = [(r, c) for r in range(2) for c in range(n) if (r, c) not in snake_set]
        if not empty:
            break

        food = rng.choice(empty)
        snake_len = len(snake)

        # 해밀턴 경로
        try:
            ham_path = hamilton_strategy(snake, snake_set, food, n, cycle, cycle_index)
        except RuntimeError:
            return {**stats, 'total_moves': total_moves, 'survived': False, 'rounds': food_round}

        ham_dist = len(ham_path)

        # BFS 경로
        bfs_path = _bfs_shortest(snake[0], food, snake_set, snake[-1], n)

        # 숏컷 판단
        path = ham_path
        used_shortcut = False

        if bfs_path is not None and len(bfs_path) < ham_dist:
            stats['shortcut_attempts'] += 1

            if _shortcut_safe_v3(snake, snake_set, bfs_path, food, n, cycle, cycle_index):
                stats['shortcut_safe'] += 1
                stats['shortcut_used'] += 1
                stats['shortcut_savings'] += (ham_dist - len(bfs_path))
                path = bfs_path
                used_shortcut = True

        # 길이별 통계
        if snake_len not in stats['per_length']:
            stats['per_length'][snake_len] = {
                'count': 0,
                'ham_total': 0,
                'used_total': 0,
                'shortcut_count': 0,
                'saving_total': 0,
            }
        pl = stats['per_length'][snake_len]
        pl['count'] += 1
        pl['ham_total'] += ham_dist
        pl['used_total'] += len(path)
        if used_shortcut:
            pl['shortcut_count'] += 1
            pl['saving_total'] += (ham_dist - len(path))

        # 경로 실행
        success = False
        for pos in path:
            if pos in snake_set and pos != snake[-1]:
                return {**stats, 'total_moves': total_moves, 'survived': False, 'rounds': food_round}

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
            return {**stats, 'total_moves': total_moves, 'survived': False, 'rounds': food_round}

    return {**stats, 'total_moves': total_moves, 'survived': True, 'rounds': total_cells - 1}


def stats_worker(args):
    n, seeds = args
    all_stats = []
    for seed in seeds:
        all_stats.append(simulate_with_stats(n, seed))
    return all_stats


def run_stats_experiment(n_values, num_games=50000, num_workers=32):
    base_seeds = list(range(num_games))
    chunk_size = (num_games + num_workers - 1) // num_workers
    seed_chunks = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, num_games)
        if start < end:
            seed_chunks.append(base_seeds[start:end])

    for n in n_values:
        t0 = time.time()
        print(f"\n{'='*70}")
        print(f"n = {n} (격자 2×{n}, 총 {2*n}칸)")
        print(f"{'='*70}")

        jobs = [(n, chunk) for chunk in seed_chunks]
        with Pool(num_workers) as pool:
            results = pool.map(stats_worker, jobs)

        # 결과 합산
        all_stats = []
        for chunk_result in results:
            all_stats.extend(chunk_result)

        survived = sum(1 for s in all_stats if s['survived'])
        avg_moves = sum(s['total_moves'] for s in all_stats) / num_games
        total_attempts = sum(s['shortcut_attempts'] for s in all_stats)
        total_safe = sum(s['shortcut_safe'] for s in all_stats)
        total_used = sum(s['shortcut_used'] for s in all_stats)
        total_savings = sum(s['shortcut_savings'] for s in all_stats)
        total_rounds = sum(s['rounds'] for s in all_stats)

        print(f"생존율: {survived}/{num_games} ({survived/num_games*100:.1f}%)")
        print(f"평균 총 이동거리: {avg_moves:.2f}")
        print(f"")
        print(f"숏컷 통계 (전체 {total_rounds} 라운드):")
        print(f"  BFS < 해밀턴 (시도 가능): {total_attempts} ({total_attempts/total_rounds*100:.1f}%)")
        print(f"  안전 조건 통과:           {total_safe} ({total_safe/max(total_attempts,1)*100:.1f}%)")
        print(f"  실제 사용:               {total_used} ({total_used/total_rounds*100:.1f}%)")
        print(f"  총 아낀 칸:              {total_savings}")
        print(f"  사용 시 평균 절약:        {total_savings/max(total_used,1):.2f}칸")

        # 길이별 통계 합산
        length_stats = {}
        for s in all_stats:
            for length, pl in s['per_length'].items():
                if length not in length_stats:
                    length_stats[length] = {
                        'count': 0, 'ham_total': 0, 'used_total': 0,
                        'shortcut_count': 0, 'saving_total': 0,
                    }
                ls = length_stats[length]
                ls['count'] += pl['count']
                ls['ham_total'] += pl['ham_total']
                ls['used_total'] += pl['used_total']
                ls['shortcut_count'] += pl['shortcut_count']
                ls['saving_total'] += pl['saving_total']

        print(f"\n  {'길이':>4} | {'라운드수':>8} | {'해밀턴평균':>10} | {'실제평균':>10} | {'숏컷빈도':>8} | {'평균절약':>8}")
        print(f"  {'-'*65}")
        for length in sorted(length_stats.keys()):
            ls = length_stats[length]
            cnt = ls['count']
            ham_avg = ls['ham_total'] / cnt
            used_avg = ls['used_total'] / cnt
            sc_rate = ls['shortcut_count'] / cnt * 100
            sc_save = ls['saving_total'] / max(ls['shortcut_count'], 1)
            print(f"  {length:>4} | {cnt:>8} | {ham_avg:>10.2f} | {used_avg:>10.2f} | {sc_rate:>7.1f}% | {sc_save:>8.2f}")

        elapsed = time.time() - t0
        print(f"\n  소요시간: {elapsed:.1f}s")


if __name__ == "__main__":
    print("=" * 70)
    print("2×n Snake 숏컷 전략 상세 통계 분석")
    print(f"코어: {cpu_count()}")
    print("=" * 70)

    run_stats_experiment([5, 10, 20, 50], num_games=50000, num_workers=32)