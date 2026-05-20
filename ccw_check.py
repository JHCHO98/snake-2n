import random
from collections import deque
from multiprocessing import Pool, cpu_count
import time


def build_hamilton_cycle(n):
    cycle = []
    for c in range(n):
        cycle.append((0, c))
    for c in range(n - 1, -1, -1):
        cycle.append((1, c))
    return cycle


def simulate_direction_stats(n, seed):
    """
    양방향 해밀턴에서 CW/CCW 선택 통계 수집
    """
    cycle = build_hamilton_cycle(n)
    cycle_index = {pos: i for i, pos in enumerate(cycle)}
    L = len(cycle)

    rng = random.Random(seed)
    total_cells = 2 * n
    snake = deque([(0, 0)])
    snake_set = {(0, 0)}

    stats = {}  # length -> {cw_count, ccw_count, cw_only, ccw_only, both}

    for _ in range(total_cells - 1):
        empty = [(r, c) for r in range(2) for c in range(n) if (r, c) not in snake_set]
        if not empty:
            break

        food = rng.choice(empty)
        snake_len = len(snake)
        head_idx = cycle_index[snake[0]]
        food_idx = cycle_index[food]

        # CW/CCW 경로 시도
        cw_path = try_hamilton_direction(snake, snake_set, food, cycle, cycle_index, +1)
        ccw_path = try_hamilton_direction(snake, snake_set, food, cycle, cycle_index, -1)

        cw_ok = cw_path is not None
        ccw_ok = ccw_path is not None

        if snake_len not in stats:
            stats[snake_len] = {
                'count': 0,
                'cw_chosen': 0,
                'ccw_chosen': 0,
                'cw_only': 0,      # CW만 가능
                'ccw_only': 0,     # CCW만 가능
                'both': 0,         # 둘 다 가능
                'neither': 0,      # 둘 다 불가 (버그)
                'ccw_shorter': 0,  # CCW가 더 짧은 경우
                'cw_dist_total': 0,
                'ccw_dist_total': 0,
                'chosen_dist_total': 0,
                'both_count_for_dist': 0,
            }

        s = stats[snake_len]
        s['count'] += 1

        if cw_ok and ccw_ok:
            s['both'] += 1
            s['cw_dist_total'] += len(cw_path)
            s['ccw_dist_total'] += len(ccw_path)
            s['both_count_for_dist'] += 1
            if len(ccw_path) < len(cw_path):
                s['ccw_shorter'] += 1
        elif cw_ok and not ccw_ok:
            s['cw_only'] += 1
        elif not cw_ok and ccw_ok:
            s['ccw_only'] += 1
        else:
            s['neither'] += 1

        # 실제 선택
        path = None
        if cw_ok and ccw_ok:
            if len(cw_path) <= len(ccw_path):
                path = cw_path
                s['cw_chosen'] += 1
            else:
                path = ccw_path
                s['ccw_chosen'] += 1
        elif cw_ok:
            path = cw_path
            s['cw_chosen'] += 1
        elif ccw_ok:
            path = ccw_path
            s['ccw_chosen'] += 1
        else:
            return stats, False  # 사망

        s['chosen_dist_total'] += len(path)

        # 경로 실행
        for pos in path:
            if pos in snake_set and pos != snake[-1]:
                return stats, False

            snake.appendleft(pos)
            snake_set.add(pos)

            if pos == food:
                break
            else:
                tail = snake.pop()
                snake_set.discard(tail)

    return stats, True


def try_hamilton_direction(snake, snake_set, food, cycle, cycle_index, direction):
    """해밀턴 사이클 한 방향 시도, 꼬리 빠짐 시뮬레이션 포함"""
    head_idx = cycle_index[snake[0]]
    L = len(cycle)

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


def worker(args):
    n, seeds = args
    all_stats = []
    deaths = 0
    for seed in seeds:
        stats, survived = simulate_direction_stats(n, seed)
        all_stats.append(stats)
        if not survived:
            deaths += 1
    return all_stats, deaths


def run_direction_analysis(n_values, num_games=50000, num_workers=32):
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
        print(f"\n{'=' * 80}")
        print(f"n = {n} (격자 2×{n}, 총 {2 * n}칸)")
        print(f"{'=' * 80}")

        jobs = [(n, chunk) for chunk in seed_chunks]
        with Pool(num_workers) as pool:
            results = pool.map(worker, jobs)

        # 합산
        total_deaths = sum(r[1] for r in results)
        merged = {}
        for all_stats, _ in results:
            for stats in all_stats:
                for length, s in stats.items():
                    if length not in merged:
                        merged[length] = {k: 0 for k in s}
                    for k, v in s.items():
                        merged[length][k] += v

        print(f"사망: {total_deaths}/{num_games}")
        print()
        print(f"{'길이':>4} | {'라운드':>7} | {'CW만':>7} | {'CCW만':>7} | {'둘다':>7} | {'불가':>5} | {'CCW선택':>8} | {'CCW더짧음':>10} | {'둘다일때 CW평균':>14} | {'CCW평균':>8}")
        print(f"  {'-' * 110}")

        for length in sorted(merged.keys()):
            s = merged[length]
            cnt = s['count']
            cw_only_pct = s['cw_only'] / cnt * 100
            ccw_only_pct = s['ccw_only'] / cnt * 100
            both_pct = s['both'] / cnt * 100
            neither = s['neither']
            ccw_chosen_pct = s['ccw_chosen'] / cnt * 100
            both_cnt = s['both_count_for_dist']
            ccw_shorter_pct = s['ccw_shorter'] / max(s['both'], 1) * 100

            if both_cnt > 0:
                avg_cw = s['cw_dist_total'] / both_cnt
                avg_ccw = s['ccw_dist_total'] / both_cnt
            else:
                avg_cw = 0
                avg_ccw = 0

            print(f"  {length:>4} | {cnt:>7} | {cw_only_pct:>6.1f}% | {ccw_only_pct:>6.1f}% | {both_pct:>6.1f}% | {neither:>5} | {ccw_chosen_pct:>7.1f}% | {ccw_shorter_pct:>9.1f}% | {avg_cw:>14.2f} | {avg_ccw:>8.2f}")

        elapsed = time.time() - t0
        print(f"\n  소요시간: {elapsed:.1f}s")


if __name__ == "__main__":
    print("=" * 80)
    print("양방향 해밀턴: CW vs CCW 방향 선택 분석")
    print(f"코어: {cpu_count()}")
    print("=" * 80)

    run_direction_analysis([5, 10, 50], num_games=50000, num_workers=32)