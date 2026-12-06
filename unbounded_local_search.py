import random
from GA_BOUNDED import ITEMS, CAPACITY
from GA_UNBOUNDED import repair_ub, total_weight_ub, total_value_ub


def is_feasible_ub(solution, items, capacity):
    return total_weight_ub(solution, items) <= capacity


def local_search_ub(sol, items, capacity, max_steps=100):
    """Best-improvement Hill Climbing. Moves: Add (max copies of item j that fit)
    and Swap (remove one copy of i, then add max copies of j). Never worsens the solution."""
    cur = repair_ub(sol, items, capacity)
    w = total_weight_ub(cur, items)
    for _ in range(max_steps):
        best_gain, best_move = 0, None
        for j, (wj, vj) in enumerate(items):                    # Move 1: Add
            k = (capacity - w) // wj
            if k > 0 and k * vj > best_gain:
                best_gain, best_move = k * vj, (j, k, None)
        for i, c in enumerate(cur):                             # Move 2: Swap
            if c == 0: continue
            wi, vi = items[i]
            free = capacity - w + wi
            for j, (wj, vj) in enumerate(items):
                if j == i: continue
                k = free // wj
                gain = k * vj - vi
                if k > 0 and gain > best_gain:
                    best_gain, best_move = gain, (j, k, i)
        if best_move is None:
            break
        j, k, i = best_move
        if i is not None:
            cur[i] -= 1; w -= items[i][0]
        cur[j] += k; w += k * items[j][0]
    return cur


if __name__ == "__main__":
    random.seed(42)
    start = [random.randint(0, 2) for _ in ITEMS]
    start = repair_ub(start, ITEMS, CAPACITY)
    better = local_search_ub(start, ITEMS, CAPACITY)

    print("Before: weight", total_weight_ub(start, ITEMS), "value", total_value_ub(start, ITEMS))
    print("After : weight", total_weight_ub(better, ITEMS), "value", total_value_ub(better, ITEMS))
    assert is_feasible_ub(better, ITEMS, CAPACITY), "capacity exceeded!"
    assert total_value_ub(better, ITEMS) >= total_value_ub(start, ITEMS)
    print("OK: feasible and not worse")
