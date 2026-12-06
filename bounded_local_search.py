import random
from GA_BOUNDED import ITEMS, CAPACITY, repair, fitness


def total_weight(solution, items):
    return sum(s * it[0] for s, it in zip(solution, items))


def total_value(solution, items):
    return sum(s * it[1] for s, it in zip(solution, items))


def is_feasible(solution, items, capacity):
    return total_weight(solution, items) <= capacity


def local_search(solution, items, capacity, max_steps=100):
    """Best-improvement Hill Climbing with Bit Flip + Item Swap."""
    current = repair(solution, items, capacity)      # step 0: make it feasible
    w = total_weight(current, items)
    v = total_value(current, items)

    for _ in range(max_steps):
        best_gain, best_move = 0, None
        inside = [i for i, s in enumerate(current) if s == 1]
        outside = [j for j, s in enumerate(current) if s == 0]

        # Move 1: Bit Flip (add item j if it fits)
        for j in outside:
            if w + items[j][0] <= capacity and items[j][1] > best_gain:
                best_gain, best_move = items[j][1], ("flip", j, None, items[j][0])

        # Move 2: Item Swap (remove i, add j)
        for i in inside:
            wi, vi = items[i]
            for j in outside:
                wj, vj = items[j]
                gain = vj - vi
                if gain > best_gain and w - wi + wj <= capacity:
                    best_gain, best_move = gain, ("swap", j, i, wj - wi)

        if best_move is None:                         # local optimum reached
            break
        kind, j, i, dw = best_move
        current[j] = 1
        if kind == "swap":
            current[i] = 0
        w += dw
        v += best_gain

    return current


if __name__ == "__main__":
    random.seed(42)
    n = len(ITEMS)
    start = repair([random.randint(0, 1) for _ in range(n)], ITEMS, CAPACITY)
    better = local_search(start, ITEMS, CAPACITY)

    print("Before: weight", total_weight(start, ITEMS), "value", total_value(start, ITEMS))
    print("After : weight", total_weight(better, ITEMS), "value", total_value(better, ITEMS))
    assert is_feasible(better, ITEMS, CAPACITY), "capacity exceeded!"
    assert total_value(better, ITEMS) >= total_value(start, ITEMS)
    print("OK: feasible and not worse")
