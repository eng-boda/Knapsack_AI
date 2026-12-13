"""
engine.py - thin adapter between the Streamlit GUI and the existing project code.

NO algorithm is re-implemented here. Everything is delegated to the original files:
    GA_BOUNDED.py / GA_UNBOUNDED.py          -> run_ga, run_ga_ub, evolve, evolve_ub, ...
    MA_BOUNDED.py / MA_UNBOUNDED.py          -> run_ma, run_ma_ub, memetic_evolve, memetic_evolve_ub
    bounded_local_search.py / unbounded_...  -> local search (called internally by the MA)

Two execution paths:
  1. DEFAULT  : calls the project's own run_ga / run_ma / run_ga_ub / run_ma_ub directly.
  2. ADVANCED : the user customises retain / random_select / mutate. The run_* functions do not
                expose those, so a small harness loop (same structure as run_ga / run_loop)
                calls the project's own evolve / memetic_evolve with those keyword arguments.
"""
import inspect
import random
import time

import pandas as pd

import GA_BOUNDED as gb
import GA_UNBOUNDED as gu
from MA_BOUNDED import memetic_evolve, run_ma
from MA_UNBOUNDED import memetic_evolve_ub, run_ma_ub
from bounded_local_search import total_weight, total_value
from GA_UNBOUNDED import total_weight_ub, total_value_ub

BOUNDED = "0-1 Knapsack"
UNBOUNDED = "Unbounded Knapsack"
GA = "GA"
MA = "MA"

DEFAULT_ITEMS = [tuple(it) for it in gb.ITEMS]
DEFAULT_CAPACITY = int(gb.CAPACITY)


def _defaults(fn):
    p = inspect.signature(fn).parameters
    return {k: p[k].default for k in ("retain", "random_select", "mutate")}


# Operator defaults are read from the real function signatures (not hardcoded).
DEFAULT_OPERATORS = {
    BOUNDED: _defaults(gb.evolve),
    UNBOUNDED: _defaults(gu.evolve_ub),
}


# ------------------------------------------------------------------ helpers
def df_to_items(df):
    """DataFrame(weight, value) -> list of (int, int). Drops invalid rows."""
    d = df.dropna()
    d = d[(d["weight"] > 0) & (d["value"] >= 0)]
    return [(int(round(w)), int(round(v))) for w, v in zip(d["weight"], d["value"])]


def weight_value(problem, sol, items):
    if problem == BOUNDED:
        return total_weight(sol, items), total_value(sol, items)
    return total_weight_ub(sol, items), total_value_ub(sol, items)


def exact_optimum(items, capacity, unbounded):
    """
    Exact dynamic-programming optimum, used ONLY as an independent reference line/gap.
    It is not an output of GA/MA and is never presented as one.
    """
    dp = [0] * (capacity + 1)
    for w, v in items:
        rng = range(w, capacity + 1) if unbounded else range(capacity, w - 1, -1)
        for c in rng:
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    return dp[capacity]


def solution_frame(problem, sol, items):
    """Best solution as a table (one row per selected item)."""
    rows = []
    for i, c in enumerate(sol):
        if c > 0:
            w, v = items[i]
            rows.append({
                "Item": i, "Weight": w, "Value": v,
                "Value/Weight": round(v / w, 4), "Copies": int(c),
                "Total weight": w * int(c), "Total value": v * int(c),
            })
    return pd.DataFrame(rows, columns=["Item", "Weight", "Value", "Value/Weight",
                                       "Copies", "Total weight", "Total value"])


def convergence_frame(res):
    return pd.DataFrame({
        "generation": range(len(res["best_hist"])),
        "best_fitness": res["best_hist"],
        "average_fitness": res["avg_hist"],
    })


# ------------------------------------------------------------------ advanced path
def _harness(problem, algo, items, capacity, pop_count, generations, seed,
             ls_rate, ls_steps, operators, progress_cb, methods):
    """Same loop structure as run_ga / run_loop, but forwards custom operator kwargs
    to the project's own evolve()/memetic_evolve()."""
    n = len(items)
    kw = {**operators, **methods}
    if problem == BOUNDED:
        init = lambda: gb.repair(gb.individual(n), items, capacity)
        fit = lambda s: gb.fitness(s, items, capacity)
        grade = lambda p: gb.grade(p, items, capacity)
        evolve = memetic_evolve if algo == MA else gb.evolve
    else:
        init = lambda: gu.repair_ub(gu.individual_ub(items, capacity), items, capacity)
        fit = lambda s: gu.fitness_ub(s, items, capacity)
        grade = lambda p: gu.grade_ub(p, items, capacity)
        evolve = memetic_evolve_ub if algo == MA else gu.evolve_ub
    if algo == MA:
        kw.update(ls_rate=ls_rate, ls_steps=ls_steps)

    random.seed(seed)
    pop = [init() for _ in range(pop_count)]
    avg_hist = [grade(pop)]
    best = max(pop, key=fit).copy()
    best_hist = [fit(best)]
    t0 = time.time()
    for g in range(generations):
        pop = evolve(pop, items, capacity, **kw)
        avg_hist.append(grade(pop))
        cur = max(pop, key=fit)
        if fit(cur) > fit(best):
            best = cur.copy()
        best_hist.append(fit(best))
        if progress_cb and (g % 5 == 0 or g == generations - 1):
            progress_cb((g + 1) / generations)
    return best, best_hist, avg_hist, time.time() - t0


# ------------------------------------------------------------------ public API
def run_algorithm(problem, algo, items, capacity, pop_count=100, generations=500, seed=42,
                  ls_rate=0.2, ls_steps=50, operators=None, progress_cb=None, methods=None):
    """
    Run one algorithm and return a standardised result dict.
    operators=None  -> the project's own run_* function is called directly.
    operators={...} -> harness path (retain / random_select / mutate).
    """
    items = [tuple(int(x) for x in it) for it in items]
    capacity = int(capacity)
    methods = dict(methods or {})          # selection / crossover / mutation

    if operators is None:
        if problem == BOUNDED:
            if algo == GA:
                out = gb.run_ga(items=items, capacity=capacity, p_count=pop_count,
                                generations=generations, seed=seed, **methods)
            else:
                out = run_ma(items=items, capacity=capacity, p_count=pop_count,
                             generations=generations, seed=seed,
                             ls_rate=ls_rate, ls_steps=ls_steps, **methods)
        else:
            if algo == GA:
                out = gu.run_ga_ub(items=items, capacity=capacity, p_count=pop_count,
                                   generations=generations, seed=seed, **methods)
            else:
                out = run_ma_ub(items=items, capacity=capacity, p_count=pop_count,
                                generations=generations, seed=seed,
                                ls_rate=ls_rate, ls_steps=ls_steps, **methods)
        if progress_cb:
            progress_cb(1.0)
    else:
        out = _harness(problem, algo, items, capacity, pop_count, generations, seed,
                       ls_rate, ls_steps, operators, progress_cb, methods)

    best, best_hist, avg_hist, secs = out
    weight, value = weight_value(problem, best, items)
    if weight > capacity:
        raise RuntimeError(f"{algo} returned an infeasible solution ({weight} > {capacity}).")

    return {
        "problem": problem, "algo": algo, "items": items, "capacity": capacity,
        "solution": list(best), "best_hist": list(best_hist), "avg_hist": list(avg_hist),
        "secs": float(secs), "weight": int(weight), "value": int(value),
        "params": {"population": pop_count, "generations": generations, "seed": seed,
                   "ls_rate": ls_rate if algo == MA else None,
                   "ls_steps": ls_steps if algo == MA else None,
                   "operators": "custom" if operators else "project defaults",
                   "selection": "truncation", "crossover": "one_point", "mutation": "default",
                   **methods,
                   **({k: v for k, v in operators.items()} if operators else {})},
    }