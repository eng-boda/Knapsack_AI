"""
compare_methods.py - يقارن كل تركيبات الطرق القديمة والجديدة (8 تركيبات)
    python compare_methods.py                     # تشغيل كامل
    python compare_methods.py --gens 100 --seeds 2   # تجربة سريعة
"""
import argparse
from itertools import product

import pandas as pd

import engine as E

parser = argparse.ArgumentParser()
parser.add_argument("--gens", type=int, default=500)
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--problem", choices=["bounded", "unbounded", "both"], default="both")
args = parser.parse_args()
problems = {"bounded": [E.BOUNDED], "unbounded": [E.UNBOUNDED],
            "both": [E.BOUNDED, E.UNBOUNDED]}[args.problem]

rows = []
for problem, algo in product(problems, [E.GA, E.MA]):
    optimum = E.exact_optimum(E.DEFAULT_ITEMS, E.DEFAULT_CAPACITY, problem == E.UNBOUNDED)
    for sel, cro, mut in product(["truncation", "tournament"],
                                 ["one_point", "two_point"],
                                 ["default", "inversion"]):
        for seed in range(42, 42 + args.seeds):
            r = E.run_algorithm(problem, algo, E.DEFAULT_ITEMS, E.DEFAULT_CAPACITY,
                                generations=args.gens, seed=seed,
                                methods=dict(selection=sel, crossover=cro, mutation=mut))
            rows.append(dict(problem=problem, algo=algo, selection=sel, crossover=cro,
                             mutation=mut, seed=seed, value=r["value"],
                             gap_pct=100 * (optimum - r["value"]) / optimum,
                             avg_fitness=r["avg_hist"][-1], seconds=r["secs"]))
        print("done:", problem, algo, sel, cro, mut)

keys = ["problem", "algo", "selection", "crossover", "mutation"]
summary = (pd.DataFrame(rows)
           .groupby(keys, sort=False)[["value", "gap_pct", "avg_fitness", "seconds"]]
           .mean().round(3).reset_index())
pd.DataFrame(rows).to_csv("methods_runs.csv", index=False)
summary.to_csv("methods_summary.csv", index=False)
print(summary.to_string(index=False))
