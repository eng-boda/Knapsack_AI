import random
import time

# Files from the previous steps (GA + Local Search for Unbounded Knapsack)
from GA_BOUNDED import ITEMS, CAPACITY
from GA_UNBOUNDED import (individual_ub, repair_ub, fitness_ub, grade_ub, evolve_ub,
                          total_weight_ub, total_value_ub, run_loop, run_ga_ub)
from unbounded_local_search import local_search_ub


def memetic_evolve_ub(pop, items, capacity, ls_rate=0.2, ls_steps=50,
                      retain=0.2, random_select=0.05, mutate=0.05,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    new_pop = evolve_ub(pop, items, capacity, retain, random_select, mutate,selection=selection, crossover=crossover, mutation=mutation, tournament_k=tournament_k)   # GA step
    n_ls = max(1, int(len(new_pop) * ls_rate))
    chosen = {0} | set(random.sample(range(1, len(new_pop)), n_ls - 1))        # elite + random sample
    for idx in chosen:
        new_pop[idx] = local_search_ub(new_pop[idx], items, capacity, max_steps=ls_steps)
    best_idx = max(range(len(new_pop)), key=lambda k: fitness_ub(new_pop[k], items, capacity))
    new_pop[0], new_pop[best_idx] = new_pop[best_idx], new_pop[0]              # keep elite first
    return new_pop


def run_ma_ub(items=ITEMS, capacity=CAPACITY, p_count=100, generations=500, seed=42,
              ls_rate=0.2, ls_steps=50,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    return run_loop(memetic_evolve_ub, items, capacity, p_count, generations, seed,
                ls_rate=ls_rate, ls_steps=ls_steps,selection=selection, crossover=crossover, mutation=mutation, tournament_k=tournament_k)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    ga_best, ga_best_hist, ga_avg_hist, ga_secs = run_ga_ub()
    ma_best, ma_best_hist, ma_avg_hist, ma_secs = run_ma_ub()

    for name, sol, secs in [("GA", ga_best, ga_secs), ("MA", ma_best, ma_secs)]:
        assert total_weight_ub(sol, ITEMS) <= CAPACITY, "capacity exceeded!"
        print(name, "| Total Weight:", total_weight_ub(sol, ITEMS),
              "| Total Value:", total_value_ub(sol, ITEMS),
              "| Time:", round(secs, 2), "s")
    print("Upper bound:", int(CAPACITY * max(v / w for w, v in ITEMS)))

    plt.plot(ga_best_hist, label="GA Best")
    plt.plot(ma_best_hist, label="MA Best")
    plt.plot(ga_avg_hist, label="GA Average", linestyle="--")
    plt.plot(ma_avg_hist, label="MA Average", linestyle="--")
    plt.xlabel("Generation"); plt.ylabel("Fitness"); plt.legend(); plt.grid(True)
    plt.title("Unbounded Knapsack - GA vs MA"); plt.show()
