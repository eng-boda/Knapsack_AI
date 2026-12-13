import random
import time

# Files from the previous steps (GA + Local Search for 0-1 Knapsack)
from GA_BOUNDED import ITEMS, CAPACITY, individual, repair, fitness, grade, evolve, run_ga
from bounded_local_search import local_search, total_weight, total_value, is_feasible


def memetic_evolve(pop, items, capacity,
                   ls_rate=0.2,
                   ls_steps=50,
                   retain=0.2,
                   random_select=0.05,
                   mutate=0.01,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    """One MA generation = GA evolve() + Local Search on a fraction of the population."""

    # 1) Standard GA step (selection, elitism, mutation, repair, crossover)
    new_pop = evolve(pop, items, capacity, retain, random_select, mutate,selection=selection, crossover=crossover, mutation=mutation, tournament_k=tournament_k)

    # 2) Choose who gets Local Search: the elite (index 0) + a random sample (~ls_rate of the population)
    n_ls = max(1, int(len(new_pop) * ls_rate))
    chosen = {0} | set(random.sample(range(1, len(new_pop)), n_ls - 1))

    # 3) Lamarckian replacement: the improved individual replaces the original
    for idx in chosen:
        new_pop[idx] = local_search(new_pop[idx], items, capacity, max_steps=ls_steps)

    # 4) Elitism: keep the best individual in slot 0
    best_idx = max(range(len(new_pop)),
                   key=lambda k: fitness(new_pop[k], items, capacity))
    new_pop[0], new_pop[best_idx] = new_pop[best_idx], new_pop[0]

    return new_pop


def run_ma(items=ITEMS, capacity=CAPACITY, p_count=100, generations=500, seed=42,
           ls_rate=0.2, ls_steps=50,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    """Plain MA run. Returns (best_solution, best_fitness_history, avg_fitness_history, seconds)."""
    random.seed(seed)
    n = len(items)
    p = [repair(individual(n), items, capacity) for _ in range(p_count)]
    avg_hist = [grade(p, items, capacity)]
    best = max(p, key=lambda x: fitness(x, items, capacity)).copy()
    best_hist = [fitness(best, items, capacity)]
    t0 = time.time()
    for _ in range(generations):
        p = memetic_evolve(p, items, capacity, ls_rate=ls_rate, ls_steps=ls_steps,selection=selection, crossover=crossover, mutation=mutation, tournament_k=tournament_k)
        avg_hist.append(grade(p, items, capacity))
        cur = max(p, key=lambda x: fitness(x, items, capacity))
        if fitness(cur, items, capacity) > fitness(best, items, capacity):
            best = cur.copy()
        best_hist.append(fitness(best, items, capacity))
    return best, best_hist, avg_hist, time.time() - t0


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    ga_best, ga_best_hist, ga_avg_hist, ga_secs = run_ga()
    ma_best, ma_best_hist, ma_avg_hist, ma_secs = run_ma()

    for name, sol, secs in [("GA", ga_best, ga_secs), ("MA", ma_best, ma_secs)]:
        assert is_feasible(sol, ITEMS, CAPACITY), "capacity exceeded!"
        print(name, "| Total Weight:", total_weight(sol, ITEMS),
              "| Total Value:", total_value(sol, ITEMS),
              "| Time:", round(secs, 2), "s")

    plt.plot(ga_best_hist, label="GA Best")
    plt.plot(ma_best_hist, label="MA Best")
    plt.plot(ga_avg_hist, label="GA Average", linestyle="--")
    plt.plot(ma_avg_hist, label="MA Average", linestyle="--")
    plt.xlabel("Generation"); plt.ylabel("Fitness"); plt.legend(); plt.grid(True)
    plt.title("0-1 Knapsack - GA vs MA"); plt.show()
