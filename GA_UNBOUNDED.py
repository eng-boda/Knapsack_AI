import random
import time

# Dataset shared by every file in the project (GA / Local Search / MA)
from GA_BOUNDED import ITEMS, CAPACITY
from operators import tournament_selection, two_point_crossover, inversion_mutation
N = len(ITEMS)


def total_weight_ub(sol, items): return sum(c * it[0] for c, it in zip(sol, items))
def total_value_ub(sol, items):  return sum(c * it[1] for c, it in zip(sol, items))

def fitness_ub(sol, items, capacity):
    return 0 if total_weight_ub(sol, items) > capacity else total_value_ub(sol, items)

def individual_ub(items, capacity, max_init=3):
    return [random.randint(0, min(max_init, capacity // w)) for w, _ in items]

def repair_ub(sol, items, capacity):
    sol = sol.copy()
    w = total_weight_ub(sol, items)
    while w > capacity:
        # remove one copy of the worst value/weight item
        i = min((k for k, c in enumerate(sol) if c > 0), key=lambda k: items[k][1] / items[k][0])
        sol[i] -= 1
        w -= items[i][0]
    return sol

def grade_ub(pop, items, capacity):
    return sum(fitness_ub(x, items, capacity) for x in pop) / len(pop)

def evolve_ub(pop, items, capacity, retain=0.2, random_select=0.05, mutate=0.05,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    graded = sorted(pop, key=lambda x: fitness_ub(x, items, capacity), reverse=True)
    elite = graded[0].copy()                                    # elitism
    retain_length = max(2, int(len(graded) * retain))
    if selection == "tournament":                               # Tournament Selection, elite in slot 0
        parents = [elite.copy()] + [
            tournament_selection(graded, lambda x: fitness_ub(x, items, capacity), tournament_k)
            for _ in range(retain_length - 1)]
    else:                                                       # original: best + random
        parents = [x.copy() for x in graded[:retain_length]]
        for member in graded[retain_length:]:
           if random_select > random.random():
              parents.append(member.copy())
    for member in parents[1:]:                                  # mutation: change a copy count by +-1
        if mutate > random.random():
            if mutation == "inversion":
                inversion_mutation(member)
            else:
                pos = random.randint(0, len(member) - 1)
                member[pos] = max(0, member[pos] + random.choice([-1, 1]))
    parents = [repair_ub(m, items, capacity) for m in parents]
    children = []
    while len(children) < len(pop) - len(parents):              # one-point crossover + repair
        m, f = random.sample(range(len(parents)), 2)
        if crossover == "two_point":
            child = two_point_crossover(parents[m], parents[f])
        else:
            half = len(parents[m]) // 2
            child = parents[m][:half] + parents[f][half:]
        children.append(repair_ub(child, items, capacity))
    return [elite] + parents[1:] + children


def run_loop(evolve_fn, items, capacity, p_count, generations, seed, **kw):
    random.seed(seed)
    p = [repair_ub(individual_ub(items, capacity), items, capacity) for _ in range(p_count)]
    avg_hist = [grade_ub(p, items, capacity)]
    best = max(p, key=lambda x: fitness_ub(x, items, capacity)).copy()
    best_hist = [fitness_ub(best, items, capacity)]
    t0 = time.time()
    for _ in range(generations):
        p = evolve_fn(p, items, capacity, **kw)
        avg_hist.append(grade_ub(p, items, capacity))
        cur = max(p, key=lambda x: fitness_ub(x, items, capacity))
        if fitness_ub(cur, items, capacity) > fitness_ub(best, items, capacity):
            best = cur.copy()
        best_hist.append(fitness_ub(best, items, capacity))
    return best, best_hist, avg_hist, time.time() - t0




def run_ga_ub(items=ITEMS, capacity=CAPACITY, p_count=100, generations=500, seed=42,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    return run_loop(evolve_ub, items, capacity, p_count, generations, seed,
                    selection=selection, crossover=crossover, mutation=mutation, tournament_k=tournament_k)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    best, best_hist, avg_hist, secs = run_ga_ub()
    print("Total Weight:", total_weight_ub(best, ITEMS))
    print("Total Value :", fitness_ub(best, ITEMS, CAPACITY))
    print("Time        :", round(secs, 2), "s")
    plt.plot(avg_hist, label="Average"); plt.plot(best_hist, label="Best")
    plt.xlabel("Generation"); plt.ylabel("Fitness"); plt.legend(); plt.grid(True)
    plt.title("Unbounded Knapsack - GA"); plt.show()
