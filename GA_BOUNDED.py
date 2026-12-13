
import random
import time
from functools import lru_cache
from operators import tournament_selection, two_point_crossover, inversion_mutation

# Dataset shared by every file in the project (GA / Local Search / MA)
ITEMS = [
    (12, 24), (7, 13), (25, 45), (18, 35), (9, 20),
    (30, 55), (14, 28), (22, 40), (5, 12), (16, 31),
    (11, 23), (27, 48), (8, 17), (20, 38), (35, 65),
    (13, 26), (6, 14), (24, 44), (19, 36), (10, 21),
    (32, 60), (15, 29), (28, 52), (4, 9), (17, 33),
    (21, 39), (9, 19), (26, 47), (12, 25), (31, 58),
    (18, 34), (7, 15), (23, 42), (14, 27), (29, 54),
    (11, 22), (34, 63), (16, 30), (5, 11), (20, 37),
    (25, 46), (8, 16), (33, 61), (13, 25), (19, 35),
    (6, 13), (27, 50), (15, 28), (22, 41), (10, 20),
    (36, 68), (17, 32), (24, 43), (9, 18), (30, 56),
    (12, 23), (28, 51), (4, 10), (21, 40), (14, 26),
    (32, 59), (18, 33), (7, 14), (26, 49), (11, 21),
    (35, 66), (16, 29), (23, 41), (5, 10), (29, 53),
    (13, 24), (20, 36), (8, 15), (34, 62), (15, 27),
    (25, 45), (10, 19), (31, 57), (19, 34), (6, 12),
    (27, 49), (12, 22), (33, 60), (17, 31), (22, 39),
    (9, 17), (36, 67), (14, 25), (24, 42), (7, 13),
    (30, 55), (18, 32), (11, 20), (28, 50), (5, 9),
    (21, 38), (16, 28), (32, 58), (13, 23), (26, 46),
]
CAPACITY = 500
N = len(ITEMS)

def individual(length):
    return [
        random.randint(0, 1)
        for _ in range(length)
    ]


def population(count, length):
    return [
        individual(length)
        for _ in range(count)
    ]


@lru_cache(maxsize=100000)  # was maxsize=None (unbounded memory growth)
def _fitness(individual, items, capacity):

    total_weight = 0
    total_value = 0

    for i in range(len(individual)):

        if individual[i] == 1:
            total_weight += items[i][0]
            total_value += items[i][1]

    if total_weight > capacity:
        return 0

    return total_value


def fitness(individual, items, capacity):

    individual = tuple(individual)
    items = tuple(tuple(item) for item in items)

    return _fitness(individual, items, capacity)


def grade(pop, items, capacity):

    total_pop = [
        fitness(x, items, capacity)
        for x in pop
    ]

    return sum(total_pop) / len(pop)


def repair(individual, items, capacity):

    individual = individual.copy()

    total_weight = sum(
        individual[i] * items[i][0]
        for i in range(len(individual))
    )

    while total_weight > capacity:

        selected = [
            i for i in range(len(individual))
            if individual[i] == 1
        ]

        worst_item = min(
            selected,
            key=lambda i: items[i][1] / items[i][0]
        )

        individual[worst_item] = 0
        total_weight -= items[worst_item][0]

    return individual


def evolve(pop, items, capacity,
           retain=0.2,
           random_select=0.05,
           mutate=0.01,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):

    # Selection
    graded = [
        (fitness(x, items, capacity), x)
        for x in pop
    ]

    graded.sort(key=lambda x: x[0], reverse=True)
    graded = [x[1] for x in graded]

    # Elitism
    elite = graded[0].copy()

    # Retain best individuals
    retain_length = max(2, int(len(graded) * retain))
    if selection == "tournament":
        # Tournament Selection (the elite stays in slot 0)
        parents = [elite.copy()] + [
            tournament_selection(graded, lambda x: fitness(x, items, capacity), tournament_k)
            for _ in range(retain_length - 1)
        ]
    else:
        # Retain best individuals
        parents = [x.copy() for x in graded[:retain_length]]

        # Random selection
        for member in graded[retain_length:]:
            if random_select > random.random():
                parents.append(member.copy())

    # Mutation
    for member in parents[1:]:
        if mutate > random.random():
            if mutation == "inversion":
                inversion_mutation(member)
                continue

            pos_to_mutate = random.randint(
                0, len(member) - 1
            )

            member[pos_to_mutate] = 1 - member[pos_to_mutate]

    # Repair after mutation
    parents = [
        repair(member, items, capacity)
        for member in parents
    ]

    # Crossover
    parents_length = len(parents)
    desired_length = len(pop) - len(parents)

    children = []

    while len(children) < desired_length:

        male = random.randint(0, parents_length - 1)
        female = random.randint(0, parents_length - 1)

        if male != female:

            male = parents[male]
            female = parents[female]

            if crossover == "two_point":
                child = two_point_crossover(male, female)
            else:
                half = len(male) // 2
                child = male[:half] + female[half:]

            # Repair child
            child = repair(child, items, capacity)

            children.append(child)

    # Next Generation
    new_population = [elite] + parents[1:] + children

    return new_population


def run_ga(items=ITEMS, capacity=CAPACITY, p_count=100, generations=500, seed=42,selection="truncation", crossover="one_point", mutation="default", tournament_k=3):
    """Plain GA run. Returns (best_solution, best_fitness_history, avg_fitness_history, seconds)."""
    random.seed(seed)
    n = len(items)
    p = [repair(individual(n), items, capacity) for _ in range(p_count)]
    avg_hist = [grade(p, items, capacity)]
    best = max(p, key=lambda x: fitness(x, items, capacity)).copy()
    best_hist = [fitness(best, items, capacity)]
    t0 = time.time()
    for _ in range(generations):
        p = evolve(p, items, capacity,selection=selection, crossover=crossover, mutation=mutation, tournament_k=tournament_k)
        avg_hist.append(grade(p, items, capacity))
        cur = max(p, key=lambda x: fitness(x, items, capacity))
        if fitness(cur, items, capacity) > fitness(best, items, capacity):
            best = cur.copy()
        best_hist.append(fitness(best, items, capacity))
    return best, best_hist, avg_hist, time.time() - t0


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    best, best_hist, avg_hist, secs = run_ga()
    print("Total Weight:", sum(best[i] * ITEMS[i][0] for i in range(N)))
    print("Total Value :", fitness(best, ITEMS, CAPACITY))
    print("Time        :", round(secs, 2), "s")
    plt.plot(avg_hist, label="Average"); plt.plot(best_hist, label="Best")
    plt.xlabel("Generation"); plt.ylabel("Fitness"); plt.legend(); plt.grid(True)
    plt.title("0-1 Knapsack - GA"); plt.show()
