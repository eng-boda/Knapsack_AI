"""
    Selection : Tournament Selection
    Crossover : Two-Point Crossover
    Mutation  : Inversion Mutation
"""
import random


def tournament_selection(pop, fit, k=3):
    """نختار k أفراد عشوائيا ونرجع نسخة من أحسنهم."""
    contestants = random.sample(pop, min(k, len(pop)))
    return max(contestants, key=fit).copy()


def two_point_crossover(male, female):
    """الطرفين من الأب الأول والجزء اللي في النص من الأب التاني."""
    n = len(male)
    if n < 3:                                   # مفيش نقطتين مختلفتين
        return male[:n // 2] + female[n // 2:]
    a, b = sorted(random.sample(range(1, n), 2))
    return male[:a] + female[a:b] + male[b:]


def inversion_mutation(member):
    """نعكس ترتيب الجينات في جزء عشوائي (بيعدل الفرد نفسه)."""
    if len(member) < 2:
        return
    i, j = sorted(random.sample(range(len(member)), 2))
    member[i:j + 1] = member[i:j + 1][::-1]
