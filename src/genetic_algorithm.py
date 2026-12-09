'''
genetic_algorithm.py

Contains code related to the implementation of the genetic algorithm.
'''

import math
import numpy as np

import model

### Hyperparams for tuning
mini_batch_size = np.arange(16, 1025, 16)  # From 16 to 1024 with step size of 16. 64 different batch sizes. 
ACT_NAMES = list(model.activation_funcs.keys()) # ["relu", "sigmoid", "tanh"]
B_BITS, ACT_BITS = 6, 2 # 6 bits for batch size, 2 for activation function
CHROM_LEN = B_BITS + ACT_BITS

### Helpers
def _bits_to_int(bits):
    """Join bits into a string and then treats them as an integer. This way, each unique child is represented by a single integer."""
    return int("".join(map(str, bits)), 2)

def _is_valid(chrom):
    """Check if the activation function is valid and not 3 or greater."""
    return _bits_to_int(chrom[B_BITS:]) < len(ACT_NAMES)

def _random_valid(rng):
    """Generate random bit strings of the chromosome length and return only if it is a valid configuration."""
    while True:
        chrom = rng.integers(0, 2, CHROM_LEN) 
        if _is_valid(chrom):
            return chrom

def _decode(chrom):
    """Convert bits into integer and acquire the appropriate batch size and activation function at those indices."""
    b_idx = _bits_to_int(chrom[:B_BITS])
    a_idx = _bits_to_int(chrom[B_BITS:])
    return int(mini_batch_size[b_idx]), ACT_NAMES[a_idx]

def _repair(chrom, rng):
    """When we get a child chromosome with 11 as its activation bits, we do not scrap the entire chromosome but only sample the activation bits."""
    chrom = chrom.copy()
    while not _is_valid(chrom):
        chrom[B_BITS:] = rng.integers(0, 2, ACT_BITS)
    return chrom

### The Genetic Algorithm.
def genetic_algorithm(fitness_func, pop_size=10, n_generations=10, crossover_prob=0.8, mutation_prob=0.05, max_age=3, n_offspring=None, seed=0):
    '''
        Tuning the hyperparameters of the model. Roulette wheel parent selection, one point crossover, bit flip mutation, age based survivor selection.
        
        Returns best (batch_size, activation_name), best fitness, and a history dict.
    '''
    rng = np.random.default_rng(seed)
    cache = {}  # (batch_size, act_name) mapped to fitness; avoids re-training duplicates
    if n_offspring is None:
        n_offspring = math.ceil(pop_size / (max_age + 1))   # 10 / 4 so 3 offspring per generation

    def fitness(chrom):
        key = _decode(chrom)
        if key not in cache:
            bs, act = key
            cache[key] = fitness_func(bs, act)  # validation macro-F1
        return cache[key]

    # Population: list of dicts holding chromosome and age
    pop = [{"chrom": _random_valid(rng), "age": 0} for _ in range(pop_size)]
    history = {"avg": [], "best": [], "n_unique": [], "n_evals": [], "mean_age": [], "best_config": [], "pop": [], "cache": None}

    def log(pop):
        fits = np.array([fitness(p["chrom"]) for p in pop])
        history["avg"].append(fits.mean())
        history["best"].append(fits.max())
        history["n_unique"].append(len({_decode(p["chrom"]) for p in pop}))
        history["n_evals"].append(len(cache))
        history["mean_age"].append(np.mean([p["age"] for p in pop]))
        history["best_config"].append(_decode(pop[int(fits.argmax())]["chrom"]))
        history["pop"].append([(*_decode(p["chrom"]), fits[k], p["age"]) for k, p in enumerate(pop)])

    log(pop)  # generation 0

    for gen in range(1, n_generations + 1):
        fits = np.array([fitness(p["chrom"]) for p in pop])
        probs = (fits + 1e-8) / (fits + 1e-8).sum() # roulette wheel

        # Creating offspring
        offspring = []
        while len(offspring) < n_offspring:
            i, j = rng.choice(len(pop), size=2, p=probs) # with replacement
            p1, p2 = pop[i]["chrom"].copy(), pop[j]["chrom"].copy()

            if rng.random() < crossover_prob:
                cut = rng.integers(1, CHROM_LEN)# one point crossover, cut in [1, L-1]
                c1 = np.concatenate([p1[:cut], p2[cut:]])
                c2 = np.concatenate([p2[:cut], p1[cut:]])
            else:
                c1, c2 = p1, p2

            for c in (c1, c2):
                flip = rng.random(CHROM_LEN) < mutation_prob
                c = np.where(flip, 1 - c, c)
                if not _is_valid(c): # We resample only the activation bits, preserve rest of the chromosome.
                    c = _repair(c, rng)
                offspring.append({"chrom": c, "age": 0})
                if len(offspring) == n_offspring:
                    break

        # Age based selection
        for p in pop:
            p["age"] += 1
        pool = [p for p in pop if p["age"] <= max_age] + offspring  # old individuals die
        # If still over capacity, drop the oldest first (in the event of ties, drop the lowest fitness first)
        pool.sort(key=lambda p: (p["age"], -fitness(p["chrom"])))
        pop = pool[:pop_size]

        log(pop)

    fits = np.array([fitness(p["chrom"]) for p in pop])
    best = pop[int(fits.argmax())]
    best_bs, best_act = _decode(best["chrom"])
    history["cache"] = dict(cache)   # every config trained, useful for later tests
    return (best_bs, best_act), fits.max(), history