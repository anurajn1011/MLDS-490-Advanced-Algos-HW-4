"""
bo_search.py

Bayesian optimization of batch size and activation using the bayesian-optimization package.
"""
from bayes_opt import BayesianOptimization

from genetic_algorithm import mini_batch_size, ACT_NAMES

def decode_bo(batch_size_cont, act_cont):
    """Map continuous BO inputs onto the same discrete grid the GA searches. The library does not handle discrete."""
    b_idx = int(round((batch_size_cont - 16) / 16))
    b_idx = min(max(b_idx, 0), len(mini_batch_size) - 1) # clip to valid grid
    a_idx = min(max(int(act_cont), 0), len(ACT_NAMES) - 1) # [0,1)->relu, [1,2)->sigmoid, [2,3)->tanh
    return int(mini_batch_size[b_idx]), ACT_NAMES[a_idx]

def bayesian_optimization(fitness_func, init_points=5, n_iter=15, seed=0, verbose=2):
    """
    Returns (best_bs, best_act), best_fitness, history. history["evals"] is the sequence of (batch_size, act, fitness), in query order.
    """
    cache = {} # config mapped fitness, so repeated configs aren't retrained
    evals = []

    def black_box(batch_size, act):
        key = decode_bo(batch_size, act)
        if key not in cache:
            cache[key] = fitness_func(*key) # validation macro-F1 at convergence
        evals.append((key[0], key[1], cache[key]))
        return cache[key]

    optimizer = BayesianOptimization(
        f=black_box,
        pbounds={"batch_size": (16, 1024), "act": (0, 2.999)},
        random_state=seed,
        verbose=verbose, # 2 prints every probe
    )
    optimizer.maximize(init_points=init_points, n_iter=n_iter)

    best = optimizer.max
    best_cfg = decode_bo(best["params"]["batch_size"], best["params"]["act"])
    history = {"evals": evals, "n_unique_trainings": len(cache), "raw": optimizer.res}
    return best_cfg, best["target"], history