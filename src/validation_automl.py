'''
validation_automl.py

Edge case and validation testing for the genetic algorithm and Bayesian optimization.
Run from the repo root: python3 src/validations/validation_automl.py
'''

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))# src/, so the project modules can import each other
sys.path.insert(0, str(HERE))
import genetic_algorithm as ga
import bo_search as bo
from val_common import check, section, finish

RUN_REAL = True # retrains the real model (about 15 + a few runs)
RUN_ABLATIONS = True # synthetic landscape
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
SEEDS = range(10)

### Synthetic landscape with a known optimum: tanh at B=256 scores 0.92
BASE = {"relu": 0.90, "sigmoid": 0.85, "tanh": 0.92}
def landscape(b, a):
    return BASE[a] - 0.02 * ((np.log2(b) - 8) / 2) ** 2
ALL_CFG = [(int(b), a) for b in ga.mini_batch_size for a in ga.ACT_NAMES]  # all 192 configs
TRUE_BEST = max(landscape(*c) for c in ALL_CFG)

def counting(fn):
    calls = []
    def f(b, a):
        calls.append((b, a))
        return fn(b, a)
    return f, calls

def run_ga(fn, seed=0, **kw):
    return ga.genetic_algorithm(fn, **{**dict(pop_size=10, n_generations=15), **kw}, seed=seed)

def run_bo(fn, seed=0, init_points=5, n_iter=15):
    return bo.bayesian_optimization(fn, init_points=init_points, n_iter=n_iter, seed=seed, verbose=0)

def random_best(fn, n, seed):
    rng = np.random.default_rng(1000 + seed)
    return max(fn(*ALL_CFG[i]) for i in rng.choice(len(ALL_CFG), n, replace=False))

### GA edge cases
def e_encoding():
    section("E1 ENCODING: only activation code 11 is invalid, valid patterns cover the whole grid")
    ok_valid, decoded = True, set()
    for b in range(64):
        for a in range(4):
            chrom = np.array([int(x) for x in format(b, "06b") + format(a, "02b")])
            valid = ga._is_valid(chrom)
            ok_valid &= (valid == (a < 3))
            if valid:
                decoded.add(ga._decode(chrom))
    check("E1a exactly the patterns with activation 11 are invalid", ok_valid)
    bs = sorted({d[0] for d in decoded})
    ok = len(decoded) == 192 and all(isinstance(x, int) and x % 16 == 0 and 16 <= x <= 1024 for x in bs)
    check("E1b 192 distinct configs, integer batch sizes (multiples of 16) within [16, 1024]", ok, f"{len(decoded)} configs, {bs[0]} to {bs[-1]}")

def e_repair():
    section("E2 REPAIR: keeps batch-size bits, result is valid, no bias across activations")
    rng = np.random.default_rng(0)
    kept, valid, counts = True, True, np.zeros(3)
    for _ in range(3000):
        c = np.concatenate([rng.integers(0, 2, ga.B_BITS), [1, 1]])
        before = c.copy()
        r = ga._repair(c, rng)
        valid &= ga._is_valid(r)
        kept &= np.array_equal(r[:ga.B_BITS], before[:ga.B_BITS]) and np.array_equal(c, before)
        counts[ga._bits_to_int(r[ga.B_BITS:])] += 1
    check("E2a repaired chromosomes are valid and keep their batch-size bits", valid and kept)
    fr = counts / counts.sum()
    check("E2b repair is unbiased across the 3 activations", np.all(np.abs(fr - 1 / 3) < 0.04), f"freq = {np.round(fr, 3)}")

def e_age():
    section("E3 AGE-BASED SELECTION actually uses age (regression test for the full-replacement bug)")
    _, _, h = run_ga(landscape)
    ages = [r[3] for gen in h["pop"] for r in gen]
    check("E3a ages never exceed max_age, and max_age is reached (so it binds)", max(ages) == 3, f"max age = {max(ages)}")
    check("E3b mean age > 0 from generation 1 on", all(m > 0 for m in h["mean_age"][1:]), f"last mean ages = {np.round(h['mean_age'][-3:], 2)}")
    _, _, h_full = run_ga(landscape, n_offspring=10)
    check("E3c n_offspring = pop_size reproduces the old full replacement (all ages 0)", all(m == 0 for m in h_full["mean_age"]))

def e_cache():
    section("E4 CACHE: no configuration is trained twice (GA)")
    f, calls = counting(landscape)
    _, _, h = run_ga(f)
    check("E4a fitness never called twice for the same config, and n_evals matches real calls",
          len(calls) == len(set(calls)) and h["n_evals"][-1] == len(calls), f"{len(calls)} calls")

def e_degenerate():
    section("E5 DEGENERATE FITNESS: every run diverged (all-zero fitness)")
    try:
        _, best, _ = run_ga(lambda b, a: 0.0)
        ok = np.isfinite(best) and best == 0.0
    except Exception as e:
        ok = False
        print("\t", repr(e))
    check("E5a all-zero fitness: roulette stays finite and the GA completes", ok)

### BO edge cases
def b_decode():
    section("B1 BO DECODING: continuous inputs map onto the same 192-config grid as the GA")
    reach = all(bo.decode_bo(float(b), i + 0.5) == (int(b), a) for b in ga.mini_batch_size for i, a in enumerate(ga.ACT_NAMES))
    check("B1a every one of the 192 configs is reachable from the continuous space", reach)
    ok = (bo.decode_bo(16, 0) == (16, "relu") and bo.decode_bo(1024, 2.999) == (1024, "tanh"))
    check("B1b the bounds (16, 0) and (1024, 2.999) decode to the extreme configs", ok)
    ok = (bo.decode_bo(5, -1) == (16, "relu") and bo.decode_bo(5000, 7) == (1024, "tanh"))
    check("B1c out-of-range values are clipped instead of raising an index error", ok)

def b_cache():
    section("B2 BO BUDGET AND CACHE: repeated probes are not retrained")
    f, calls = counting(landscape)
    _, _, h = run_bo(f)
    check("B2a fitness called at most once per config, and the count matches the logged value",
          len(calls) == len(set(calls)) == h["n_unique_trainings"], f"{len(h['evals'])} probes, {len(calls)} real trainings")
    check("B2b the probe count equals init_points + n_iter", len(h["evals"]) == 20, f"{len(h['evals'])} probes")

### Validation tests
def v_landscape():
    section("V1 KNOWN LANDSCAPE: GA, BO and random search, each against random search at its own training count")
    rows = {"GA": [], "GA random": [], "BO": [], "BO random": []}
    for s in SEEDS:
        _, _, h = run_ga(landscape, seed=s)
        rows["GA"].append(max(h["cache"].values()))
        rows["GA random"].append(random_best(landscape, len(h["cache"]), s))
        _, _, hb = run_bo(landscape, seed=s)
        rows["BO"].append(max(e[2] for e in hb["evals"]))
        rows["BO random"].append(random_best(landscape, hb["n_unique_trainings"], s))
    print(f"\ttrue optimum = {TRUE_BEST:.4f}")
    for k, v in rows.items():
        print(f"\t{k:<10} mean best = {np.mean(v):.4f}")
    check("V1a GA's best found is at least that of random search", np.mean(rows["GA"]) >= np.mean(rows["GA random"]))
    check("V1b GA gets within 0.005 of the true optimum on average", TRUE_BEST - np.mean(rows["GA"]) < 0.005, f"gap = {TRUE_BEST - np.mean(rows['GA']):.4f}")
    check("V1c BO's best found is at least that of random search", np.mean(rows["BO"]) >= np.mean(rows["BO random"]))
    check("V1d BO gets within 0.005 of the true optimum on average", TRUE_BEST - np.mean(rows["BO"]) < 0.005, f"gap = {TRUE_BEST - np.mean(rows['BO']):.4f}")

def v_negated():
    section("V2 THE TESTS CAN FAIL: an inverted objective should make both methods pick bad configs")
    inv = lambda b, a: 1.0 - landscape(b, a)
    g_good = [landscape(*run_ga(landscape, seed=s)[0]) for s in SEEDS]
    g_bad = [landscape(*run_ga(inv, seed=s)[0]) for s in SEEDS]
    b_good = [landscape(*run_bo(landscape, seed=s)[0]) for s in SEEDS]
    b_bad = [landscape(*run_bo(inv, seed=s)[0]) for s in SEEDS]
    print(f"\ttrue fitness of returned config: GA {np.mean(g_good):.4f} vs inverted {np.mean(g_bad):.4f}; BO {np.mean(b_good):.4f} vs inverted {np.mean(b_bad):.4f}")
    check("V2a GA: inverted objective returns clearly worse configs", np.mean(g_good) - np.mean(g_bad) > 0.02)
    check("V2b BO: inverted objective returns clearly worse configs", np.mean(b_good) - np.mean(b_bad) > 0.02)

### Real-model tests (retrains)
def real_fitness():
    import torch
    from sklearn.model_selection import train_test_split
    from data_cleaning import data_cleaning
    from model import pre_process
    import training_ga as tg
    tr_X, tr_Y, _, _ = data_cleaning()
    tr_X, va_X, tr_Y, va_Y = train_test_split(tr_X, tr_Y, test_size=0.2, stratify=tr_Y, random_state=42)
    t = lambda X, y: (torch.from_numpy(np.asarray(X, dtype=np.float32)).to(tg.DEVICE),
                      torch.from_numpy(np.asarray(y).reshape(-1).astype(np.int64)).to(tg.DEVICE))
    Xtr, ytr = t(pre_process(tr_X), tr_Y)
    Xva, yva = t(pre_process(va_X), va_Y)
    def fit(b, a, seed=0):
        _, h = tg.train_model(b, a, Xtr, ytr, Xva, yva, seed=seed)
        return (0.0 if h["diverged"] or not h["eval_f1"] else max(h["eval_f1"])), h
    return fit, tg

def v_real():
    section("V3 REAL MODEL: seed noise, epoch cap, divergence")
    fit, tg = real_fitness()
    stds = []
    print(f"\t{'config':<18}{'mean F1':>9}{'std':>8}")
    for c in [(256, "tanh"), (64, "relu"), (1024, "sigmoid")]:
        v = [fit(*c, seed=s)[0] for s in range(5)]
        stds.append(np.std(v))
        print(f"\t{str(c):<18}{np.mean(v):>9.4f}{np.std(v):>8.4f}")
    check("V3a run-to-run noise is small relative to typical config gaps (0.02)", max(stds) < 0.02, f"max std = {max(stds):.4f}")

    sweep, Bs = {}, (16, 64, 256, 512, 1024)
    for a in ga.ACT_NAMES:
        for b in Bs:
            f1, h = fit(b, a)
            sweep[(b, a)] = (f1, h["epochs_run"])
    capped = np.mean([v[1] >= tg.MAX_EPOCHS for v in sweep.values()])
    check("V3b fitness finite and in [0, 1] across the coarse sweep", all(np.isfinite(v[0]) and 0 <= v[0] <= 1 for v in sweep.values()))
    check("V3c fewer than half the runs hit the epoch cap (else fitness measures speed, not convergence)", capped < 0.5, f"{capped:.0%} hit the cap")
    for a in ga.ACT_NAMES:
        print(f"\t{a}: " + ", ".join(f"B={b}: F1 {sweep[(b, a)][0]:.3f} ({sweep[(b, a)][1]} ep)" for b in Bs))

    fig, ax = plt.subplots(figsize=(7, 4))
    for a in ga.ACT_NAMES:
        ax.plot(Bs, [sweep[(b, a)][0] for b in Bs], "o-", label=a)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("validation macro-F1")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "v3_coarse_landscape.png", dpi=150)
    plt.close()

    old = tg.LR
    tg.LR = 1e6
    try:
        f1, h = fit(256, "relu")
        ok = np.isfinite(f1) and 0 <= f1 <= 1
    except Exception as e:
        ok, h = False, {"diverged": repr(e)}
    finally:
        tg.LR = old
    check("V3d absurd learning rate does not crash the fitness function", ok, f"diverged flag = {h['diverged']}")

### Ablations (synthetic landscape)
def ablations():
    section("ABLATIONS (synthetic landscape, 10 seeds each)")
    print(f"\t{'n_offspring':>12}{'mean age':>10}{'best found':>12}{'trainings':>11}")
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in (1, 3, 5, 10):
        hs = [run_ga(landscape, seed=s, n_offspring=k)[2] for s in SEEDS]
        print(f"\t{k:>12}{np.mean([np.mean(h['mean_age']) for h in hs]):>10.2f}"
              f"{np.mean([max(h['cache'].values()) for h in hs]):>12.4f}{np.mean([h['n_evals'][-1] for h in hs]):>11.1f}")
        ax.plot(np.mean([h["best"] for h in hs], axis=0), label=f"n_offspring={k}")
    ax.set_xlabel("generation")
    ax.set_ylabel("best fitness in population")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "a1_offspring.png", dpi=150)
    plt.close()

    print(f"\n\t{'noise std':>12}{'GA true F1':>14}{'BO true F1':>14}   (true fitness of the returned config)")
    for sigma in (0.0, 0.01, 0.03):
        g, b = [], []
        for s in SEEDS:
            n1, n2 = np.random.default_rng(500 + s), np.random.default_rng(700 + s)
            g.append(landscape(*run_ga(lambda x, a: landscape(x, a) + n1.normal(0, sigma), seed=s)[0]))
            b.append(landscape(*run_bo(lambda x, a: landscape(x, a) + n2.normal(0, sigma), seed=s)[0]))
        print(f"\t{sigma:>12}{np.mean(g):>14.4f}{np.mean(b):>14.4f}")

if __name__ == "__main__":
    e_encoding()
    e_repair()
    e_age()
    e_cache()
    e_degenerate()
    b_decode()
    b_cache()
    v_landscape()
    v_negated()
    if RUN_REAL:
        v_real()
    if RUN_ABLATIONS:
        ablations()
    finish()