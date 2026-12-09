'''
plots.py

The non standard plots for the genetic algorithm and bayesian optimization.
'''
import numpy as np
import matplotlib.pyplot as plt

from genetic_algorithm import ACT_NAMES

### Non Standard Plot for Genetic Algo
def plot_population_trajectory(history, path, seed=0):
    rng = np.random.default_rng(seed)
    all_f = [r[2] for gen in history["pop"] for r in gen]
    vmin, vmax = min(all_f), max(all_f)

    fig, axes = plt.subplots(1, len(ACT_NAMES), figsize=(15, 5), sharex=True, sharey=True)
    for ax, act in zip(axes, ACT_NAMES):
        xs, ys, cs, ss = [], [], [], []
        for g, snapshot in enumerate(history["pop"]):
            for bs, a, f, age in snapshot:
                if a == act:
                    xs.append(bs)
                    ys.append(g + rng.uniform(-0.25, 0.25))# jitter so duplicates are visible
                    cs.append(f)
                    ss.append(25 + 45 * age)
        sc = ax.scatter(xs, ys, c=cs, s=ss, cmap="viridis", vmin=vmin, vmax=vmax,
                        alpha=0.7, edgecolors="k", linewidths=0.4)
        ax.set_title(act)
        ax.set_xlabel("Batch size")
        ax.invert_yaxis() # generation 0 at the top
    axes[0].set_ylabel("Generation")
    fig.colorbar(sc, ax=axes, label="Validation macro-F1")
    fig.suptitle("GA population trajectory (marker size = age)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

### Non Standard Plot for Bayesian Optimization
MARKERS = {"relu": "o", "sigmoid": "s", "tanh": "^"}
def plot_bo_trajectory(bo_hist, init_points, path, ga_hist=None):
    evals = bo_hist["evals"]
    n = len(evals)
    bs = np.array([e[0] for e in evals])
    acts = [e[1] for e in evals]
    f = np.array([e[2] for e in evals])

    seen, repeat = set(), []
    for b, a, _ in evals:
        repeat.append((b, a) in seen)
        seen.add((b, a))
    repeat = np.array(repeat)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    for act in ACT_NAMES:
        m = np.array([a == act for a in acts])
        if not m.any():
            continue
        idx = np.arange(1, n + 1)
        sc = ax1.scatter(idx[m], bs[m], c=f[m], cmap="viridis", vmin=f.min(), vmax=f.max(),
                         marker=MARKERS[act], s=70, label=act,
                         edgecolors=np.where(repeat[m], "k", "none"),
                         linewidths=np.where(repeat[m], 2.0, 0.0))
    ax1.axvline(init_points + 0.5, ls="--", c="gray")
    ax1.text(init_points + 0.7, ax1.get_ylim()[1] * 0.97, "model-guided", va="top", color="gray")
    ax1.text(init_points + 0.3, ax1.get_ylim()[1] * 0.97, "random", va="top", ha="right", color="gray")
    ax1.set_ylabel("Batch size")
    ax1.legend(title="Activation")
    fig.colorbar(sc, ax=ax1, label="Validation macro-F1")
    ax1.set_title("BO probe trajectory (black outline = repeated config)")

    ax2.step(np.arange(1, n + 1), np.maximum.accumulate(f), where="post", label="BO best so far")
    if ga_hist is not None:
        ax2.step(ga_hist["n_evals"], np.maximum.accumulate(ga_hist["best"]), where="post",
                 label="GA best so far (x = unique trainings)")
    ax2.axvline(init_points + 0.5, ls="--", c="gray")
    ax2.set_xlabel("Probe number")
    ax2.set_ylabel("Best validation F1")
    ax2.legend()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)