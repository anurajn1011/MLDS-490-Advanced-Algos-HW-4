"""
main.py

Contains the code to run the genetic algorithm and the bayesian optimization for hyperparameter tuning. 
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from pathlib import Path

from model import pre_process
from data_cleaning import data_cleaning
from genetic_algorithm import genetic_algorithm
from training_ga import DEVICE, macro_f1, train_model
from bo_search import bayesian_optimization 
from plots import plot_population_trajectory, plot_bo_trajectory # Non standard plots

### Path
ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "imgs"

def to_tensors(X, y):
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(DEVICE)
    y_t = torch.from_numpy(np.asarray(y).reshape(-1).astype(np.int64)).to(DEVICE)
    return X_t, y_t

def retrain_and_test(bs, act, X_tr, y_tr, X_val, y_val, X_te, y_te, tag):
    _, h = train_model(bs, act, X_tr, y_tr, X_val, y_val) # find epoch where val F1 peaked
    epochs = max(h["best_epoch"], 1)
    X_full, y_full = torch.cat([X_tr, X_val]), torch.cat([y_tr, y_val])
    model, fh = train_model(bs, act, X_full, y_full, max_epochs=epochs)
    test_f1 = macro_f1(model, X_te, y_te)
    print(f"[{tag}] B={bs}, {act}, {epochs} epochs, test macro-F1 = {test_f1:.4f}")

    plt.figure()
    plt.plot(range(1, len(fh["train_f1"]) + 1), fh["train_f1"])
    plt.xlabel("Epoch")
    plt.ylabel("Training macro-F1")
    plt.title(f"{tag}: final training (B={bs}, {act})")
    IMG.mkdir(parents=True, exist_ok=True)
    plt.savefig(IMG / f"{tag}_final_training.png", dpi=200)
    plt.close()
    return test_f1

def main():
    ### Genetic Algorithm 
    
    # DATA
    train_X, train_Y, test_X, test_Y = data_cleaning()
    train_X, val_X, train_Y, val_Y = train_test_split(train_X, train_Y, test_size=0.2, stratify=train_Y, random_state=42)
    train_X, val_X, test_X = pre_process(train_X), pre_process(val_X), pre_process(test_X)

    X_tr, y_tr = to_tensors(train_X, train_Y)
    X_val, y_val = to_tensors(val_X, val_Y)
    X_te, y_te = to_tensors(test_X, test_Y)

    # Val macro F1 at convergence
    def evaluate_fitness(batch_size, act, seed=0):
        _, hist = train_model(batch_size, act, X_tr, y_tr, X_val, y_val, seed=seed)
        return 0.0 if hist["diverged"] or not hist["eval_f1"] else max(hist["eval_f1"])

    # Genetic Algo
    (best_bs, best_act), best_f1, ga_hist = genetic_algorithm(evaluate_fitness, pop_size=10, n_generations=10, seed=42)
    print(f"GA best: batch size={best_bs}, activation={best_act}, val F1={best_f1:.4f}")
    print("Training runs used:", ga_hist["n_evals"][-1])

    # Plot: average and best fitness per generation
    plt.figure()
    plt.plot(ga_hist["avg"], label="Average fitness")
    plt.plot(ga_hist["best"], label="Best fitness")
    plt.xlabel("Generation")
    plt.ylabel("Validation macro-F1")
    plt.legend()
    plt.title("Genetic algorithm progress")
    location = IMG / "ga_fitness.png"
    location.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(location, dpi=200)

    #Retrain on train and val with the chosen hyperparameters
    # Epoch count: where validation F1 peaked for this config, which is deterministic given the seed
    ga_test_f1 = retrain_and_test(best_bs, best_act, X_tr, y_tr, X_val, y_val, X_te, y_te, tag="ga")
    plot_population_trajectory(ga_hist, IMG / "non_standard_ga_population_trajectory.png")

    # Bayesian Optimization
    # Budget: same number of probes as the GA's unique trainings
    budget = ga_hist["n_evals"][-1]
    init_points = 5
    (bo_bs, bo_act), bo_f1, bo_hist = bayesian_optimization(evaluate_fitness, init_points=init_points, n_iter=max(budget - init_points, 1), seed=42)
    print(f"BO best: batch size={bo_bs}, activation={bo_act}, val F1={bo_f1:.4f}")
    print("BO unique trainings:", bo_hist["n_unique_trainings"])

    bo_test_f1 = retrain_and_test(bo_bs, bo_act, X_tr, y_tr, X_val, y_val, X_te, y_te, tag="bo")
    plot_bo_trajectory(bo_hist, init_points, IMG / "non_standard_bo_trajectory.png", ga_hist=ga_hist)
    # Compare the two approaches
    print("\n+++ Summary +++")
    print(f"GA: B={best_bs}, {best_act}, val F1={best_f1:.4f}, test F1={ga_test_f1:.4f}")
    print(f"BO: B={bo_bs}, {bo_act}, val F1={bo_f1:.4f}, test F1={bo_test_f1:.4f}")

if __name__ == "__main__":
    main()