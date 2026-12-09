"""
training.py

Mini batch SGD training with optional early stopping, plus the macro F1 metric.
"""
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from model import MLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fixed for every evaluation so that only (batch size, activation) differ
LR = 0.05
MAX_EPOCHS = 100
PATIENCE = 5
MIN_DELTA = 1e-3

@torch.no_grad()
def macro_f1(model, X, y, chunk=4096):
    model.eval()
    preds = torch.cat([model(X[i:i + chunk]).argmax(1) for i in range(0, len(X), chunk)])
    return f1_score(y.cpu().numpy(), preds.cpu().numpy(), average="macro")

def train_model(batch_size, act, X_train, y_train, X_eval=None, y_eval=None, max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA, seed=0):
    """
    Plain mini-batch SGD. If an eval set is given, early-stops on its macro-F1. Returns (model, hist). hist has train_f1, eval_f1, epochs_run, best_epoch, diverged.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)

    model = MLP(activation=act).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    n = len(X_train)
    hist = {"train_f1": [], "eval_f1": [], "epochs_run": 0, "best_epoch": 0, "diverged": False}
    best, stale = -1.0, 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            if not torch.isfinite(loss):          # divergence guard
                hist["diverged"] = True
                return model, hist
            loss.backward()
            opt.step()

        hist["epochs_run"] = epoch + 1
        hist["train_f1"].append(macro_f1(model, X_train, y_train))

        if X_eval is not None:
            f1 = macro_f1(model, X_eval, y_eval)
            hist["eval_f1"].append(f1)
            if f1 > best:
                hist["best_epoch"] = epoch + 1
            if f1 > best + min_delta:
                best, stale = f1, 0
            else:
                stale += 1
                if stale >= patience:
                    break
    return model, hist