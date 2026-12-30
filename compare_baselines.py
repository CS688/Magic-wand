"""
Compare federated learning with its baselines on exactly the same recordings.

  pip install numpy matplotlib
  python compare_baselines.py results/features_*.csv --fl results/fedtrain_*.csv

Inputs
  features_*.csv   one file per board, saved by fed_logger.py after typing 'dump' on that board
  --fl ...         optional: fedtrain_*.csv files from real on-board runs (board A's logger)

What it computes (same network, initialization, dropout, learning rate and feature
normalization as the Arduino sketch):
  centralized      all boards' training rows pooled on one machine        -> upper bound
  local-only       each board trains only on its own gesture             -> lower bound
  simulated FedAvg the federated algorithm replayed on the same data     -> sanity check
  on-board FL      your real runs from --fl (if given)

One FL round = every board makes one pass over its own data, so it uses the same number of
training steps as one centralized epoch; the curves are plotted on the same x axis.
Every method is evaluated on the pooled test rows of all boards (real recordings only).
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np


# --------------------------------------------------------------------------- data
def load_features(paths):
    rows = []
    for pattern in paths:
        files = glob.glob(pattern) or [pattern]
        for path in files:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    feats = [float(r[k]) for k in r if k.startswith("f")]
                    rows.append((r["board"], r["set"], int(r["label"]), int(r["augmented"]), np.array(feats)))
    if not rows:
        sys.exit("No feature rows found - pass the features_*.csv files saved after 'dump'.")
    return rows


def norm_stats(X):
    """Mean and std exactly as the boards compute them (population variance, floor 1e-8)."""
    n = len(X)
    mean = X.sum(0) / n
    var = (X * X).sum(0) / n - mean * mean
    return mean, np.sqrt(np.maximum(var, 1e-8))


# --------------------------------------------------------------------------- network
class MLP:
    """30 -> HIDDEN (ReLU, dropout while training) -> classes (softmax), like the sketch."""

    def __init__(self, nf, hidden, nc, rng):
        l1, l2 = np.sqrt(6.0 / (nf + hidden)), np.sqrt(6.0 / (hidden + nc))
        self.W1 = rng.uniform(-l1, l1, (hidden, nf)); self.b1 = np.zeros(hidden)
        self.W2 = rng.uniform(-l2, l2, (nc, hidden)); self.b2 = np.zeros(nc)

    def copy(self):
        m = MLP.__new__(MLP)
        m.W1, m.b1, m.W2, m.b2 = self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy()
        return m

    def flat(self):
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2])

    def set_flat(self, v):
        h, nf = self.W1.shape; nc = self.W2.shape[0]; i = 0
        self.W1 = v[i:i + h * nf].reshape(h, nf); i += h * nf
        self.b1 = v[i:i + h].copy(); i += h
        self.W2 = v[i:i + nc * h].reshape(nc, h); i += nc * h
        self.b2 = v[i:i + nc].copy()

    def forward(self, x, mask=None):
        hid = np.maximum(self.W1 @ x + self.b1, 0.0)
        if mask is not None:
            hid = hid * mask
        z = self.W2 @ hid + self.b2
        p = np.exp(z - z.max())
        return hid, p / p.sum()

    def sgd_step(self, x, y, lr, dropout, wd, rng):
        mask = np.where(rng.random(len(self.b1)) < dropout, 0.0, 1.0 / (1.0 - dropout))
        hid, p = self.forward(x, mask)
        dz = p.copy(); dz[y] -= 1.0
        dh = np.where(hid > 0, (self.W2.T @ dz) * mask, 0.0)
        if wd > 0:                                   # shrink weights, not biases
            self.W1 *= 1.0 - lr * wd; self.W2 *= 1.0 - lr * wd
        self.W2 -= lr * np.outer(dz, hid); self.b2 -= lr * dz
        self.W1 -= lr * np.outer(dh, x);   self.b1 -= lr * dh

    def train_pass(self, X, Y, a, rng):
        for i in rng.permutation(len(X)):
            self.sgd_step(X[i], Y[i], a.lr, a.dropout, a.weight_decay, rng)

    def evaluate(self, X, Y, nc):
        pred = np.array([np.argmax(self.forward(x)[1]) for x in X])
        per = [float(np.mean(pred[Y == c] == c)) if np.any(Y == c) else np.nan for c in range(nc)]
        return float(np.mean(pred == Y)), per


# --------------------------------------------------------------------------- methods
def run_centralized(train, test, nc, a, rng):
    X = np.array([r[4] for r in train]); Y = np.array([r[2] for r in train])
    mean, std = norm_stats(X)
    X = (X - mean) / std
    Xt = (np.array([r[4] for r in test]) - mean) / std; Yt = np.array([r[2] for r in test])
    m = MLP(X.shape[1], a.hidden, nc, rng)
    curve = [m.evaluate(Xt, Yt, nc)]
    for _ in range(a.epochs):
        m.train_pass(X, Y, a, rng)
        curve.append(m.evaluate(Xt, Yt, nc))
    return curve


def run_fedavg(train, test, boards, nc, a, rng):
    X = np.array([r[4] for r in train])
    mean, std = norm_stats(X)                        # shared normalization, as on the boards
    data = {}
    for b in boards:
        rows = [r for r in train if r[0] == b]
        data[b] = ((np.array([r[4] for r in rows]) - mean) / std, np.array([r[2] for r in rows]))
    Xt = (np.array([r[4] for r in test]) - mean) / std; Yt = np.array([r[2] for r in test])
    g = MLP(X.shape[1], a.hidden, nc, rng)
    g.set_flat(g.flat().astype(np.float16).astype(np.float64))     # 16-bit, like the radio
    curve = [g.evaluate(Xt, Yt, nc)]
    for _ in range(a.epochs):
        total, n = 0.0, 0
        for b in boards:
            m = g.copy()
            m.train_pass(*data[b], a, rng)           # LOCAL_EPOCHS = 1
            total = total + len(data[b][0]) * m.flat(); n += len(data[b][0])
        g.set_flat((total / n).astype(np.float16).astype(np.float64))
        curve.append(g.evaluate(Xt, Yt, nc))
    return curve


def run_local_only(train, test, boards, nc, a, rng):
    """Each board alone: its own normalization, its own data, evaluated on everyone's test rows."""
    results = []
    for b in boards:
        rows = [r for r in train if r[0] == b]
        X = np.array([r[4] for r in rows]); Y = np.array([r[2] for r in rows])
        mean, std = norm_stats(X)
        Xt = (np.array([r[4] for r in test]) - mean) / std; Yt = np.array([r[2] for r in test])
        m = MLP(X.shape[1], a.hidden, nc, rng)
        for _ in range(a.epochs):
            m.train_pass((X - mean) / std, Y, a, rng)
        results.append(m.evaluate(Xt, Yt, nc))
    return results


def load_onboard(paths):
    """test_acc per round from real fedtrain CSVs -> array [runs, rounds]."""
    runs = []
    for pattern in paths:
        for path in glob.glob(pattern) or [pattern]:
            with open(path, newline="") as f:
                runs.append([float(r["test_acc"]) for r in csv.DictReader(f)])
    if not runs:
        return None
    n = min(len(r) for r in runs)
    return np.array([r[:n] for r in runs])


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features", nargs="+", help="features_*.csv files (one per board)")
    ap.add_argument("--fl", nargs="*", default=[], help="fedtrain_*.csv files from on-board runs")
    ap.add_argument("--classes", type=int, default=0,
                    help="number of gestures/boards (default: read from --fl files, else from the data)")
    ap.add_argument("--epochs", type=int, default=30, help="epochs / rounds (default 30)")
    ap.add_argument("--runs", type=int, default=5, help="repetitions with different seeds (default 5)")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()

    rows = load_features(a.features)
    train = [r for r in rows if r[1] == "train"]
    test = [r for r in rows if r[1] == "test"]
    boards = sorted({r[0] for r in rows})
    present = sorted({r[2] for r in rows})
    nc = a.classes
    if not nc and a.fl:                                    # e.g. test_acc_A, test_acc_B, test_acc_C
        for pattern in a.fl:
            for path in glob.glob(pattern) or [pattern]:
                with open(path, newline="") as f:
                    nc = max(nc, sum(1 for h in next(csv.reader(f)) if h.startswith("test_acc_")))
    nc = max(nc, max(present) + 1)
    letters = [chr(ord("A") + c) for c in range(nc)]
    missing = [letters[c] for c in range(nc) if c not in present]
    if len(present) < 2 or missing:
        sys.exit(f"Only the features of board(s) {', '.join(boards)} were given"
                 + (f"; missing board(s): {', '.join(missing)}" if missing else "") + ".\n"
                 "Every method needs all gestures, so pass every board's features file, e.g.\n"
                 "  python compare_baselines.py results/features_A_*.csv results/features_B_*.csv "
                 "results/features_C_*.csv --fl results/fedtrain_*.csv")
    print(f"Boards: {', '.join(boards)} | classes: {nc} | training rows: {len(train)} "
          f"({sum(1 - r[3] for r in train)} recorded, {sum(r[3] for r in train)} augmented) | test rows: {len(test)}")
    for b in boards:
        print(f"  board {b}: {sum(r[0] == b for r in train)} train, {sum(r[0] == b for r in test)} test")
    if not test:
        sys.exit("No test rows found.")

    cen, fed, loc = [], [], []
    for seed in range(a.runs):
        rng = np.random.default_rng(seed)
        cen.append(run_centralized(train, test, nc, a, rng))
        fed.append(run_fedavg(train, test, boards, nc, a, rng))
        loc.append(run_local_only(train, test, boards, nc, a, rng))
        print(f"  run {seed + 1}/{a.runs} done")

    acc = lambda runs: np.array([[e[0] for e in r] for r in runs])            # [runs, epochs+1]
    per = lambda runs: np.array([[e[1] for e in r] for r in runs])            # [runs, epochs+1, nc]
    cen_acc, fed_acc = acc(cen), acc(fed)
    loc_acc = np.array([[b[0] for b in r] for r in loc])                      # [runs, boards]
    loc_per = np.array([[b[1] for b in r] for r in loc])                      # [runs, boards, nc]
    onboard = load_onboard(a.fl) if a.fl else None

    def fmt(m, s): return f"{100 * m:5.1f}% ± {100 * s:4.1f}"
    print(f"\nFinal test accuracy after {a.epochs} epochs/rounds, mean ± std over {a.runs} runs:")
    print(f"  {'Method':<26}{'all gestures':<18}" + "".join(f"{l:>9}" for l in letters))
    pc = per(cen)[:, -1].mean(0); pf = per(fed)[:, -1].mean(0)
    print(f"  {'Centralized (upper bound)':<26}{fmt(cen_acc[:, -1].mean(), cen_acc[:, -1].std()):<18}"
          + "".join(f"{100 * v:8.0f}%" for v in pc))
    print(f"  {'Simulated FedAvg':<26}{fmt(fed_acc[:, -1].mean(), fed_acc[:, -1].std()):<18}"
          + "".join(f"{100 * v:8.0f}%" for v in pf))
    for i, b in enumerate(boards):
        print(f"  {'Local-only, board ' + b:<26}{fmt(loc_acc[:, i].mean(), loc_acc[:, i].std()):<18}"
              + "".join(f"{100 * v:8.0f}%" for v in loc_per[:, i].mean(0)))
    if onboard is not None:
        print(f"  {'On-board FL (' + str(len(onboard)) + (' run)' if len(onboard) == 1 else ' runs)'):<26}"
              f"{fmt(onboard[:, -1].mean(), onboard[:, -1].std()):<18}(round {onboard.shape[1] - 1})")

    def first_reach(curve, level=0.9):
        hit = np.nonzero(curve >= level)[0]
        return int(hit[0]) if len(hit) else None
    print(f"\nFirst epoch/round reaching 90% (mean curve): centralized {first_reach(cen_acc.mean(0))}, "
          f"simulated FedAvg {first_reach(fed_acc.mean(0))}"
          + (f", on-board FL {first_reach(onboard.mean(0))}" if onboard is not None else ""))

    # ---- save the curves
    os.makedirs(a.outdir, exist_ok=True)
    out_csv = os.path.join(a.outdir, "comparison.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "centralized_mean", "centralized_std", "fedavg_sim_mean", "fedavg_sim_std",
                    "local_only_mean", "onboard_fl_mean", "onboard_fl_std"])
        for e in range(a.epochs + 1):
            ob = ["", ""]
            if onboard is not None and e < onboard.shape[1]:
                ob = [f"{onboard[:, e].mean():.4f}", f"{onboard[:, e].std():.4f}"]
            w.writerow([e, f"{cen_acc[:, e].mean():.4f}", f"{cen_acc[:, e].std():.4f}",
                        f"{fed_acc[:, e].mean():.4f}", f"{fed_acc[:, e].std():.4f}",
                        f"{loc_acc.mean():.4f}"] + ob)
    print(f"\nCurves saved to {out_csv}")

    try:
        import matplotlib
        if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - no plot.")
        return
    x = np.arange(a.epochs + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    for data, label, color in ((cen_acc, "Centralized (all data pooled)", "#1D6F8C"),
                               (fed_acc, "Simulated FedAvg (same data)", "#7A869A")):
        m, s = data.mean(0), data.std(0)
        ax.plot(x, m, color=color, linewidth=2, label=label)
        ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.15)
    if onboard is not None:
        xo = np.arange(onboard.shape[1]); m, s = onboard.mean(0), onboard.std(0)
        ax.plot(xo, m, color="#B4531A", linewidth=2.5, marker="o", markersize=3,
                label=f"On-board federated learning ({len(onboard)} run{'s' if len(onboard) > 1 else ''})")
        if len(onboard) > 1:
            ax.fill_between(xo, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color="#B4531A", alpha=0.15)
    ax.axhline(loc_acc.mean(), color="#14213D", linestyle="--", linewidth=1.5,
               label=f"Local-only, each board alone ({100 * loc_acc.mean():.0f}%)")
    ax.set_xlabel("round (federated) / epoch (centralized)")
    ax.set_ylabel("test accuracy, all gestures")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Federated learning vs. baselines on the same recordings")
    fig.tight_layout()
    png = os.path.join(a.outdir, "comparison.png")
    fig.savefig(png, dpi=130)
    print(f"Plot saved to {png}")


if __name__ == "__main__":
    main()
