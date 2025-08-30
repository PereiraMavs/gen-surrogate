#!/usr/bin/env python3
"""
ABLE Global Surrogate (Adversarial Bracketing) — Clean Evaluation

Key improvements:
- Correct probability-fidelity normalization (MSE/Brier) for multi-class
- Robust "probabilities or logits" detection + conversion
- Boundary Alignment metrics along adversarial brackets:
   * Path agreement (avg agreement along the line between bracket endpoints)
   * Boundary location error (difference in flip index along the path)
- Clear, self-contained evaluation helpers
"""

import os
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import Optional, List, Tuple, Dict, Any


from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler as SKStandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error

# Optional: JS divergence
try:
    from scipy.spatial.distance import jensenshannon
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# ART (Adversarial Robustness Toolbox)
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import ProjectedGradientDescent, FastGradientMethod, HopSkipJump

# Local modules (you already have these)
from datasets import load_dataset
from models import create_and_train_model


class ProbabilityNet(nn.Module):
    def __init__(self, n_features, n_classes, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return torch.softmax(x, dim=1)



# ----------------------------- Utilities ------------------------------------ #

def set_seeds(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def is_probabilities(mat: np.ndarray, tol: float = 1e-3) -> bool:
    """Heuristic check if matrix rows look like probabilities."""
    if mat.ndim != 2:
        return False
    if np.any(mat < -1e-8) or np.any(mat > 1 + 1e-6):
        return False
    row_sums = mat.sum(axis=1)
    return np.all(np.isfinite(row_sums)) and np.all(np.abs(row_sums - 1.0) <= tol)


def to_probabilities(mat: np.ndarray) -> np.ndarray:
    """Ensure outputs are probabilities; if not, apply row-wise softmax."""
    if is_probabilities(mat):
        return np.clip(mat, 0.0, 1.0)
    # softmax
    mat = mat - np.max(mat, axis=1, keepdims=True)
    expm = np.exp(mat)
    probs = expm / np.sum(expm, axis=1, keepdims=True)
    return np.clip(probs, 1e-12, 1.0)


def class_fidelity(y_bb_prob: np.ndarray, y_sur_prob: np.ndarray) -> float:
    yb = np.argmax(y_bb_prob, axis=1)
    ys = np.argmax(y_sur_prob, axis=1)
    return accuracy_score(yb, ys)


def mse_fidelity(y_bb_prob: np.ndarray, y_sur_prob: np.ndarray) -> float:
    """1 - (MSE / MSE_max) with MSE_max = 2/C for C classes."""
    C = y_bb_prob.shape[1]
    mse = mean_squared_error(y_bb_prob.flatten(), y_sur_prob.flatten())
    mse_max = 2.0 / C
    score = 1.0 - (mse / mse_max)
    return float(np.clip(score, 0.0, 1.0))


def brier_fidelity(y_bb_prob: np.ndarray, y_sur_prob: np.ndarray) -> float:
    """
    Brier score fidelity: 1 - (Brier / Brier_max), where
    Brier = mean squared error between distributions,
    Brier_max = 2/C (same as MSE bound for distributions).
    """
    C = y_bb_prob.shape[1]
    brier = np.mean((y_bb_prob - y_sur_prob) ** 2)
    brier_max = 2.0 / C
    score = 1.0 - (brier / brier_max)
    return float(np.clip(score, 0.0, 1.0))

def js_fidelity(y_bb_prob: np.ndarray, y_sur_prob: np.ndarray) -> Optional[float]:
    """1 - mean(JS distance). Returns None if SciPy is unavailable."""
    if not _HAS_SCIPY:
        return None
    eps = 1e-12
    dists = []
    for p, q in zip(y_bb_prob, y_sur_prob):
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        p /= p.sum()
        q /= q.sum()
        d = jenshenshaw_distance(p, q) if False else jensenshannon(p, q)  # compatibility
        if np.isfinite(d):
            dists.append(d)
    if not dists:
        return None
    return float(1.0 - np.mean(dists))


def confidence_weighted_class_fidelity(y_bb_prob: np.ndarray, y_sur_prob: np.ndarray) -> float:
    yb = np.argmax(y_bb_prob, axis=1)
    ys = np.argmax(y_sur_prob, axis=1)
    agree = (yb == ys).astype(float)
    weights = np.max(y_bb_prob, axis=1)
    # guard
    if np.allclose(weights.sum(), 0.0):
        return float(accuracy_score(yb, ys))
    return float(np.average(agree, weights=weights))


def maxprob_correlation(y_bb_prob: np.ndarray, y_sur_prob: np.ndarray) -> float:
    bb = np.max(y_bb_prob, axis=1)
    su = np.max(y_sur_prob, axis=1)
    if np.std(bb) < 1e-9 or np.std(su) < 1e-9:
        return 0.0
    return float(np.corrcoef(bb, su)[0, 1])


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------- Surrogate (probability MLP) ------------------------- #

class MLPProbabilitySurrogate(BaseEstimator, ClassifierMixin):
    """
    1-hidden-layer MLP trained on black-box probability targets (KL + small MSE).
    """

    def __init__(self, hidden_dim=128, lr=1e-3, epochs=200, batch_size=64, device='auto', seed=42):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.seed = seed

        self.model = None
        self.scaler = None
        self.n_features_ = None
        self.n_classes_ = None

    def _dev(self):
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)

    def _build(self, d_in, d_out):
        return ProbabilityNet(d_in, d_out, self.hidden_dim)

    def fit(self, X, P):
        set_seeds(self.seed)
        X = np.asarray(X, dtype=np.float32)
        P = np.asarray(P, dtype=np.float32)
        assert P.ndim == 2, "Probability targets must be 2D (N x C)."

        self.n_features_ = X.shape[1]
        self.n_classes_ = P.shape[1]
        self.scaler = SKStandardScaler()
        Xs = self.scaler.fit_transform(X)

        dev = self._dev()
        self.model = self._build(self.n_features_, self.n_classes_).to(dev)

        ds = TensorDataset(torch.from_numpy(Xs), torch.from_numpy(P))
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)

        def kl_div(pred, target):
            eps = 1e-8
            pred = torch.clamp(pred, eps, 1.0)
            target = torch.clamp(target, eps, 1.0)
            return nn.functional.kl_div(torch.log(pred), target, reduction='batchmean')

        mse = nn.MSELoss()

        self.model.train()
        for ep in range(self.epochs):
            tot_kl = tot_mse = 0.0
            for xb, pb in dl:
                xb, pb = xb.to(dev), pb.to(dev)
                opt.zero_grad()
                pr = self.model(xb)
                loss = kl_div(pr, pb) + 0.1 * mse(pr, pb)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    tot_kl += kl_div(pr, pb).item()
                    tot_mse += mse(pr, pb).item()
            if self.epochs <= 10 or (ep % 50 == 0):
                print(f"   [MLP] epoch {ep}/{self.epochs}  KL={tot_kl/len(dl):.5f}  MSE={tot_mse/len(dl):.5f}")
        self.model.eval()
        return self

    def predict_proba(self, X):
        assert self.model is not None, "Call fit() first."
        X = np.asarray(X, dtype=np.float32)
        Xs = self.scaler.transform(X)
        dev = self._dev()
        with torch.no_grad():
            pr = self.model(torch.from_numpy(Xs).to(dev)).cpu().numpy()
        return pr

    def predict(self, X):
        P = self.predict_proba(X)
        return np.argmax(P, axis=1)


# --------------------------- Adversarial Bracketing -------------------------- #

def create_attack(classifier: PyTorchClassifier, method='PGD', eps=0.6, max_iter=20, targeted=False):
    m = method.upper()
    if m == 'PGD':
        return ProjectedGradientDescent(estimator=classifier, norm=np.inf, eps=eps, max_iter=max_iter, targeted=targeted)
    if m == 'FGSM':
        return FastGradientMethod(estimator=classifier, norm=np.inf, eps=eps, targeted=targeted)
    if m == 'HOPSKIPJUMP':
        return HopSkipJump(classifier=classifier, targeted=targeted, max_iter=max_iter, max_eval=1000, init_eval=100)
    raise ValueError(f"Unsupported attack: {method}")


def generate_dual_adversary(classifier: PyTorchClassifier, x0: np.ndarray, orig_label: int,
                            method='PGD', eps=0.6) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Generate a pair (x1, x2) that crosses decision boundary and comes back,
    so that black-box labels at endpoints are different (x1) and original (x2).
    """
    m = method.upper()

    if x0.ndim == 1:
        x0 = x0.reshape(1, -1)

    # Step 1: push off the original label (untargeted)
    if m == 'FGSM':
        # retry with increasing eps
        current_eps, max_eps, inc = 0.3, 2.5, 0.15
        adv1 = None
        while current_eps <= max_eps:
            atk1 = create_attack(classifier, 'FGSM', eps=current_eps, targeted=False)
            cand = atk1.generate(x=x0)
            lab = np.argmax(classifier.predict(cand), axis=1)[0]
            if lab != orig_label:
                adv1 = cand
                break
            current_eps += inc
        if adv1 is None:
            return False, None
        eps2 = min(current_eps + 0.2, max_eps)
        atk2 = create_attack(classifier, 'FGSM', eps=eps2, targeted=True)
        adv2 = atk2.generate(x=adv1, y=np.array([orig_label]))
    elif m == 'PGD':
        atk1 = create_attack(classifier, 'PGD', eps=eps, max_iter=20, targeted=False)
        adv1 = atk1.generate(x=x0)
        if np.argmax(classifier.predict(adv1), axis=1)[0] == orig_label:
            return False, None
        atk2 = create_attack(classifier, 'PGD', eps=eps*1.2, max_iter=20, targeted=True)
        adv2 = atk2.generate(x=adv1, y=np.array([orig_label]))
    elif m == 'HOPSKIPJUMP':
        atk1 = create_attack(classifier, 'HOPSKIPJUMP', max_iter=20, targeted=False)
        adv1 = atk1.generate(x=x0)
        if np.argmax(classifier.predict(adv1), axis=1)[0] == orig_label:
            return False, None
        atk2 = create_attack(classifier, 'HOPSKIPJUMP', max_iter=20, targeted=True)
        adv2 = atk2.generate(x=adv1, y=np.array([orig_label]))
    else:
        raise ValueError(f"Unsupported attack: {method}")

    if np.argmax(classifier.predict(adv2), axis=1)[0] != orig_label:
        return False, None
    return True, np.vstack([adv1[0], adv2[0]])


def sample_points(X, k: int, method='random', seed=42):
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    if k >= n:
        return X.copy()
    if method == 'random':
        idx = rng.choice(n, size=k, replace=False)
        return X[idx]
    if method == 'diverse':
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        km.fit(X)
        from sklearn.metrics.pairwise import euclidean_distances
        D = euclidean_distances(km.cluster_centers_, X)
        idx = np.argmin(D, axis=1)
        return X[idx]
    raise ValueError(f"Unknown sampling method: {method}")


# ------------------------------- Training ----------------------------------- #

def train_global_surrogate(classifier: PyTorchClassifier,
                           X_pool: np.ndarray,
                           num_sample_points=100,
                           sampling='random',
                           pairs_per_point=10,
                           attack='PGD',
                           surrogate='LogisticRegression',
                           seed=42):
    """
    Build training set from adversarial brackets only, train surrogate.
    Returns:
      surrogate_model,
      X_adv_all, P_adv_all, y_adv_all,
      bracket_pairs (list of (x1,x2)) for boundary evaluation
    """
    print("🚀 Building adversarial-only training set via bracketing")

    pts = sample_points(X_pool, num_sample_points, method=sampling, seed=seed)
    all_X = []
    all_P = []
    all_y = []
    bracket_pairs = []  # list of (x1, x2) arrays

    success_points = 0
    for i, x in enumerate(pts):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        orig = np.argmax(classifier.predict(x), axis=1)[0]

        local_pairs = []
        for _ in range(pairs_per_point):
            ok, pair = generate_dual_adversary(classifier, x, orig_label=orig, method=attack)
            if ok:
                local_pairs.append(pair)

        if local_pairs:
            arr = np.stack(local_pairs)  # (m, 2, d)
            # use both endpoints as training samples
            X_adv = arr.reshape(-1, arr.shape[-1]).astype(np.float32)
            P_adv = to_probabilities(classifier.predict(X_adv))
            y_adv = np.argmax(P_adv, axis=1)
            all_X.append(X_adv)
            all_P.append(P_adv)
            all_y.append(y_adv)
            bracket_pairs.extend([tuple(p) for p in local_pairs])
            success_points += 1

        if (i + 1) % max(1, num_sample_points // 10) == 0:
            print(f"   progress {i+1}/{num_sample_points} | points w/ pairs: {success_points}")

    if not all_X:
        raise RuntimeError("No adversarial data generated; try increasing eps, pairs_per_point, or switching attack.")

    X_adv_all = np.vstack(all_X)
    P_adv_all = np.vstack(all_P)
    y_adv_all = np.concatenate(all_y)

    print(f"📈 Generated {X_adv_all.shape[0]} adversarial training samples "
          f"from {success_points}/{num_sample_points} sampled points.")

    # Train surrogate
    print(f"🎯 Training surrogate: {surrogate}")
    if surrogate == 'LogisticRegression':
        model = LogisticRegression(C=1.0, solver='liblinear', max_iter=2000, random_state=seed)
        model.fit(X_adv_all, y_adv_all)
        # for a consistent API, wrap predict_proba if necessary (LR has it)
    elif surrogate == 'RandomForest':
        model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
        model.fit(X_adv_all, y_adv_all)
    elif surrogate == 'MLPProbability':
        model = MLPProbabilitySurrogate(hidden_dim=128, lr=1e-3, epochs=200,
                                        batch_size=min(64, max(8, X_adv_all.shape[0] // 4)),
                                        device='auto', seed=seed)
        model.fit(X_adv_all, P_adv_all)
    else:
        raise ValueError("Unsupported surrogate model type")

    return model, X_adv_all, P_adv_all, y_adv_all, bracket_pairs


# ------------------------------- Evaluation --------------------------------- #

def eval_on_set(name: str,
                surrogate_model,
                classifier: PyTorchClassifier,
                X: np.ndarray,
                y_true: Optional[np.ndarray] = None):
    """Evaluate on a set X. Returns dict with metrics and prints summary."""
    print(f"\n📊 Evaluating on {name} (N={len(X)})")

    # Surrogate probabilities
    P_sur = surrogate_model.predict_proba(X) if hasattr(surrogate_model, 'predict_proba') else None
    if P_sur is None:
        # For some models, we approximate probabilities via decision function if needed.
        # But LR/RF/MLPProbability all support predict_proba.
        raise RuntimeError("Surrogate must support predict_proba for probability-fidelity metrics.")

    # Black-box probabilities (ensure)
    P_bb_raw = classifier.predict(X)
    P_bb = to_probabilities(P_bb_raw)

    # Core metrics
    acc_sur_true = None
    if y_true is not None:
        # surrogate vs true labels
        y_sur = np.argmax(P_sur, axis=1)
        acc_sur_true = accuracy_score(y_true, y_sur)

    # black-box vs true (sanity)
    acc_bb_true = None
    if y_true is not None:
        y_bb = np.argmax(P_bb, axis=1)
        acc_bb_true = accuracy_score(y_true, y_bb)

    # fidelity metrics (surrogate vs black-box)
    metrics = {
        "class_fidelity": class_fidelity(P_bb, P_sur),
        "mse_fidelity": mse_fidelity(P_bb, P_sur),
        "brier_fidelity": brier_fidelity(P_bb, P_sur),
        "js_fidelity": js_fidelity(P_bb, P_sur),
        "conf_weighted_fidelity": confidence_weighted_class_fidelity(P_bb, P_sur),
        "maxprob_corr": maxprob_correlation(P_bb, P_sur),
        "surrogate_acc_vs_true": acc_sur_true,
        "blackbox_acc_vs_true": acc_bb_true,
    }

    # Pretty print
    print(f"   • Class fidelity           : {metrics['class_fidelity']:.4f}")
    if metrics["js_fidelity"] is not None:
        print(f"   • JS fidelity              : {metrics['js_fidelity']:.4f}")
    print(f"   • MSE fidelity (norm)      : {metrics['mse_fidelity']:.4f}")
    print(f"   • Brier fidelity (norm)    : {metrics['brier_fidelity']:.4f}")
    print(f"   • Conf-weighted fidelity   : {metrics['conf_weighted_fidelity']:.4f}")
    print(f"   • Max prob correlation     : {metrics['maxprob_corr']:.4f}")
    if acc_sur_true is not None:
        print(f"   • Surrogate acc vs true    : {acc_sur_true:.4f}")
    if acc_bb_true is not None:
        print(f"   • Black-box acc vs true    : {acc_bb_true:.4f}")

    return metrics, P_bb, P_sur


def boundary_alignment_metrics(surrogate_model,
                               classifier: PyTorchClassifier,
                               bracket_pairs: List[Tuple[np.ndarray, np.ndarray]],
                               steps: int = 50):
    """
    Evaluate agreement along linear paths between bracket endpoints and
    compare boundary flip locations.

    Returns dict with:
      - path_agreement: mean agreement along paths
      - boundary_loc_error: mean |i_sur - i_bb| / steps over valid paths
      - valid_paths: number used
    """
    if not bracket_pairs:
        return {"path_agreement": None, "boundary_loc_error": None, "valid_paths": 0}

    agrees = []
    loc_errs = []
    valid = 0

    for (x1, x2) in bracket_pairs:
        x1 = x1.reshape(1, -1).astype(np.float32)
        x2 = x2.reshape(1, -1).astype(np.float32)

        ts = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        X_path = (1 - ts)[:, None] * x1 + ts[:, None] * x2
        X_path = np.ascontiguousarray(X_path.astype(np.float32, copy=False))

        P_bb = to_probabilities(classifier.predict(X_path))
        P_su = surrogate_model.predict_proba(X_path)

        yb = np.argmax(P_bb, axis=1)
        ys = np.argmax(P_su, axis=1)

        agrees.append(np.mean(yb == ys))

        # find first flip index (label change along path)
        def first_flip(y):
            for i in range(1, len(y)):
                if y[i] != y[i-1]:
                    return i
            return None

        i_bb = first_flip(yb)
        i_su = first_flip(ys)

        # Use only paths where the black-box actually flips
        if i_bb is not None and i_su is not None:
            loc_errs.append(abs(i_su - i_bb) / (steps - 1))
            valid += 1

    metrics = {
        "path_agreement": float(np.mean(agrees)) if agrees else None,
        "boundary_loc_error": float(np.mean(loc_errs)) if loc_errs else None,
        "valid_paths": int(valid),
        "total_pairs": int(len(bracket_pairs)),
    }

    print("\n🧭 Boundary Alignment (along bracket paths)")
    if metrics["path_agreement"] is not None:
        print(f"   • Path agreement (avg)     : {metrics['path_agreement']:.4f}")
    if metrics["boundary_loc_error"] is not None:
        print(f"   • Boundary location error  : {metrics['boundary_loc_error']:.4f} (0=perfect)")
    print(f"   • Valid boundary paths     : {metrics['valid_paths']}/{metrics['total_pairs']}")
    return metrics


# ---------------------------------- CLI ------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="ABLE Global Surrogate (Adversarial Bracketing) — with robust evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--model', required=True, choices=['MLP', 'TabNet', 'TabTransformer'], help='Black-box model')
    p.add_argument('--dataset', required=True,
                   choices=['credit', 'adult', 'breast_cancer', 'mushroom', 'car', 'covertype'])
    p.add_argument('--attack', default='PGD', choices=['PGD', 'FGSM', 'HOPSKIPJUMP'])
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    p.add_argument('--sample-points', type=int, default=100)
    p.add_argument('--sampling', default='random', choices=['random', 'diverse'])
    p.add_argument('--pairs-per-point', type=int, default=10)
    p.add_argument('--surrogate', default='LogisticRegression',
                   choices=['LogisticRegression', 'RandomForest', 'MLPProbability'])
    p.add_argument('--save-model', type=str, default=None)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seeds(args.seed)

    # Device
    dev = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else
                       args.device if args.device != 'auto' else 'cpu')
    print(f"🔧 Device: {dev}")

    # Load data
    X_train, X_test, y_train, y_test, feature_names, scaler, ht, num_classes = load_dataset(args.dataset)
    input_dim = X_train.shape[1]

    print(f"📂 Dataset: {args.dataset}")
    print(f"   • Train: {len(X_train)} | Test: {len(X_test)} | d={input_dim} | C={num_classes}")

    # Train black-box
    print(f"🤖 Training black-box: {args.model}")
    classifier = create_and_train_model(args.model, X_train, y_train, X_test, y_test, input_dim, num_classes, dev)

    # Build adversarial-only dataset & train surrogate
    surrogate_model, X_adv_all, P_adv_all, y_adv_all, bracket_pairs = train_global_surrogate(
        classifier=classifier,
        X_pool=X_train,
        num_sample_points=args.sample_points,
        sampling=args.sampling,
        pairs_per_point=args.pairs_per_point,
        attack=args.attack,
        surrogate=args.surrogate,
        seed=args.seed
    )

    # ----- Evaluation -----

    # 1) Training set fidelity (adversarial points only)
    train_metrics, _, _ = eval_on_set("Adversarial-Train", surrogate_model, classifier, X_adv_all, y_true=None)

    # 2) Test set fidelity (held-out)
    test_metrics, P_bb_test, P_sur_test = eval_on_set("Held-out Test", surrogate_model, classifier, X_test, y_true=y_test)

    # 3) Boundary alignment along bracket paths
    boundary_metrics = boundary_alignment_metrics(surrogate_model, classifier, bracket_pairs, steps=75)

    # 4) Report summary
    print("\n🎯 SUMMARY")
    print("═" * 70)
    print(f"Attack: {args.attack} | Surrogate: {args.surrogate}")
    print(f"Adversarial-Train class fidelity : {train_metrics['class_fidelity']:.4f}")
    print(f"Test class fidelity              : {test_metrics['class_fidelity']:.4f}")
    if test_metrics["js_fidelity"] is not None:
        print(f"Test JS fidelity                 : {test_metrics['js_fidelity']:.4f}")
    print(f"Test MSE fidelity (norm)         : {test_metrics['mse_fidelity']:.4f}")
    print(f"Test Brier fidelity (norm)       : {test_metrics['brier_fidelity']:.4f}")
    print(f"Test Conf-weighted fidelity      : {test_metrics['conf_weighted_fidelity']:.4f}")
    print(f"Test Max-prob correlation        : {test_metrics['maxprob_corr']:.4f}")
    if test_metrics["surrogate_acc_vs_true"] is not None:
        print(f"Surrogate acc vs true            : {test_metrics['surrogate_acc_vs_true']:.4f}")
        print(f"Black-box acc vs true            : {test_metrics['blackbox_acc_vs_true']:.4f}")
    if boundary_metrics["path_agreement"] is not None:
        print(f"Path agreement (boundary)        : {boundary_metrics['path_agreement']:.4f}")
    if boundary_metrics["boundary_loc_error"] is not None:
        print(f"Boundary location error          : {boundary_metrics['boundary_loc_error']:.4f}")

    # Save if requested
    if args.save_model:
        import pickle
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        payload = dict(
            surrogate_model=surrogate_model,
            feature_names=feature_names,
            training_adv_X=X_adv_all,
            training_adv_P=P_adv_all,
            bracket_pairs=bracket_pairs,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            boundary_metrics=boundary_metrics
        )
        with open(args.save_model, "wb") as f:
            pickle.dump(payload, f)
        print(f"\n💾 Saved surrogate+metrics to {args.save_model}")


if __name__ == "__main__":
    main()
