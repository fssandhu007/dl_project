"""Baselines and metrics. numpy / scipy / scikit-learn only."""
import numpy as np
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold


# ---------------- input-space baselines (B0-B2) ----------------
def bbox_distance(Xtr, X):
    lo, hi = Xtr.min(0), Xtr.max(0)
    w = np.maximum(hi - lo, 1e-12)
    return (np.maximum(0.0, np.maximum(lo - X, X - hi)) / w).max(1)


def knn_distance(Xtr, X, k=5):
    d, _ = NearestNeighbors(n_neighbors=k).fit(Xtr).kneighbors(X)
    return d.mean(1)


def mahalanobis(Xtr, X):
    P = np.linalg.pinv(np.atleast_2d(np.cov(Xtr, rowvar=False)))
    Z = X - Xtr.mean(0)
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", Z, P, Z), 0.0))


# ---------------- histogram score (B3, AdaptKAN-inspired) ----------------
class HistogramScore:
    """Per-layer, per-feature histogram of TRAINING activations with smoothing.
    score = mean over features of -log(bin probability); outside the training
    range the probability is the smoothing mass. A simplified re-implementation
    inspired by Moody & Usevitch (2025) -- not their exact EMA procedure."""

    def __init__(self, bins=20, alpha=1.0):
        self.bins, self.alpha = bins, alpha

    def fit(self, layer_inputs):
        self.edges, self.p, self.p_out = [], [], []
        for H in layer_inputs:
            N, n = H.shape
            edges = np.stack([np.linspace(H[:, i].min(), H[:, i].max() + 1e-12, self.bins + 1) for i in range(n)])
            counts = np.stack([np.histogram(H[:, i], bins=edges[i])[0] for i in range(n)])
            denom = N + self.alpha * (self.bins + 2)
            self.edges.append(edges)
            self.p.append((counts + self.alpha) / denom)
            self.p_out.append(self.alpha / denom)
        return self

    def score(self, layer_inputs):
        cols = []
        for H, edges, p, p_out in zip(layer_inputs, self.edges, self.p, self.p_out):
            S = np.zeros(H.shape)
            for i in range(H.shape[1]):
                idx = np.searchsorted(edges[i], H[:, i], side="right") - 1
                inside = (idx >= 0) & (idx < self.bins)
                prob = np.where(inside, p[i][np.clip(idx, 0, self.bins - 1)], p_out)
                S[:, i] = -np.log(prob)
            cols.append(S.mean(1))
        return np.stack(cols, 1)                                         # (N, L)


# ---------------- metrics ----------------
def spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def partial_spearman(score, err, control):
    """Spearman between score and err after regressing out the rank of `control`."""
    r = [rankdata(v).astype(float) for v in (score, err, control)]
    if min(np.ptp(v) for v in r) == 0:
        return np.nan
    C = np.column_stack([np.ones(len(r[2])), r[2]])
    res = [v - C @ np.linalg.lstsq(C, v, rcond=None)[0] for v in (r[0], r[1])]
    if min(np.ptp(v) for v in res) < 1e-12:
        return np.nan
    return float(np.corrcoef(res[0], res[1])[0, 1])


def partial_spearman_multi(score, err, controls):
    """Spearman between score and err after regressing out the ranks of SEVERAL control variables."""
    r = [rankdata(v).astype(float) for v in (score, err)]
    if min(np.ptp(v) for v in r) == 0:
        return np.nan
    C = np.column_stack([np.ones(len(score))] + [rankdata(c).astype(float) for c in controls])
    res = [v - C @ np.linalg.lstsq(C, v, rcond=None)[0] for v in r]
    if min(np.ptp(v) for v in res) < 1e-12:
        return np.nan
    return float(np.corrcoef(res[0], res[1])[0, 1])


def failure_threshold(err_val, q=95.0):
    return float(np.percentile(err_val, q))


def auroc(score, fail):
    fail = np.asarray(fail).astype(int)
    if fail.min() == fail.max():
        return np.nan
    return float(roc_auc_score(fail, score))


def risk_coverage(score, err, n_points=20):
    """Keep the lowest-score fraction of samples; report mean error among kept."""
    e = err[np.argsort(score, kind="stable")]
    cov = np.linspace(1.0 / n_points, 1.0, n_points)
    risk = np.array([e[: max(1, int(round(c * len(e))))].mean() for c in cov])
    return cov, risk, float(risk.mean())


def incremental_auroc(base_feats, extra_feats, fail, seed=0):
    """Cross-validated failure AUROC: baseline features vs baseline + coverage features."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)

    def cv(Fm):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        p = cross_val_predict(clf, Fm, fail, cv=skf, method="predict_proba")[:, 1]
        return float(roc_auc_score(fail, p))

    return cv(base_feats), cv(np.hstack([base_feats, extra_feats]))


def hidden_layer_diagnostics(cov, err):
    """Does the hidden layer ever flag samples the input-level check passes?
    cov: output of coverage_scores on TEST activations (grid support); err: normalised errors.
    'inbox' = every input feature inside its grid (input-level check passes)."""
    soft, hard = cov["soft_layer"], cov["hard_layer"]
    nan = float("nan")
    if soft.shape[1] < 2:
        return {"test_hidden_escape_rate": 0.0, "hidden_only_rate": 0.0, "err_med_inbox_clean": nan,
                "err_med_hidden_only": nan, "hidden_only_spearman": nan}
    inbox = soft[:, 0] == 0
    esc = (hard[:, 1:] > 0).any(1)
    hidden = soft[:, 1:].max(1)
    med = lambda m: float(np.median(err[m])) if m.sum() > 0 else nan
    return {"test_hidden_escape_rate": float(esc.mean()),
            "hidden_only_rate": float((inbox & esc).mean()),
            "err_med_inbox_clean": med(inbox & ~esc),
            "err_med_hidden_only": med(inbox & esc),
            "hidden_only_spearman": spearman(hidden[inbox], err[inbox]) if inbox.sum() > 10 else nan}


def region_diagnostics(scores, err, outside, hole):
    """Median error inside / outside the training box, and (if a hole exists) how well each score
    separates in-hole points from other in-box points."""
    out = {"err_med_in": float(np.median(err[~outside])) if (~outside).any() else float("nan"),
           "err_med_out": float(np.median(err[outside])) if outside.any() else float("nan")}
    if hole.any():
        inside = ~outside
        out["hole_err_med"] = float(np.median(err[hole]))
        out["inbox_nohole_err_med"] = float(np.median(err[inside & ~hole]))
        for s in ["B0_bbox", "B1_mahalanobis", "B2_knn", "B3_hist_sum", "OOG_input_soft",
                  "OOG_layer_soft_sum", "OOG_data_support_sum"]:
            out["hole_auroc_" + s] = auroc(scores[s][inside], hole[inside])
    return out
