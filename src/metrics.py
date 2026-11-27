import numpy as np
from scipy.stats import spearmanr


def node_metrics(pred, true):
    """pred, true: arrays of shape (scenarios, stations)."""
    err = pred - true
    mae = float(np.abs(err).mean())
    r2 = float(1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum())
    rhos = []
    for p, t in zip(pred, true):
        if np.ptp(t) > 0:
            rhos.append(spearmanr(p, t).statistic)
    return {"MAE": mae, "R2": r2, "Spearman_per_scenario": float(np.nanmean(rhos))}


def system_from_nodes(node_impact, demand):
    """National share of demand disrupted, from station-level impacts weighted by outbound demand."""
    w = demand.sum(1)
    return node_impact @ w
