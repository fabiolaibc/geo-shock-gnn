"""Figures for the README.  Run after training:  python -m src.plots"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm

from .network import RailNetwork

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def segments(net, rail_only=True):
    keep = net.is_rail if rail_only else np.ones(len(net.u), dtype=bool)
    return [[(net.lon[a], net.lat[a]), (net.lon[b], net.lat[b])] for a, b in zip(net.u[keep], net.v[keep])]


def map_criticality(net):
    crit = pd.read_csv(RES / "link_criticality.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    vmax = crit[["criticality_true", "criticality_gnn"]].to_numpy().max()
    for ax, col, title in [(axes[0], "criticality_true", "Simulated (ground truth)"),
                           (axes[1], "criticality_gnn", "Predicted by the GNN")]:
        vals = crit[col].to_numpy()
        lc = LineCollection(segments(net), array=vals, cmap="magma_r", norm=PowerNorm(0.4, 0, vmax),
                            linewidths=1.2 + 5 * np.sqrt(vals / vmax))
        ax.add_collection(lc)
        ax.scatter(net.lon, net.lat, s=6, color=INK, zorder=3)
        ax.set_title(title, color=INK)
        ax.set_aspect(1 / np.cos(np.radians(53.3))); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(lc, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("Share of national demand disrupted if this link fails (power scale)")
    fig.suptitle("Link criticality on the Irish rail network (single-link failures)", color=INK)
    fig.savefig(FIG / "link_criticality_map.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def scatter_test():
    d = np.load(RES / "test_predictions.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, key, title in [(axes[0], "same", "Test: shocks in the training region"),
                           (axes[1], "west", "Test: shocks in the held-out west")]:
        p, t = d[f"{key}_pred"].ravel(), d[f"{key}_true"].ravel()
        ax.hexbin(t, p, gridsize=45, bins="log", cmap="Blues", mincnt=1)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        ax.set_xlabel("Simulated station impact"); ax.set_title(title, color=INK)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("GNN-predicted station impact")
    fig.savefig(FIG / "pred_vs_true.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def map_backtest(net, name, title):
    y_true, y_pred = np.load(RES / f"backtest_{name}.npy")
    m = json.loads((RES / "metrics.json").read_text())["backtests"][name]
    failed = set(tuple(x.split("-")) for x in m["links_failed"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8))
    for ax, y, sub in [(axes[0], y_true, "Simulated"), (axes[1], y_pred, "GNN prediction")]:
        segs = segments(net)
        rail = net.edges[net.is_rail].reset_index(drop=True)
        is_f = np.array([(rail.u[k], rail.v[k]) in failed for k in range(len(segs))])
        ax.add_collection(LineCollection([s for s, f in zip(segs, is_f) if not f], colors=GRID, linewidths=1.5))
        ax.add_collection(LineCollection([s for s, f in zip(segs, is_f) if f], colors="#d62728", linewidths=3.5))
        sc = ax.scatter(net.lon, net.lat, c=y, cmap="magma_r", vmin=0, vmax=1, s=18 + 60 * y,
                        edgecolor=INK, linewidth=0.3, zorder=3)
        ax.set_title(sub, color=INK)
        ax.set_aspect(1 / np.cos(np.radians(53.3))); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.02); cb.set_label("Station impact (share of trips lost or delayed)")
    fig.suptitle(title, color=INK)
    fig.savefig(FIG / f"backtest_{name}.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def learning_curve():
    d = np.load(RES / "test_predictions.npz")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(d["hist_gnn"], label="GNN", color="#2a6fdb", lw=2)
    ax.plot(d["hist_mlp"], label="MLP (no graph)", color="#e8833a", lw=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE"); ax.grid(color=GRID); ax.legend(frameon=False)
    fig.savefig(FIG / "learning_curve.png", dpi=160, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    net = RailNetwork()
    map_criticality(net)
    scatter_test()
    map_backtest(net, "malahide_viaduct", "Back-test: Malahide-Donabate link out (cf. viaduct collapse, 2009)")
    map_backtest(net, "east_coast_storm", "Illustrative coastal storm: Bray-Wicklow links out")
    learning_curve()
    print("figures written to", FIG)
