"""Generate scenarios, train the GNN and the baselines, evaluate, and save results.

Run from the repository root:  python -m src.train
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader

from .metrics import node_metrics, system_from_nodes
from .model import CascadeGNN, NodeMLP, build_graphs
from .network import RailNetwork
from .simulate import cascade_impact, generate, hazard_scenario

ROOT = Path(__file__).resolve().parents[1]
WEST_LON = -8.8  # shocks centred west of this longitude are held out of training


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)


def fit(model, train, val, epochs, lr=2e-3, patience=15):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    tl = DataLoader(train, batch_size=64, shuffle=True)
    vl = DataLoader(val, batch_size=256)
    best, best_state, wait, history = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        for b in tl:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(b), b.y)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = np.mean([torch.nn.functional.l1_loss(model(b), b.y).item() for b in vl])
        sched.step(v); history.append(float(v))
        if v < best - 1e-5:
            best, wait = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model, graphs, n):
    model.eval()
    out = [model(b).numpy() for b in DataLoader(graphs, batch_size=256)]
    return np.concatenate(out).reshape(-1, n)


def heuristic(graphs, n):
    """Naive rule: a station's impact equals the share of its own links that failed."""
    return np.stack([g.x[:, -2].numpy() for g in graphs]).reshape(-1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    net = RailNetwork()
    n = net.n
    east = lambda lat, lon: lon >= WEST_LON
    west = lambda lat, lon: lon < WEST_LON

    m_tr, c_tr, y_tr, s_tr = generate(net, args.train, seed=args.seed + 1, centre_filter=east)
    m_te, c_te, y_te, s_te = generate(net, args.test, seed=args.seed + 2, centre_filter=east)
    m_w, c_w, y_w, s_w = generate(net, args.test, seed=args.seed + 3, centre_filter=west)

    g_tr = build_graphs(net, m_tr, y_tr)
    n_val = len(g_tr) // 8
    g_val, g_tr = g_tr[:n_val], g_tr[n_val:]
    g_te, g_w = build_graphs(net, m_te, y_te), build_graphs(net, m_w, y_w)
    in_dim = g_tr[0].x.shape[1]

    gnn = CascadeGNN(in_dim)
    hist_gnn = fit(gnn, g_tr, g_val, args.epochs)
    mlp = NodeMLP(in_dim)
    hist_mlp = fit(mlp, g_tr, g_val, args.epochs)

    results = {"config": vars(args), "n_stations": n, "n_links": int(len(net.u)),
               "network_km": float(net.length_km.sum()), "epochs_run": {"gnn": len(hist_gnn), "mlp": len(hist_mlp)}}
    preds = {}
    for name, graphs, y, sysy in [("test_same_region", g_te, y_te, s_te), ("test_west_holdout", g_w, y_w, s_w)]:
        p_g, p_m, p_h = predict(gnn, graphs, n), predict(mlp, graphs, n), heuristic(graphs, n)
        preds[name] = (p_g, y)
        block = {}
        for label, p in [("GNN", p_g), ("MLP_no_graph", p_m), ("Heuristic_local_failures", p_h)]:
            mt = node_metrics(p, y)
            sp = system_from_nodes(p, net.demand)
            mt["System_impact_Spearman"] = float(spearmanr(sp, sysy).statistic)
            block[label] = mt
        results[name] = block

    # Link criticality: fail each link alone, rank links by national disruption.
    crit_true, crit_gnn, crit_mlp = [], [], []
    masks = []
    rail_ids = np.flatnonzero(net.is_rail)
    for k in rail_ids:
        f = np.zeros(len(net.u), dtype=bool); f[k] = True; masks.append(f)
        crit_true.append(cascade_impact(net, f)[1])
    gs = build_graphs(net, np.array(masks), np.zeros((len(masks), n), dtype=np.float32))
    crit_gnn = system_from_nodes(predict(gnn, gs, n), net.demand)
    crit_mlp = system_from_nodes(predict(mlp, gs, n), net.demand)
    crit_true = np.array(crit_true)
    top_true = set(np.argsort(-crit_true)[:10])
    results["link_criticality"] = {
        "GNN_Spearman": float(spearmanr(crit_gnn, crit_true).statistic),
        "MLP_Spearman": float(spearmanr(crit_mlp, crit_true).statistic),
        "GNN_top10_overlap": len(top_true & set(np.argsort(-crit_gnn)[:10])),
        "MLP_top10_overlap": len(top_true & set(np.argsort(-crit_mlp)[:10])),
    }
    net.edges.iloc[rail_ids].assign(criticality_true=crit_true, criticality_gnn=crit_gnn).to_csv(
        ROOT / "results" / "link_criticality.csv", index=False)

    # Back-tests on named events.
    backtests = {}
    k = net.edges.index[(net.edges.u == "MLH") & (net.edges.v == "DNB")][0]
    f_mal = np.zeros(len(net.u), dtype=bool); f_mal[k] = True
    rng = np.random.default_rng(99)
    f_storm = np.zeros(len(net.u), dtype=bool)
    se = net.edges.line.eq("South East").to_numpy()
    near = (net.mid_lat < 53.21) & (net.mid_lat > 52.95)
    f_storm[se & near] = True
    for name, f, note in [
        ("malahide_viaduct", f_mal, "Malahide-Donabate link out (cf. viaduct collapse, Aug 2009)"),
        ("east_coast_storm", f_storm, "Illustrative coastal storm: Bray-Greystones-Wicklow links out"),
    ]:
        y_true, sys_true = cascade_impact(net, f)
        g = build_graphs(net, f[None], y_true[None])
        y_pred = predict(gnn, g, n)[0]
        backtests[name] = {
            "note": note,
            "links_failed": net.edges.loc[f, ["u", "v"]].astype(str).agg("-".join, axis=1).tolist(),
            "system_impact_true": float(sys_true),
            "system_impact_gnn": float(system_from_nodes(y_pred[None], net.demand)[0]),
            "station_Spearman": float(spearmanr(y_pred, y_true).statistic),
            "MAE": float(np.abs(y_pred - y_true).mean()),
            "top5_true": [net.stations.station_id[i] for i in np.argsort(-y_true)[:5]],
            "top5_gnn": [net.stations.station_id[i] for i in np.argsort(-y_pred)[:5]],
        }
        np.save(ROOT / "results" / f"backtest_{name}.npy", np.stack([y_true, y_pred]))
    results["backtests"] = backtests

    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2))
    torch.save(gnn.state_dict(), ROOT / "results" / "gnn.pt")
    np.savez_compressed(ROOT / "results" / "test_predictions.npz",
                        same_pred=preds["test_same_region"][0], same_true=preds["test_same_region"][1],
                        west_pred=preds["test_west_holdout"][0], west_true=preds["test_west_holdout"][1],
                        hist_gnn=np.array(hist_gnn), hist_mlp=np.array(hist_mlp))
    print(json.dumps({k: v for k, v in results.items() if k != "backtests"}, indent=2))
    print(json.dumps(backtests, indent=2))


if __name__ == "__main__":
    main()
