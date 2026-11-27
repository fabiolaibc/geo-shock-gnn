"""Shock scenarios on the rail network and the cascade impact they cause at every station.

Impact of a station i (0 = unaffected, 1 = all of its trips lost):
    impact_i = sum_j d_ij * c_ij / sum_j d_ij
    c_ij = 1                                  if j becomes unreachable from i
         = min(1, (L'_ij - L_ij) / L_ij)      otherwise (relative detour)
where d_ij is the gravity-model demand and L, L' are shortest-path lengths before and after the shock.
"""
import numpy as np

from .network import haversine_km


def cascade_impact(net, failed):
    new = net.shortest_paths(failed)
    base = net.base_dist
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.isinf(new), 1.0, np.minimum(1.0, (new - base) / base))
    np.fill_diagonal(rel, 0.0)
    w = net.demand
    impact = (w * rel).sum(1) / w.sum(1)
    system = float((w * rel).sum())  # share of national demand disrupted
    return impact.astype(np.float32), system


def hazard_scenario(net, rng, centre=None):
    """Spatially correlated hazard (storm, flood): edges near a centre fail with a probability."""
    if centre is None:
        k = rng.integers(net.n)
        centre = (net.lat[k] + rng.normal(0, 0.15), net.lon[k] + rng.normal(0, 0.25))
    radius = rng.uniform(10, 50)
    p_fail = rng.uniform(0.4, 0.9)
    dist = haversine_km(centre[0], centre[1], net.mid_lat, net.mid_lon)
    failed = (dist < radius) & (rng.random(len(dist)) < p_fail) & net.is_rail
    return failed, centre


def asset_scenario(net, rng):
    """Independent asset failures (bridge, embankment, signalling): 1 to 3 random rail links."""
    failed = np.zeros(len(net.u), dtype=bool)
    failed[rng.choice(np.flatnonzero(net.is_rail), size=rng.integers(1, 4), replace=False)] = True
    k = np.flatnonzero(failed)[0]
    return failed, (net.mid_lat[k], net.mid_lon[k])


def generate(net, n_scenarios, seed=0, hazard_share=0.7, centre_filter=None, max_tries=50):
    """Return failed-edge masks, shock centres, per-station impacts and system impact.

    centre_filter(lat, lon) -> bool can restrict where shocks happen (used for a spatial hold-out).
    """
    rng = np.random.default_rng(seed)
    masks, centres, impacts, systems = [], [], [], []
    while len(masks) < n_scenarios:
        for _ in range(max_tries):
            if rng.random() < hazard_share:
                failed, centre = hazard_scenario(net, rng)
            else:
                failed, centre = asset_scenario(net, rng)
            ok = failed.any() and (centre_filter is None or centre_filter(*centre))
            if ok:
                break
        else:
            continue
        imp, sysimp = cascade_impact(net, failed)
        masks.append(failed); centres.append(centre); impacts.append(imp); systems.append(sysimp)
    return (np.array(masks), np.array(centres), np.array(impacts), np.array(systems, dtype=np.float32))
