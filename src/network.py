"""Build the rail network graph, edge lengths and an origin-destination demand matrix."""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import csgraph_from_dense, dijkstra

DATA = Path(__file__).resolve().parents[1] / "data"
TRACK_FACTOR = 1.15  # straight-line distance -> approximate track distance
TRANSFER_PENALTY = 4.0  # an urban transfer (e.g. Luas between Connolly and Heuston) costs ~4x its distance


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


class RailNetwork:
    """Undirected rail network with station attributes, edge lengths and gravity-model demand."""

    def __init__(self, stations_csv=DATA / "stations.csv", edges_csv=DATA / "edges.csv",
                 gravity_beta=1.5, min_trip_km=30.0, urban_km=10.0):
        self.stations = pd.read_csv(stations_csv).reset_index(drop=True)
        self.edges = pd.read_csv(edges_csv).reset_index(drop=True)
        self.idx = {sid: i for i, sid in enumerate(self.stations.station_id)}
        self.n = len(self.stations)
        self.u = self.edges.u.map(self.idx).to_numpy()
        self.v = self.edges.v.map(self.idx).to_numpy()
        lat, lon = self.stations.lat.to_numpy(), self.stations.lon.to_numpy()
        self.lat, self.lon = lat, lon
        self.length_km = haversine_km(lat[self.u], lon[self.u], lat[self.v], lon[self.v]) * TRACK_FACTOR
        self.is_rail = (self.edges["mode"] == "rail").to_numpy()
        self.length_km = np.where(self.is_rail, self.length_km, self.length_km * TRANSFER_PENALTY)
        self.edges["length_km"] = self.length_km
        self.mid_lat = (lat[self.u] + lat[self.v]) / 2
        self.mid_lon = (lon[self.u] + lon[self.v]) / 2

        self.G = nx.Graph()
        self.G.add_nodes_from(range(self.n))
        for k, (a, b) in enumerate(zip(self.u, self.v)):
            self.G.add_edge(a, b, length=self.length_km[k], eid=k)

        self.base_dist = self.shortest_paths(np.zeros(len(self.u), dtype=bool))
        self.demand = self._gravity_demand(gravity_beta, min_trip_km, urban_km)

    def shortest_paths(self, failed):
        """All-pairs shortest path length (km) with the failed edges removed (inf if unreachable)."""
        keep = ~failed
        mat = np.full((self.n, self.n), np.inf)
        for a, b in ((self.u, self.v), (self.v, self.u)):
            np.minimum.at(mat, (a[keep], b[keep]), self.length_km[keep])  # parallel links: keep the shortest
        return dijkstra(csgraph_from_dense(mat, null_value=np.inf), directed=False)

    def _gravity_demand(self, beta, min_trip_km, urban_km):
        """Gravity model d_ij = P_i P_j / max(L_ij, min_trip_km)^beta.

        The distance floor stops short urban pairs (e.g. Connolly-Heuston, 4 km) from dominating:
        in reality those trips are served by DART, Luas and bus, which this graph does not include.
        Pairs closer than urban_km are treated as urban trips and given no rail demand.
        """
        p = self.stations.pop_weight.to_numpy(dtype=float)
        d = np.maximum(self.base_dist, min_trip_km)
        d = np.where(np.eye(self.n, dtype=bool), np.inf, d)
        demand = np.outer(p, p) / np.power(d, beta)
        demand[self.base_dist < urban_km] = 0.0
        np.fill_diagonal(demand, 0.0)
        return demand / demand.sum()

    def static_node_features(self):
        """Per-station features that do not depend on the shock scenario."""
        deg = np.array([self.G.degree(i) for i in range(self.n)], dtype=float)
        btw = nx.betweenness_centrality(self.G, weight="length")
        btw = np.array([btw[i] for i in range(self.n)])
        pop = np.log1p(self.stations.pop_weight.to_numpy(dtype=float))
        out_demand = self.demand.sum(1)
        feats = np.column_stack([
            (self.lat - self.lat.mean()) / self.lat.std(),
            (self.lon - self.lon.mean()) / self.lon.std(),
            deg / deg.max(),
            btw / btw.max(),
            pop / pop.max(),
            out_demand / out_demand.max(),
            (deg == 1).astype(float),
        ])
        return feats.astype(np.float32)
