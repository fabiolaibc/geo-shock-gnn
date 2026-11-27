"""Graph neural network and baselines for predicting station-level cascade impact."""
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv


def build_graphs(net, masks, impacts):
    """One PyG graph per scenario: intact topology, failed links flagged as edge features."""
    static = torch.tensor(net.static_node_features())
    ei = np.concatenate([np.stack([net.u, net.v]), np.stack([net.v, net.u])], axis=1)
    edge_index = torch.tensor(ei, dtype=torch.long)
    length = net.length_km / net.length_km.max()
    deg = np.bincount(np.concatenate([net.u, net.v]), minlength=net.n).astype(np.float32)
    graphs = []
    for failed, y in zip(masks, impacts):
        f = failed.astype(np.float32)
        inc = np.bincount(net.u, weights=f, minlength=net.n) + np.bincount(net.v, weights=f, minlength=net.n)
        dyn = np.column_stack([inc / deg, (inc > 0).astype(np.float32)]).astype(np.float32)
        x = torch.cat([static, torch.tensor(dyn)], dim=1)
        urban = (~net.is_rail).astype(np.float32)
        ea = np.column_stack([np.concatenate([f, f]), np.concatenate([length, length]),
                              np.concatenate([urban, urban])]).astype(np.float32)
        graphs.append(Data(x=x, edge_index=edge_index, edge_attr=torch.tensor(ea),
                           y=torch.tensor(y, dtype=torch.float32)))
    return graphs


class CascadeGNN(nn.Module):
    """Residual GATv2 stack. Depth matters: impact travels many hops along a sparse rail graph."""

    def __init__(self, in_dim, hidden=64, layers=8, heads=4, edge_dim=3, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([
            GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
            for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data, return_attention=False):
        h = torch.relu(self.inp(data.x))
        att = None
        for conv, norm in zip(self.convs, self.norms):
            if return_attention:
                m, att = conv(h, data.edge_index, data.edge_attr, return_attention_weights=True)
            else:
                m = conv(h, data.edge_index, data.edge_attr)
            h = norm(h + torch.relu(m))
        y = torch.sigmoid(self.out(h)).squeeze(-1)
        return (y, att) if return_attention else y


class NodeMLP(nn.Module):
    """Baseline with the same node features but no message passing (ignores network structure)."""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data):
        return torch.sigmoid(self.net(data.x)).squeeze(-1)
