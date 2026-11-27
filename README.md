# Shock propagation on the Irish rail network with Graph Neural Networks

A small, reproducible proof of concept: **can a Graph Neural Network learn how a disruption on one part of a rail network cascades to every station, and which links matter most?**

The network is the Irish intercity and commuter rail network. Shocks range from a single asset failure (a bridge or embankment) to spatially correlated hazards such as storms and floods. A GNN learns to predict, for every station, how much of its travel demand is lost or forced onto a detour.

This is a first step towards modelling how shocks propagate through multimodal transport and supply-chain networks (rail, road, ports, energy) for infrastructure resilience and policy.

![Link criticality](figures/link_criticality_map.png)

## What it does

1. **Network.** 91 stations and 93 rail links (about 1,740 km of modelled track), built from public station locations. A Luas transfer between Dublin Connolly and Heuston is included as an urban link that never fails.
2. **Demand.** A gravity model gives an origin-destination demand matrix: d<sub>ij</sub> ∝ P<sub>i</sub>P<sub>j</sub> / max(L<sub>ij</sub>, 30 km)<sup>1.5</sup>. Station weights are illustrative, and urban pairs under 10 km have no rail demand.
3. **Shocks.** 70% are spatial hazards: a random centre and radius (10–50 km), with each link inside failing with probability 0.4–0.9. The other 30% are one to three independent asset failures.
4. **Cascade impact (the label).** For each station *i*:

   impact<sub>i</sub> = Σ<sub>j</sub> d<sub>ij</sub> c<sub>ij</sub> / Σ<sub>j</sub> d<sub>ij</sub>

   Here c<sub>ij</sub> = 1 if *j* becomes unreachable. Otherwise c<sub>ij</sub> is the relative detour on the shortest path, capped at 1. National impact is the demand-weighted sum.
5. **Model.** An 8-layer residual GATv2 network (PyTorch Geometric). It sees the intact graph, with failed links flagged as edge features. Depth matters because effects travel many hops along a sparse rail network.
6. **Baselines.**
   - An MLP with the same station features but no message passing.
   - A naive rule: impact = share of a station's own links that failed.

## Results (seed 0)

The model was trained on 3,500 scenarios centred east of 8.8°W. It was tested on 1,000 new scenarios from the same region, and on 1,000 scenarios centred in the **held-out west**.

| Test set | Model | MAE | R² | Spearman (stations, per scenario) | Spearman (national impact) |
|---|---|---|---|---|---|
| Same region | **GNN** | **0.043** | **0.89** | **0.67** | **0.99** |
| | MLP, no graph | 0.157 | 0.30 | 0.51 | 0.88 |
| | Naive rule | 0.135 | 0.06 | 0.34 | 0.88 |
| Held-out west | **GNN** | **0.022** | **0.97** | **0.81** | **0.98** |
| | MLP, no graph | 0.117 | 0.39 | 0.56 | 0.73 |
| | Naive rule | 0.042 | 0.54 | 0.34 | 0.73 |

**Link criticality.** Each rail link was failed on its own and the links ranked by national impact. The GNN ranking matches the simulation with Spearman 0.99, and it recovers **10 of the 10** most critical links. The MLP scores 0.76 and recovers 6 of 10.

**Named scenarios (replayed on the modelled network):**

| Scenario | National impact, simulated | National impact, GNN | Top-5 affected stations |
|---|---|---|---|
| Malahide–Donabate link out (cf. the 2009 viaduct collapse) | 0.133 | 0.102 | 4 of 5 match |
| Coastal storm, Bray–Greystones–Wicklow links out (illustrative) | 0.087 | 0.079 | 5 of 5 match |

![Back-test](figures/backtest_malahide_viaduct.png)
![Predicted vs simulated](figures/pred_vs_true.png)

## Limitations

- **The labels come from a simulator,** not from observed disruptions. The GNN is a learned surrogate of a shortest-path model with gravity demand. On a 91-node network the simulator itself is fast. The surrogate becomes useful at continental scale, on multilayer networks, or when the impact model is too expensive to run for many scenarios.
- **The network is simplified.** Station coordinates are approximate, freight-only lines are left out, and link capacity and timetables are not modelled. Station weights are illustrative population proxies, not ticketing data.
- **The western hold-out is easier than it looks.** Western branch lines are sparse, so impacts are more local; even the naive rule reaches R² 0.54 there. The same-region test is the harder one.
- **The GNN under-predicts some mid-range impacts.** In the same-region test there is a visible band where the true impact is 0.2–0.6 and the prediction is close to 0. It also slightly overstates the criticality of low-traffic western links.
- **One seed only.** Results across several seeds are still to do.

## Next steps

- **Multilayer graph.** Couple rail with ports (Rosslare Europort, Dublin Port), road and energy links.
- **Generative scenarios.** A conditional VAE or GAN that generates plausible compound shocks, instead of random hazard circles.
- **Real demand.** Origin-destination demand from journey records, to replace the gravity model.
- **Explainability.** Attention-based attribution and SHAP for the predicted cascades.
- **Validation.** Multi-seed runs, and back-tests against observed historical disruptions.

## Run it

```bash
pip install -r requirements.txt
python -m src.train        # generates scenarios, trains GNN and baselines (~8 min on CPU)
python -m src.plots        # writes figures/
```

The outputs are `results/metrics.json`, `results/link_criticality.csv`, `results/gnn.pt` and the figures in `figures/`. To use your own network, replace `data/stations.csv` (station_id, name, lat, lon, pop_weight) and `data/edges.csv` (u, v, line, mode).

## Repository layout

```
data/        stations.csv, edges.csv
src/
  network.py   graph, track lengths, gravity demand, shortest paths
  simulate.py  hazard and asset-failure scenarios, cascade impact
  model.py     GATv2 GNN, MLP baseline, PyG graph builder
  train.py     training, evaluation, link criticality, back-tests
  metrics.py   MAE, R², Spearman, national impact
  plots.py     figures
results/     metrics and trained model
figures/     maps and charts
```

## Author

Fabiola Iasi Barros Costa: GIS, remote sensing and applied AI for transport infrastructure. MSc in GIS and Remote Sensing (University College Cork).

Built with PyTorch Geometric. MIT licence.
