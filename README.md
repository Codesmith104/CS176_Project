# Modern Cinema Collaboration Network (2018–2023)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Codesmith104/CS176_Project/blob/main/Cinema_Network_Analysis.ipynb)

---

## Project Overview
This project builds and studies an actor collaboration network from `1,634` U.S. feature films released from `2018` to `2023`. Movie data comes from the public Wikipedia Movie Data JSON dataset ([prust/wikipedia-movie-data](https://github.com/prust/wikipedia-movie-data)). Each film keeps only its top `4` billed actors to stop large casts from forming artificial cliques (`6` edges per film).

Methods follow **CS 176 lecture slides and class activities** whenever possible:
* **From CS 176 Lectures and Activities:** Bipartite social-affiliation projection (Lecture 4), degree centrality, connected components, shortest-path diameter, local clustering coefficient, Freeman betweenness centrality, edge betweenness (Lecture 2 & Activity 0-1), Granovetter weak ties, Burt structural holes, Jaccard neighborhood overlap, Girvan-Newman edge removal, Louvain clustering, and modularity $Q$ (Lecture 3 & Activity 2), plus Preferential Attachment (Activity 0-1).
* **From Outside Sources:** Small-world random graph comparison ($C_{\text{rand}} \approx \rho$), Adamic-Adar Index, Resource Allocation Index, and held-out ROC-AUC link prediction tests (`Liben-Nowell & Kleinberg, 2007`; `Watts & Strogatz, 1998`; `scikit-learn`).

---

## Network Summary Results
* **Full Graph:** `3,296` actor nodes, `8,602` edges (`8,435` weak ties with `w = 1` / `98.06%`; `167` repeat ties with `w >= 2` / `1.94%`), `143` connected components, density `0.001584`, average clustering `0.7235`.
* **Giant Connected Component (GCC):** `2,774` actor nodes (`84.16%`), `7,885` edges, density `0.002050`, clustering `0.6887`, diameter `13` hops, average path length `5.096` hops.
* **Louvain Partition:** `33` communities with modularity `Q = 0.6561`.

### Top-5 Centrality Rankings
* **Degree:** Bruce Willis (`45`), Frank Grillo (`37`), Lil Rel Howery (`34`), Margot Robbie (`32`), Tiffany Haddish (`32`).
* **Betweenness Centrality ($C_B$ in GCC):** Bruce Willis (`0.04464`), Frank Grillo (`0.03760`), Lil Rel Howery (`0.02942`), Tiffany Haddish (`0.02760`), Ryan Reynolds (`0.02724`).
* **Local Clustering ($C_i$, Degree >= 5):** Spencer Locke, Danai Gurira, Michael Greyeyes, Chaske Spencer, Dan Fogler (all `0.6000`).

### Girvan-Newman Splits on Largest Community $C_0$ (`139` Nodes, `292` Edges)
* **Split 1 (Step 12):** Removed `('Kevin Hart', 'Mark Wahlberg')` ($C_B = 0.3326$) -> sizes `[110, 29]`, $Q = 0.2711$
* **Split 2 (Step 23):** Removed `('Elizabeth Olsen', 'Benedict Wong')` ($C_B = 0.3116$) -> sizes `[61, 49, 29]`, $Q = 0.5546$
* **Split 3 (Step 30):** Removed `('Hugh Jackman', 'Zach Galifianakis')` ($C_B = 0.0532$) -> sizes `[51, 49, 29, 10]`, $Q = 0.5854$
* **Split 4 (Step 36):** Removed `('Gabriel LaBelle', 'Seth Rogen')` ($C_B = 0.0436$) -> sizes `[51, 38, 29, 11, 10]`, $Q = 0.6089$

### Link Prediction Benchmark (`500` Held-Out Edges + `500` Non-Edges)
* **Jaccard Coefficient:** `ROC-AUC = 0.9852`
* **Adamic-Adar Index (outside):** `ROC-AUC = 0.9851`
* **Resource Allocation Index (outside):** `ROC-AUC = 0.9851`
* **Preferential Attachment:** `ROC-AUC = 0.6264`

---

## Project Files
Both code files run the same pipeline and produce identical results. `build_cinema_network.py` is the standalone script for terminal runs (writes `cinema_network.graphml` and saves all 300 DPI plots to disk), and `Cinema_Network_Analysis.ipynb` is the interactive Jupyter / Google Colab notebook with saved printed output and inline plots.

```text
├── README.md                              # Project summary and instructions
├── Cinema_Network_Analysis.ipynb          # Interactive Colab / Jupyter copy (same pipeline)
├── build_cinema_network.py                # Main Python script for graph, metrics, and PNG plots
├── cinema_network.graphml                 # Saved actor network in GraphML format
├── movies_cache.json                      # Raw Wikipedia JSON movie dataset
├── preliminary_network.png                # Figure 1: 115-node connected backbone (300 DPI)
├── figure1_network_topology.png           # Figure 1 copy for reference (300 DPI)
├── figure2_girvan_newman_splits.png       # Figure 2: Girvan-Newman C0 splits (300 DPI)
└── figure3_network_distributions.png      # Figure 3: Degree, weights, betweenness, ROC curves
```

---

## How to Run
Requirements: Python 3.10+, `networkx`, `matplotlib`, `scikit-learn`, `numpy` (via `uv` or `pip`).

Run the script from the project folder:
```bash
uv run --with networkx --with matplotlib --with scikit-learn --with numpy python build_cinema_network.py
```

The script performs these steps:
1. Loads the movie dataset (`2018–2023`, `1,634` films).
2. Builds the undirected weighted actor graph $G = (V, E, W)$ and saves `cinema_network.graphml`.
3. Prints network metrics, top-5 centralities, and Louvain modularity.
4. Runs Girvan-Newman edge removals on $C_0$ and prints split steps.
5. Runs the link prediction train/test split and prints ROC-AUC scores.
6. Saves all network plots at 300 DPI.

---

## Interactive Google Colab
Open the notebook in Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Codesmith104/CS176_Project/blob/main/Cinema_Network_Analysis.ipynb)
