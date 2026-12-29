# AI-Based Interfacial Contact Area Prediction in 3D Granular Media

[![DOI](https://img.shields.io/badge/DOI-10.21203%2Frs.3.rs--11710298%2Fv1-blue)](https://doi.org/10.21203/rs.3.rs-11710298/v1)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-Preprint-00CCBB?logo=researchgate&logoColor=white)](https://www.researchgate.net/publication/417840413_AI-Based_Interfacial_Contact_Area_Prediction_in_3D_Granular_Media_Benchmarking_Volumetric_CNN_GNN_and_Classical_Surface_Meshing)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)

**Authors:** Mohammad Sadique Pathan¹ and Prof. Mayank Goswami¹,²  
¹ *Department of Physics, Indian Institute of Technology Roorkee*  
² *Mehta Family School of Data Science and Artificial Intelligence, Indian Institute of Technology Roorkee*

**Preprint (Research Square):** [10.21203/rs.3.rs-11710298/v1](https://doi.org/10.21203/rs.3.rs-11710298/v1) | **Mirror:** [ResearchGate](https://www.researchgate.net/publication/417840413_AI-Based_Interfacial_Contact_Area_Prediction_in_3D_Granular_Media_Benchmarking_Volumetric_CNN_GNN_and_Classical_Surface_Meshing)

---

## Overview

Accurate estimation of inter-particle contact area ($A_{ij}$) from 3D X-ray micro-computed tomography ($\mu\text{CT}$) governs DEM contact stiffness, thermal/electrical conductance, and sintering diffusion rates. Classical Marching-Cubes triangulation on voxelized binary masks suffers from the **Cauchy-Crofton staircase paradox**, inflating curved contact areas by **40%–80%** while scaling poorly to thousands of grains.

This repository provides the full benchmark code, trained neural network weights, and evaluation outputs across **250 synthetic 3D granular phantoms** ($256^3$ voxels, **50,800 particles**, **48,750 contact interfaces**) under both **DEM-coupled (known sphere geometry)** and **blind tomographic (voxel-only)** regimes:

* **4-Block 3D CNN (`ContactArea3DCNN`)**: Purely blind volumetric estimator operating on lossless `uint8` $48^3$ binary dual-particle patches (742,529 parameters).
* **3-Layer Bidirectional GraphSAGE (`ContactAreaGraphSAGE`)**: Undirected message passing on contact graph $G=(V,E)$ with permutation-invariant symmetric edge fusion $\Phi_{uv} \in \mathbb{R}^{195}$ (50,625 parameters).
* **Multimodal Hybrid GNN + 3D CNN**: Joint 324-D fusion of graph edge embeddings, 128-D CNN patch embeddings, and scalar CNN predictions (67,265 fusion parameters).
* **200-Tree Random Forest**: Interpretable tabular baseline on 13 explicitly symmetrized pairwise features.
* **Classical Marching-Cubes Baseline**: Unsmoothed local isosurface triangulation ($\text{level}=0.5$, $52^3$ crop) via inclusion-exclusion.

---

## Key Benchmark Results

### 1. Held-Out Test Set Performance (38 Phantoms, 7,466 Contacts)

| Model / Paradigm | Input Representation | MAE ($\text{vx}^2$) ↓ | RMSE ($\text{vx}^2$) ↓ | MAPE (%) | $R^2$ ↑ | Latency (ms/phantom) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical Marching-Cubes** | Segmented $52^3$ voxel crop | 42.750 | 47.314 | 72.24% | 0.50471 | 3,555.60 |
| **4-Block 3D CNN (Blind)** | $48^3$ binary dual-particle patches | 2.434 | 3.172 | 128.17% *(1.84% for $\delta \ge 1$ vx)* | 0.99788 | 166.23 |
| **Hybrid GNN + 3D CNN** | Graph $G=(V,E)$ + 128-D CNN | 2.026 | 2.589 | 18.07% | 0.99859 | 168.68 |
| **Random Forest (200 Trees)** | 13 symmetric tabular features | 0.409 | 0.634 | 0.72% | 0.99992 | 3.11 |
| **3-Layer GraphSAGE** | Contact graph $G=(V,E)$ | **0.158** | **0.217** | 1.91% | **0.99999** | **2.89** |

![Model Parity Comparison](Results/task_1_3_rf_vs_gnn_evaluation.png)

### 2. Feature-Circularity & Blind Tomographic Ablation

| Observability Tier | Uses `metadata.csv`? | Pairwise $(d, \delta, \bar{R})$ Source | MAE ($\text{vx}^2$) ↓ | RMSE ($\text{vx}^2$) ↓ | $R^2$ ↑ |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Tier 1:** Node-Only Graph/Tabular | No | Omitted (5 node features only) | 44.680 | 54.443 | 0.43871 |
| **Tier 2:** Blind Watershed Geometry | No | Watershed inertia $L_{\text{maj}}/2$ & $\hat{c}^{\text{ws}}$ | 3.354 | 4.673 | 0.99586 |
| **Tier 3:** 4-Block 3D CNN | No | None (raw $48^3$ voxel patches only) | **2.434** | **3.172** | **0.99788** |
| **Tier 4a:** Oracle Random Forest | Yes | Exact sphere radii & centroids | 0.409 | 0.634 | 0.99992 |
| **Tier 4b:** Oracle 3-Layer GraphSAGE | Yes | Exact sphere radii & centroids | **0.158** | **0.217** | **0.99999** |

### 3. Scalability, Particle Aggregation & Non-Spherical Generalization

* **Scalability ($N=2,000$ particles):** Post-segmentation GPU inference takes **7.74 ms** for 3-Layer GraphSAGE vs. **35,627.28 ms** for Marching-Cubes (**4,604× speedup**; shared upstream 3D EDT watershed takes ~1.42 s per $256^3$ phantom).
* **Per-Particle Total Contact Area ($n=6,879$ active test grains):** GraphSAGE reaches $R^2 = 1.00000$ ($\text{MAE} = 0.259\ \text{vx}^2$, $\text{MAPE} = 0.18\%$); blind 3D CNN reaches $R^2 = 0.99928$ ($\text{MAE} = 3.567\ \text{vx}^2$, $\text{MAPE} = 6.25\%$).
* **Non-Spherical Superellipsoids (Aspect ratios $0.82\text{–}1.22$, $e \in [0.75, 1.35]$):** GraphSAGE leads zero-shot transfer ($R^2 = 0.9181$, $\text{MAE} = 14.50\ \text{vx}^2$), while 15-epoch domain-adapted **3D CNN** achieves $R^2 = 0.9979$ ($\text{MAE} = 2.50\ \text{vx}^2$) by directly resolving local neck orientation.

![Classical Meshing vs AI Scalability](Results/task_2_1_and_2_2_mesh_and_scalability.png)

---

## Repository Structure

```text
3d-granular-contact-area/
├── Code/
│   ├── Data_generator.ipynb              # 256^3 RSA sphere packing (alpha=1.10) & 3D EDT watershed
│   ├── data_correction.ipynb             # Watershed label validation & alignment checks
│   ├── fix_existing_dataset_inplace.py   # O(N) centroid lookup remapping for existing datasets
│   ├── 3D_CNN_Training.ipynb             # 4-block 3D CNN training & evaluation on 48^3 patches
│   └── GNN_RF.ipynb                      # GraphSAGE, Random Forest, Hybrid fusion, & ablations
└── Results/
    ├── cnn_best_weights.pth              # Trained 4-block 3D CNN checkpoint
    ├── gnn_best_weights.pth              # Trained 3-layer GraphSAGE checkpoint
    ├── hybrid_gnn_cnn_best_weights.pth   # Trained Hybrid GNN + 3D CNN checkpoint
    ├── *.csv                             # Training histories, benchmark tables, & test predictions
    └── *.png                             # Publication evaluation figures
```

---

## Dataset & Large Model Artifacts (External Archive)

The raw 3D volumetric splits (`Train`: 36.3 GB, `Val`: 7.66 GB, `Test`: 7.91 GB; 175 / 37 / 38 specimen-level split with random seed `42`), precomputed CNN embeddings (`cnn_all_phantoms_embeddings.pt`), and the 249 MB Random Forest model (`rf_baseline_model.joblib`) exceed GitHub's file size limits and are hosted externally:

* **Full Dataset & Large Artifacts:** [Download from Google Drive](https://drive.google.com/drive/folders/1q9pEa1c4mTe9qLUHaOAdLpRl4GzjBjo0?usp=sharing)

Alternatively, you can regenerate the synthetic $256^3$ phantoms locally by running `Code/Data_generator.ipynb`.

---

## Dependencies

Core Python packages used across the notebooks:
`numpy`, `scipy`, `pandas`, `scikit-image`, `scikit-learn`, `matplotlib`, `torch`, `torch-geometric`, `tqdm`

---

## Acknowledgments

Conducted under the supervision of **Prof. Mayank Goswami** (IIT Roorkee). Technical guidance on synthetic 3D tomographic granular data generation by **Mr. Ankit Singh Bhadauriya**.

## Citation

```bibtex
@misc{pathan2026granular3d,
  title         = {AI-Based Interfacial Contact Area Prediction in 3D Granular Media: Benchmarking Volumetric CNN, GNN, and Classical Surface Meshing},
  author        = {Pathan, Mohammad Sadique and Goswami, Mayank},
  year          = {2026},
  month         = nov,
  publisher     = {Research Square},
  doi           = {10.21203/rs.3.rs-11710298/v1},
  url           = {[https://doi.org/10.21203/rs.3.rs-11710298/v1](https://doi.org/10.21203/rs.3.rs-11710298/v1)},
  note          = {Preprint}
}
```
