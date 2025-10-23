# AutoGNN-NAS-RL 

**Neural Architecture Search (NAS) for Graph Neural Networks using Reinforcement Learning**

---

## 🔥 Project Overview

This project implements a **Reinforcement Learning (RL) based Neural Architecture Search (NAS)** pipeline for designing **Graph Neural Networks (GNNs)** automatically.  

Given a graph dataset (like **MUTAG**, a molecular dataset), the RL controller explores various GNN architectures and finds the one that achieves the **highest classification accuracy** without manual tuning.  

Think of it as an **AI designing AI** — your RL agent acts as a neural architect!

---

## 🧠 Motivation

- Manual GNN design is **time-consuming** and requires expertise.
- RL can **automatically explore** architecture space and optimize performance.
- Graph data is everywhere: molecules, social networks, financial transactions, protein interactions.
- This project is a step toward **Graph AutoML**.

---

## 📊 Dataset

**MUTAG** — A molecular dataset where each graph represents a molecule:

| Property | Value |
|----------|-------|
| # Graphs | 188 |
| # Node Features | 7 |
| # Classes | 2 (mutagenic / non-mutagenic) |
| Avg. Nodes per Graph | 17.9 |
| Avg. Edges per Graph | 39.6 |

**Task:** Graph-level binary classification (predict mutagenicity).

---

## ⚙️ Features

- **Random Search Baseline** – Compare RL-based search against simple random architecture sampling.
- **RL-Based Architecture Search** – Uses **PPO** to optimize GNN architecture.
- **Flexible Search Space** – Supports multiple GNN layers (GCN, GAT, GIN, GraphSAGE) and hyperparameters.
- **Visualization** – Training history, top architectures, and performance comparison.
- **Auto Test** – Evaluate the best architecture on unseen test data.

---

## 🛠️ Tech Stack

- **PyTorch** & **PyTorch Geometric** for GNN implementation
- **Stable-Baselines3 (PPO)** for RL-based NAS
- **NumPy**, **Matplotlib**, **Seaborn** for data processing & visualization
- **Python >= 3.9**
- Optional: **GPU support** via CUDA for faster training

---

## 🚀 How It Works

1. **Load Dataset** – Shuffle and split into train/val/test sets.
2. **Define Search Space** – Set of possible GNN layers and hyperparameters.
3. **Random Search Baseline** – Evaluate a few random architectures.
4. **RL Controller** – 
   - Generate candidate GNN architectures
   - Train briefly
   - Use validation accuracy as reward
   - Improve architecture policy over time
5. **Select Best Architecture** – Evaluate top architectures and save the best.
6. **Test and Visualize** – Compute test accuracy and generate training plots.

---

## 📈 Results (Example)

| Method | Best Accuracy |
|--------|---------------|
| Random Search | 82.14% |
| RL-Based NAS | 89.29% |
| Improvement | +8.7% |

**Best Architecture Found:**
