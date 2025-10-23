"""
Utility functions for GNN-NAS
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from typing import Dict, Any, List
import networkx as nx
from torch_geometric.utils import to_networkx


def save_architecture(arch_config: Dict[str, Any], filepath: str):
    """Save architecture configuration to JSON"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(arch_config, f, indent=2)
    print(f"Architecture saved to {filepath}")


def load_architecture(filepath: str) -> Dict[str, Any]:
    """Load architecture configuration from JSON"""
    with open(filepath, 'r') as f:
        arch_config = json.load(f)
    return arch_config


def plot_training_history(history: List[Dict], save_path: str = None):
    """Plot training history"""
    steps = [h['step'] for h in history]
    accuracies = [h['accuracy'] for h in history]
    best_accs = [h['best_accuracy'] for h in history]
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, accuracies, label='Accuracy', alpha=0.6)
    plt.plot(steps, best_accs, label='Best Accuracy', linewidth=2)
    plt.xlabel('Training Steps')
    plt.ylabel('Accuracy')
    plt.title('Architecture Search Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def plot_architecture_comparison(architectures: List[Dict], save_path: str = None):
    """Plot comparison of discovered architectures"""
    names = [f"Arch {i+1}" for i in range(len(architectures))]
    accuracies = [a['accuracy'] for a in architectures]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(names, accuracies, color='skyblue', edgecolor='navy')
    
    # Color best architecture differently
    bars[0].set_color('gold')
    bars[0].set_edgecolor('orange')
    
    plt.xlabel('Architecture')
    plt.ylabel('Accuracy')
    plt.title('Top Discovered Architectures')
    plt.ylim(0, 1)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}',
                ha='center', va='bottom')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def visualize_graph(data, title="Graph Visualization", save_path=None):
    """Visualize a graph from PyG Data object"""
    G = to_networkx(data, to_undirected=True)
    
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=300, alpha=0.8)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, alpha=0.5, width=1.5)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=8)
    
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Graph visualization saved to {save_path}")
    else:
        plt.show()


def create_experiment_summary(results: Dict[str, Any], save_path: str):
    """Create experiment summary report"""
    summary = []
    summary.append("="*70)
    summary.append("GNN-NAS EXPERIMENT SUMMARY")
    summary.append("="*70)
    summary.append("")
    
    # Best architecture
    summary.append("BEST ARCHITECTURE FOUND:")
    summary.append("-"*70)
    best_arch = results.get('best_architecture', {})
    for key, value in best_arch.items():
        summary.append(f"  {key}: {value}")
    summary.append("")
    
    # Performance metrics
    summary.append("PERFORMANCE METRICS:")
    summary.append("-"*70)
    metrics = results.get('metrics', {})
    for key, value in metrics.items():
        if isinstance(value, float):
            summary.append(f"  {key}: {value:.4f}")
        else:
            summary.append(f"  {key}: {value}")
    summary.append("")
    
    # Search statistics
    summary.append("SEARCH STATISTICS:")
    summary.append("-"*70)
    stats = results.get('search_stats', {})
    for key, value in stats.items():
        summary.append(f"  {key}: {value}")
    summary.append("")
    
    summary.append("="*70)
    
    # Save to file
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        f.write('\n'.join(summary))
    
    print(f"Experiment summary saved to {save_path}")
    
    # Also print to console
    print('\n'.join(summary))


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    # Make PyTorch deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")


def count_dataset_statistics(dataset):
    """Compute statistics about a dataset"""
    num_graphs = len(dataset)
    num_nodes = [data.x.size(0) for data in dataset]
    num_edges = [data.edge_index.size(1) for data in dataset]
    num_features = dataset[0].x.size(1)
    num_classes = len(set([data.y.item() for data in dataset]))
    
    stats = {
        'num_graphs': num_graphs,
        'num_features': num_features,
        'num_classes': num_classes,
        'avg_nodes': np.mean(num_nodes),
        'avg_edges': np.mean(num_edges),
        'min_nodes': np.min(num_nodes),
        'max_nodes': np.max(num_nodes),
        'min_edges': np.min(num_edges),
        'max_edges': np.max(num_edges)
    }
    
    return stats


def print_dataset_info(dataset, name="Dataset"):
    """Print dataset information"""
    stats = count_dataset_statistics(dataset)
    
    print(f"\n{name} Statistics:")
    print("-" * 50)
    print(f"Number of graphs: {stats['num_graphs']}")
    print(f"Number of features: {stats['num_features']}")
    print(f"Number of classes: {stats['num_classes']}")
    print(f"Average nodes per graph: {stats['avg_nodes']:.1f}")
    print(f"Average edges per graph: {stats['avg_edges']:.1f}")
    print(f"Node range: [{stats['min_nodes']}, {stats['max_nodes']}]")
    print(f"Edge range: [{stats['min_edges']}, {stats['max_edges']}]")
    print("-" * 50)


if __name__ == "__main__":
    print("Utility functions loaded")