"""
GNN Architecture Search Space
Defines the components that the RL agent can choose from
"""

from typing import Dict, List, Any
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, GINConv, 
    global_mean_pool, global_max_pool, global_add_pool,
    TopKPooling, SAGPooling
)

@dataclass
class SearchSpace:
    """Defines the architecture search space for GNNs"""
    
    # Layer types
    LAYER_TYPES = [
        'GCN',      # Graph Convolutional Network
        'GAT',      # Graph Attention Network
        'GraphSAGE', # GraphSAGE
        'GIN',      # Graph Isomorphism Network
    ]
    
    # Aggregation functions
    AGGREGATIONS = [
        'mean',
        'max',
        'add',
    ]
    
    # Pooling strategies
    POOLING = [
        'global_mean',
        'global_max',
        'global_add',
    ]
    
    # Activation functions
    ACTIVATIONS = [
        'relu',
        'elu',
        'leaky_relu',
    ]
    
    # Number of layers options
    NUM_LAYERS = [2, 3, 4]
    
    # Hidden dimensions
    HIDDEN_DIMS = [64, 128, 256]
    
    # Attention heads (for GAT)
    ATTENTION_HEADS = [1, 2, 4]
    
    # Dropout rates
    DROPOUT_RATES = [0.0, 0.1, 0.3, 0.5]
    
    # Skip connections
    SKIP_CONNECTIONS = [True, False]
    
    # Batch normalization
    BATCH_NORM = [True, False]
    
    @classmethod
    def get_search_space_size(cls) -> int:
        """Calculate total search space size"""
        size = (
            len(cls.NUM_LAYERS) *
            len(cls.HIDDEN_DIMS) *
            (len(cls.LAYER_TYPES) ** max(cls.NUM_LAYERS)) *
            len(cls.AGGREGATIONS) *
            len(cls.POOLING) *
            len(cls.ACTIVATIONS) *
            len(cls.DROPOUT_RATES) *
            2 * 2  # skip_connections * batch_norm
        )
        return size


def sample_random_architecture() -> Dict[str, Any]:
    """Sample a random architecture from search space"""
    import random
    
    num_layers = random.choice(SearchSpace.NUM_LAYERS)
    
    arch = {
        'num_layers': num_layers,
        'hidden_dim': random.choice(SearchSpace.HIDDEN_DIMS),
        'layer_types': [random.choice(SearchSpace.LAYER_TYPES) for _ in range(num_layers)],
        'aggregation': random.choice(SearchSpace.AGGREGATIONS),
        'pooling': random.choice(SearchSpace.POOLING),
        'activation': random.choice(SearchSpace.ACTIVATIONS),
        'dropout': random.choice(SearchSpace.DROPOUT_RATES),
        'skip_connection': random.choice(SearchSpace.SKIP_CONNECTIONS),
        'batch_norm': random.choice(SearchSpace.BATCH_NORM),
        'attention_heads': random.choice(SearchSpace.ATTENTION_HEADS)
    }
    
    return arch


if __name__ == "__main__":
    print(f"Search space size: {SearchSpace.get_search_space_size():,}")
    
    arch = sample_random_architecture()
    print(f"\nSample architecture: {arch}")