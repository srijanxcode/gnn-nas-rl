"""
Dynamic GNN Builder
Constructs GNN models from architecture specifications
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, GINConv,
    global_mean_pool, global_max_pool, global_add_pool,
)
from typing import Dict, Any
from src.search_space import SearchSpace


class DynamicGNN(nn.Module):
    """Dynamically built GNN based on architecture specification"""
    
    def __init__(self, arch_config: Dict[str, Any], 
                 input_dim: int, output_dim: int, task_type: str = 'graph'):
        super().__init__()
        
        self.arch_config = arch_config
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task_type = task_type
        
        self.num_layers = arch_config['num_layers']
        self.hidden_dim = arch_config['hidden_dim']
        self.dropout = arch_config['dropout']
        self.skip_connection = arch_config['skip_connection']
        self.batch_norm = arch_config['batch_norm']
        self.activation = arch_config['activation']
        
        # Build layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if self.batch_norm else None
        
        current_dim = input_dim
        for i in range(self.num_layers):
            out_dim = self.hidden_dim
            layer_type = arch_config['layer_types'][i]
            
            conv = self._create_conv_layer(layer_type, current_dim, out_dim)
            self.convs.append(conv)
            
            # Handle GAT output dimension
            if layer_type == 'GAT':
                current_dim = out_dim * arch_config['attention_heads']
            else:
                current_dim = out_dim
            
            if self.batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(current_dim))
        
        # Pooling
        self.pooling = self._get_pooling_fn(arch_config['pooling'])
        
        # Output layers
        self.fc1 = nn.Linear(current_dim, current_dim // 2)
        self.fc2 = nn.Linear(current_dim // 2, output_dim)
    
    def _create_conv_layer(self, layer_type: str, in_dim: int, out_dim: int):
        """Create a GNN convolutional layer"""
        aggregation = self.arch_config['aggregation']
        
        if layer_type == 'GCN':
            return GCNConv(in_dim, out_dim)
        elif layer_type == 'GAT':
            heads = self.arch_config['attention_heads']
            return GATConv(in_dim, out_dim, heads=heads, concat=True)
        elif layer_type == 'GraphSAGE':
            return SAGEConv(in_dim, out_dim, aggr=aggregation)
        elif layer_type == 'GIN':
            nn_module = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim)
            )
            return GINConv(nn_module)
        else:
            raise ValueError(f"Unknown layer type: {layer_type}")
    
    def _get_pooling_fn(self, pooling_type: str):
        """Get pooling function"""
        if pooling_type == 'global_mean':
            return global_mean_pool
        elif pooling_type == 'global_max':
            return global_max_pool
        elif pooling_type == 'global_add':
            return global_add_pool
        else:
            return global_mean_pool
    
    def _get_activation(self):
        """Get activation function"""
        if self.activation == 'relu':
            return F.relu
        elif self.activation == 'elu':
            return F.elu
        elif self.activation == 'leaky_relu':
            return F.leaky_relu
        else:
            return F.relu
    
    def forward(self, x, edge_index, batch=None):
        """Forward pass"""
        act = self._get_activation()
        
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            
            if self.batch_norm:
                x = self.batch_norms[i](x)
            
            x = act(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Pooling for graph-level tasks
        if self.task_type == 'graph':
            x = self.pooling(x, batch)
        
        # Output
        x = self.fc1(x)
        x = act(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        
        return x
    
    def count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GNNBuilder:
    """Factory for building GNN models"""
    
    @staticmethod
    def build(arch_config: Dict[str, Any], input_dim: int, 
              output_dim: int, task_type: str = 'graph') -> DynamicGNN:
        """Build a GNN model from architecture config"""
        return DynamicGNN(arch_config, input_dim, output_dim, task_type)


if __name__ == "__main__":
    from src.search_space import sample_random_architecture
    
    arch = sample_random_architecture()
    model = GNNBuilder.build(arch, input_dim=32, output_dim=10)
    print(f"Model parameters: {model.count_parameters():,}")