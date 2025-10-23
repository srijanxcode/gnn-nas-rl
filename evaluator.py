"""
Architecture Evaluator
Trains and evaluates GNN architectures
"""

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from src.gnn_builder import GNNBuilder
from typing import Dict, Any
import time
import numpy as np


class Evaluator:
    """Evaluates GNN architectures on given dataset"""
    
    def __init__(self, train_dataset, val_dataset, test_dataset,
                 input_dim, output_dim, task_type='graph',
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 epochs=10, batch_size=32, patience=3):
        
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task_type = task_type
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        
        # Create dataloaders
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size)
        
        print(f"Evaluator initialized on device: {device}")
        print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    def evaluate(self, arch_config: Dict[str, Any], verbose=False) -> float:
        """
        Evaluate an architecture
        Returns validation accuracy
        """
        if verbose:
            print(f"\nEvaluating architecture: {arch_config['layer_types']}")
        
        try:
            # Build model
            model = GNNBuilder.build(
                arch_config, 
                self.input_dim, 
                self.output_dim, 
                self.task_type
            ).to(self.device)
            
            # Train model
            val_acc = self._train_model(model, verbose=verbose)
            
            if verbose:
                print(f"Validation Accuracy: {val_acc:.4f}")
            
            return val_acc
            
        except Exception as e:
            print(f"Error evaluating architecture: {e}")
            return 0.0
    
    def _train_model(self, model, verbose=False):
        """Train a model and return best validation accuracy"""
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Train
            model.train()
            train_loss = 0
            for batch in self.train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index, batch.batch)
                loss = F.cross_entropy(out, batch.y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # Validate
            val_acc = self._evaluate_model(model, self.val_loader)
            
            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}: Val Acc = {val_acc:.4f}")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break
        
        return best_val_acc
    
    def _evaluate_model(self, model, loader):
        """Evaluate model on a dataloader"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                out = model(batch.x, batch.edge_index, batch.batch)
                pred = out.argmax(dim=1)
                correct += (pred == batch.y).sum().item()
                total += batch.y.size(0)
        
        return correct / total if total > 0 else 0.0
    
    def test_architecture(self, arch_config: Dict[str, Any]) -> Dict[str, float]:
        """Fully train and test an architecture"""
        print("\n" + "="*60)
        print("Testing Architecture")
        print("="*60)
        
        model = GNNBuilder.build(
            arch_config, 
            self.input_dim, 
            self.output_dim, 
            self.task_type
        ).to(self.device)
        
        print(f"Parameters: {model.count_parameters():,}")
        
        # Train
        val_acc = self._train_model(model, verbose=True)
        
        # Test
        test_acc = self._evaluate_model(model, self.test_loader)
        
        results = {
            'val_accuracy': val_acc,
            'test_accuracy': test_acc,
            'parameters': model.count_parameters()
        }
        
        print(f"\nFinal Results:")
        print(f"  Validation Accuracy: {val_acc:.4f}")
        print(f"  Test Accuracy: {test_acc:.4f}")
        print("="*60)
        
        return results


if __name__ == "__main__":
    print("Evaluator module")
    print("Use with datasets to evaluate GNN architectures")