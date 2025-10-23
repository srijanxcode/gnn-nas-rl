"""
Curriculum Learning Manager
Gradually increases task difficulty during architecture search
"""

import numpy as np
from typing import List, Dict, Any
from torch_geometric.datasets import TUDataset
import torch


class CurriculumManager:
    """Manages curriculum learning for architecture search"""
    
    def __init__(self, difficulty_levels=5):
        """
        Args:
            difficulty_levels: Number of curriculum stages
        """
        self.difficulty_levels = difficulty_levels
        self.current_level = 0
        self.performance_history = []
        
        # Thresholds for advancing to next level
        self.advancement_threshold = 0.7  # 70% accuracy to advance
        self.consecutive_successes_needed = 3
        self.consecutive_successes = 0
    
    def get_current_difficulty(self) -> int:
        """Get current difficulty level"""
        return self.current_level
    
    def get_subset_ratio(self) -> float:
        """Get data subset ratio based on current level"""
        # Start with small graphs, gradually increase
        ratios = [0.2, 0.4, 0.6, 0.8, 1.0]
        return ratios[min(self.current_level, len(ratios) - 1)]
    
    def get_graph_complexity_filter(self) -> Dict[str, int]:
        """Get graph complexity constraints for current level"""
        if self.current_level == 0:
            return {'max_nodes': 20, 'max_edges': 50}
        elif self.current_level == 1:
            return {'max_nodes': 50, 'max_edges': 150}
        elif self.current_level == 2:
            return {'max_nodes': 100, 'max_edges': 300}
        elif self.current_level == 3:
            return {'max_nodes': 200, 'max_edges': 600}
        else:
            return {'max_nodes': float('inf'), 'max_edges': float('inf')}
    
    def update(self, accuracy: float) -> bool:
        """
        Update curriculum based on performance
        
        Args:
            accuracy: Current architecture performance
            
        Returns:
            True if level was advanced
        """
        self.performance_history.append(accuracy)
        
        # Check if should advance
        if accuracy >= self.advancement_threshold:
            self.consecutive_successes += 1
        else:
            self.consecutive_successes = 0
        
        # Advance level if enough successes
        if self.consecutive_successes >= self.consecutive_successes_needed:
            if self.current_level < self.difficulty_levels - 1:
                self.current_level += 1
                self.consecutive_successes = 0
                print(f"\n🎓 Advanced to curriculum level {self.current_level + 1}!")
                return True
        
        return False
    
    def filter_dataset_by_complexity(self, dataset):
        """Filter dataset based on current complexity level"""
        complexity = self.get_graph_complexity_filter()
        max_nodes = complexity['max_nodes']
        max_edges = complexity['max_edges']
        
        filtered_indices = []
        for i, data in enumerate(dataset):
            num_nodes = data.x.size(0)
            num_edges = data.edge_index.size(1)
            
            if num_nodes <= max_nodes and num_edges <= max_edges:
                filtered_indices.append(i)
        
        # Return subset
        return dataset[filtered_indices] if filtered_indices else dataset
    
    def get_training_epochs(self) -> int:
        """Get number of training epochs based on level"""
        # Fewer epochs for early levels (faster feedback)
        epochs_per_level = [20, 30, 40, 50, 50]
        return epochs_per_level[min(self.current_level, len(epochs_per_level) - 1)]
    
    def get_status(self) -> str:
        """Get curriculum status string"""
        status = f"Curriculum Level: {self.current_level + 1}/{self.difficulty_levels}\n"
        status += f"Subset Ratio: {self.get_subset_ratio():.1%}\n"
        status += f"Consecutive Successes: {self.consecutive_successes}/{self.consecutive_successes_needed}\n"
        
        if len(self.performance_history) > 0:
            recent_avg = np.mean(self.performance_history[-5:])
            status += f"Recent Avg Accuracy: {recent_avg:.4f}"
        
        return status


class GraphComplexityAnalyzer:
    """Analyzes and categorizes graph complexity"""
    
    @staticmethod
    def compute_complexity_score(data) -> float:
        """
        Compute complexity score for a graph
        
        Args:
            data: PyG Data object
            
        Returns:
            Complexity score (0-1, higher = more complex)
        """
        num_nodes = data.x.size(0)
        num_edges = data.edge_index.size(1)
        
        # Normalize by typical graph sizes
        node_score = min(num_nodes / 200, 1.0)
        edge_score = min(num_edges / 600, 1.0)
        
        # Average density
        max_edges = num_nodes * (num_nodes - 1)
        density = num_edges / max_edges if max_edges > 0 else 0
        
        # Combine metrics
        complexity = 0.4 * node_score + 0.4 * edge_score + 0.2 * density
        
        return complexity
    
    @staticmethod
    def categorize_graphs(dataset, num_bins=5) -> Dict[int, List[int]]:
        """
        Categorize graphs by complexity
        
        Returns:
            Dictionary mapping complexity bin to list of indices
        """
        complexities = []
        for i, data in enumerate(dataset):
            score = GraphComplexityAnalyzer.compute_complexity_score(data)
            complexities.append((i, score))
        
        # Sort by complexity
        complexities.sort(key=lambda x: x[1])
        
        # Bin into categories
        bins = {i: [] for i in range(num_bins)}
        bin_size = len(complexities) // num_bins
        
        for i, (idx, score) in enumerate(complexities):
            bin_idx = min(i // bin_size, num_bins - 1)
            bins[bin_idx].append(idx)
        
        return bins


if __name__ == "__main__":
    # Test curriculum manager
    curriculum = CurriculumManager(difficulty_levels=5)
    
    print("Initial Status:")
    print(curriculum.get_status())
    
    # Simulate progression
    print("\nSimulating learning progression:")
    for i in range(15):
        accuracy = 0.6 + (i * 0.02) + np.random.rand() * 0.1
        advanced = curriculum.update(accuracy)
        
        print(f"Step {i+1}: Acc={accuracy:.3f}, Level={curriculum.current_level+1}")
        
        if advanced:
            print("  → Advanced to next level!")
    
    print("\nFinal Status:")
    print(curriculum.get_status())