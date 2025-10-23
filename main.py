"""
Main script for GNN-NAS with RL
"""

import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import NormalizeFeatures
import numpy as np
import os

from src.search_space import SearchSpace, sample_random_architecture
from src.gnn_builder import GNNBuilder
from src.evaluator import Evaluator
from src.rl_controller import RLController
from src.curriculum import CurriculumManager
from src.utils import (
    set_seed, print_dataset_info, save_architecture,
    plot_training_history, plot_architecture_comparison,
    create_experiment_summary
)


def load_dataset(dataset_name='MUTAG'):
    """Load and prepare dataset"""
    print(f"\nLoading {dataset_name} dataset...")
    
    # Load dataset
    dataset = TUDataset(
        root=f'data/{dataset_name}',
        name=dataset_name,
        transform=NormalizeFeatures()
    )
    
    print_dataset_info(dataset, dataset_name)
    
    # Split dataset
    torch.manual_seed(42)
    dataset = dataset.shuffle()
    
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    
    train_dataset = dataset[:train_size]
    val_dataset = dataset[train_size:train_size + val_size]
    test_dataset = dataset[train_size + val_size:]
    
    print(f"\nSplit: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset, dataset


def baseline_random_search(evaluator, search_space, num_samples=20):
    """Baseline: Random architecture search"""
    print("\n" + "="*70)
    print("BASELINE: Random Architecture Search")
    print("="*70)
    
    best_arch = None
    best_acc = 0.0
    all_results = []
    
    for i in range(num_samples):
        print(f"\n[{i+1}/{num_samples}] Testing random architecture...")
        
        arch = sample_random_architecture()
        acc = evaluator.evaluate(arch, verbose=True)
        
        all_results.append({'architecture': arch, 'accuracy': acc})
        
        if acc > best_acc:
            best_acc = acc
            best_arch = arch
            print(f"✓ New best accuracy: {best_acc:.4f}")
    
    print("\n" + "="*70)
    print(f"Best Random Search Accuracy: {best_acc:.4f}")
    print("="*70)
    
    return best_arch, best_acc, all_results


def rl_architecture_search(evaluator, search_space, total_steps=5000):
    """RL-based architecture search"""
    print("\n" + "="*70)
    print("RL-BASED Architecture Search")
    print("="*70)
    
    # Create RL controller
    controller = RLController(
        evaluator=evaluator,
        search_space=search_space,
        save_dir='experiments/rl_models'
    )
    
    # Train RL agent
    controller.train(total_timesteps=total_steps)
    
    # Search for best architectures
    print("\nSearching for top architectures...")
    top_architectures = controller.search(num_architectures=10)
    
    best_arch = top_architectures[0]['architecture']
    best_acc = top_architectures[0]['accuracy']
    
    print("\n" + "="*70)
    print(f"Best RL Search Accuracy: {best_acc:.4f}")
    print("="*70)
    
    return best_arch, best_acc, top_architectures, controller


def main():
    """Main execution function"""
    # Set random seed
    set_seed(42)
    
    # Configuration
    DATASET_NAME = 'MUTAG'  # Options: MUTAG, PROTEINS, ENZYMES, etc.
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*70)
    print("GNN NEURAL ARCHITECTURE SEARCH WITH REINFORCEMENT LEARNING")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Dataset: {DATASET_NAME}")
    
    # Load dataset
    train_dataset, val_dataset, test_dataset, full_dataset = load_dataset(DATASET_NAME)
    
    # Get dataset properties
    input_dim = full_dataset.num_features
    output_dim = full_dataset.num_classes
    
    print(f"\nInput dimension: {input_dim}")
    print(f"Output dimension: {output_dim}")
    
    # Create evaluator - OPTIMIZED FOR SPEED
    evaluator = Evaluator(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        input_dim=input_dim,
        output_dim=output_dim,
        task_type='graph',
        device=DEVICE,
        epochs=30,        # REDUCED from 50 to 30 for speed
        batch_size=32,
        patience=8        # REDUCED from 10 to 8 for speed
    )
    
    # Initialize search space
    search_space = SearchSpace()
    print(f"\nSearch space size: {search_space.get_search_space_size():,}")
    
    # Experiment 1: Random Search Baseline
    print("\n" + "#"*70)
    print("# EXPERIMENT 1: Random Search Baseline")
    print("#"*70)
    
    baseline_arch, baseline_acc, baseline_results = baseline_random_search(
        evaluator, search_space, num_samples=5  # REDUCED from 10 to 5 for speed
    )
    
    # Experiment 2: RL-Based Search
    print("\n" + "#"*70)
    print("# EXPERIMENT 2: RL-Based Architecture Search")
    print("#"*70)
    
    rl_arch, rl_acc, rl_results, controller = rl_architecture_search(
        evaluator, search_space, total_steps=50  # REDUCED from 100 to 50 for speed
    )
    
    # Compare results
    print("\n" + "="*70)
    print("FINAL COMPARISON")
    print("="*70)
    print(f"Random Search Best Accuracy: {baseline_acc:.4f}")
    print(f"RL Search Best Accuracy: {rl_acc:.4f}")
    improvement = rl_acc - baseline_acc
    improvement_pct = (improvement / baseline_acc * 100) if baseline_acc > 0 else 0
    print(f"Improvement: {improvement:.4f} ({improvement_pct:+.2f}%)")
    
    # Test best architecture on test set
    print("\n" + "="*70)
    print("TESTING BEST ARCHITECTURE ON TEST SET")
    print("="*70)
    
    test_results = evaluator.test_architecture(rl_arch)
    
    print(f"\nBest RL Architecture: {rl_arch}")
    print(f"Test Accuracy: {test_results['test_accuracy']:.4f}")
    print(f"Parameters: {test_results['parameters']:,}")
    
    # Save results
    os.makedirs('experiments/results', exist_ok=True)
    
    save_architecture(rl_arch, 'experiments/results/best_architecture.json')
    save_architecture(baseline_arch, 'experiments/results/baseline_architecture.json')
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    if len(controller.training_history) > 0:
        plot_training_history(
            controller.training_history,
            save_path='experiments/results/training_history.png'
        )
        print("  ✓ Training history saved")
    
    plot_architecture_comparison(
        rl_results[:5],
        save_path='experiments/results/top_architectures.png'
    )
    print("  ✓ Architecture comparison saved")
    
    # Create experiment summary
    summary_results = {
        'best_architecture': rl_arch,
        'metrics': {
            'validation_accuracy': rl_acc,
            'test_accuracy': test_results['test_accuracy'],
            'baseline_accuracy': baseline_acc,
            'improvement': rl_acc - baseline_acc,
            'parameters': test_results['parameters']
        },
        'search_stats': {
            'search_space_size': search_space.get_search_space_size(),
            'rl_training_steps': 50,
            'random_samples': 5,
            'dataset': DATASET_NAME,
            'device': DEVICE
        }
    }
    
    create_experiment_summary(
        summary_results,
        save_path='experiments/results/experiment_summary.txt'
    )
    print("  ✓ Experiment summary saved")
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED!")
    print("Results saved to experiments/results/")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user (Ctrl+C)")
    except Exception as e:
        print(f"\n\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()