"""
RL Controller for GNN Architecture Search
"""

import torch
import numpy as np
from typing import Dict, Any, Tuple
import gymnasium as gym  # FIXED: was 'gymn'
from gymnasium import spaces  # FIXED: was 'gym'
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import json
import os


class ArchitectureSearchEnv(gym.Env):
    """Gym environment for architecture search"""
    
    def __init__(self, evaluator, search_space, max_steps=100):
        super().__init__()
        
        self.evaluator = evaluator
        self.search_space = search_space
        self.max_steps = max_steps
        
        # Action space: discrete choice for each component
        self.action_space = spaces.MultiDiscrete([
            len(search_space.NUM_LAYERS),      # num_layers
            len(search_space.HIDDEN_DIMS),     # hidden_dim
            len(search_space.LAYER_TYPES),     # layer_type_0
            len(search_space.LAYER_TYPES),     # layer_type_1
            len(search_space.LAYER_TYPES),     # layer_type_2
            len(search_space.LAYER_TYPES),     # layer_type_3
            len(search_space.AGGREGATIONS),    # aggregation
            len(search_space.POOLING),         # pooling
            len(search_space.ACTIVATIONS),     # activation
            len(search_space.DROPOUT_RATES),   # dropout
            2,                                  # skip_connection
            2,                                  # batch_norm
            len(search_space.ATTENTION_HEADS), # attention_heads
        ])
        
        # Observation space: performance history
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(10,), dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed=None, options=None):  # FIXED: added seed and options parameters
        """Reset environment"""
        super().reset(seed=seed)
        self.current_step = 0
        self.best_accuracy = 0.0
        self.recent_accuracies = []
        return self._get_observation(), {}  # FIXED: return tuple with info dict
    
    def _get_observation(self):
        """Get current state observation"""
        obs = np.zeros(10, dtype=np.float32)
        obs[0] = self.best_accuracy
        obs[1] = self.current_step / self.max_steps
        
        if len(self.recent_accuracies) > 0:
            obs[2] = np.mean(self.recent_accuracies[-5:])
            obs[3] = np.std(self.recent_accuracies[-5:])
        
        return obs
    
    def step(self, action):
        """Take a step in the environment"""
        # Convert action to architecture
        arch_config = self._action_to_architecture(action)
        
        # Evaluate architecture
        accuracy = self.evaluator.evaluate(arch_config)
        
        # Calculate reward
        reward = self._calculate_reward(accuracy)
        
        # Update state
        self.current_step += 1
        self.recent_accuracies.append(accuracy)
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
        
        # Check if done
        terminated = self.current_step >= self.max_steps  # FIXED: renamed from 'done'
        truncated = False  # FIXED: added truncated
        
        obs = self._get_observation()
        info = {
            'accuracy': accuracy,
            'best_accuracy': self.best_accuracy,
            'architecture': arch_config
        }
        
        return obs, reward, terminated, truncated, info  # FIXED: return 5 values
    
    def _action_to_architecture(self, action) -> Dict[str, Any]:
        """Convert action indices to architecture config"""
        num_layers = self.search_space.NUM_LAYERS[action[0]]
        
        arch = {
            'num_layers': num_layers,
            'hidden_dim': self.search_space.HIDDEN_DIMS[action[1]],
            'layer_types': [
                self.search_space.LAYER_TYPES[action[2 + i]] 
                for i in range(num_layers)
            ],
            'aggregation': self.search_space.AGGREGATIONS[action[6]],
            'pooling': self.search_space.POOLING[action[7]],
            'activation': self.search_space.ACTIVATIONS[action[8]],
            'dropout': self.search_space.DROPOUT_RATES[action[9]],
            'skip_connection': bool(action[10]),
            'batch_norm': bool(action[11]),
            'attention_heads': self.search_space.ATTENTION_HEADS[action[12]]
        }
        
        return arch
    
    def _calculate_reward(self, accuracy: float) -> float:
        """Calculate reward based on accuracy"""
        # Base reward is accuracy
        reward = accuracy
        
        # Bonus for improvement
        if accuracy > self.best_accuracy:
            reward += 0.1 * (accuracy - self.best_accuracy)
        
        return reward


class RLController:
    """RL Controller for architecture search"""
    
    def __init__(self, evaluator, search_space, save_dir='experiments/rl_models'):
        self.evaluator = evaluator
        self.search_space = search_space
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Create environment
        self.env = ArchitectureSearchEnv(evaluator, search_space)
        
        # Create RL agent (PPO)
        self.agent = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            verbose=1,
            tensorboard_log=f"{save_dir}/tensorboard/"
        )
        
        self.training_history = []
    
    def train(self, total_timesteps=10000):
        """Train the RL controller"""
        print(f"Training RL controller for {total_timesteps} steps...")
        print("Please wait - this will take several minutes...")
        print(f"Progress will be shown every ~2000 steps\n")
        
        callback = TrainingCallback(self)
        self.agent.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True  # ADDED: Show progress bar
        )
        
        print("\n✓ Training completed!")
        self.save(f"{self.save_dir}/final_model")
    
    def search(self, num_architectures=10):
        """Search for architectures using trained controller"""
        print(f"\nSearching for top {num_architectures} architectures...")
        architectures = []
        
        for i in range(num_architectures):
            obs, info = self.env.reset()  # FIXED: unpack tuple
            done = False
            
            while not done:
                action, _ = self.agent.predict(obs, deterministic=False)
                obs, reward, terminated, truncated, info = self.env.step(action)  # FIXED: unpack 5 values
                done = terminated or truncated
                
                if done:
                    architectures.append({
                        'architecture': info['architecture'],
                        'accuracy': info['accuracy']
                    })
                    print(f"  [{i+1}/{num_architectures}] Accuracy = {info['accuracy']:.4f}")
        
        # Sort by accuracy
        architectures.sort(key=lambda x: x['accuracy'], reverse=True)
        print(f"\n✓ Search complete! Best accuracy: {architectures[0]['accuracy']:.4f}")
        return architectures
    
    def save(self, path):
        """Save the RL controller"""
        self.agent.save(path)
        print(f"✓ Model saved to {path}")
    
    def load(self, path):
        """Load the RL controller"""
        self.agent = PPO.load(path, env=self.env)
        print(f"✓ Model loaded from {path}")


class TrainingCallback(BaseCallback):
    """Callback to track training progress"""
    
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
    
    def _on_step(self):
        # Log info every 100 steps
        if self.n_calls % 100 == 0:
            info = self.locals.get('infos', [{}])[0]
            if 'accuracy' in info:
                self.controller.training_history.append({
                    'step': self.n_calls,
                    'accuracy': info['accuracy'],
                    'best_accuracy': info.get('best_accuracy', 0)
                })
                
                # Print progress occasionally
                if self.n_calls % 500 == 0:
                    print(f"Step {self.n_calls}: Best accuracy so far = {info.get('best_accuracy', 0):.4f}")
        return True


if __name__ == "__main__":
    print("RL Controller module")
    print("Use with evaluator to search for GNN architectures")