"""
PPO for Pendulum Control - Experiment Script
This code uses Stable Baselines3 (SB3) library for reinforcement learning.
https://github.com/DLR-RM/stable-baselines3

Usage:
    python ppo_pendulum.py                    # Run with default gamma=0.9
    python ppo_pendulum.py --gamma 0.99       # Run with gamma=0.99
    python ppo_pendulum.py --compare          # Compare different gamma values
"""

import os
import argparse
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.results_plotter import load_results, ts2xy


def train_ppo(gamma=0.9, clip_range=0.2, gae_lambda=0.95, learning_rate=0.001, 
              total_timesteps=120000, log_dir=None):
    """
    Train PPO on Pendulum-v1 environment.
    
    Args:
        gamma: Discount factor (default: 0.9)
        clip_range: PPO clipping range (default: 0.2)
        gae_lambda: GAE lambda for advantage estimation (default: 0.95)
        learning_rate: Learning rate (default: 0.001)
        total_timesteps: Total training timesteps (default: 120000)
        log_dir: Directory to save logs (default: auto-generated)
    
    Returns:
        log_dir: Path to the log directory
    """
    # Create log folder
    if log_dir is None:
        log_dir = f'./logs_gamma{gamma}/'
    os.makedirs(log_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Training PPO with parameters:")
    print(f"  gamma (discount factor): {gamma}")
    print(f"  clip_range: {clip_range}")
    print(f"  gae_lambda: {gae_lambda}")
    print(f"  learning_rate: {learning_rate}")
    print(f"  total_timesteps: {total_timesteps}")
    print(f"  log_dir: {log_dir}")
    print(f"{'='*60}\n")
    
    # Create environment
    env = gym.make('Pendulum-v1')
    env = Monitor(env, log_dir, allow_early_resets=True)
    env = DummyVecEnv([lambda: env])
    
    # Create and train model
    model = PPO("MlpPolicy", env, verbose=1, 
                clip_range=clip_range, 
                gae_lambda=gae_lambda, 
                gamma=gamma, 
                learning_rate=learning_rate)
    
    model.learn(total_timesteps=total_timesteps)
    
    # Close environment
    env.close()
    
    return log_dir


def plot_results(log_folder, title="Learning Curve", save_path=None):
    """
    Plot the learning curve from training results.
    
    Args:
        log_folder: Path to the log folder
        title: Plot title
        save_path: Path to save the figure (optional)
    """
    x, y = ts2xy(load_results(log_folder), "timesteps")
    x = x[len(x) - len(y):]
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y)
    plt.xlabel("Number of Timesteps")
    plt.ylabel("Rewards")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()
    
    # Print statistics
    last_10_pct = int(len(y) * 0.9)
    print(f"\nStatistics for {title}:")
    print(f"  Average reward (last 10%): {np.mean(y[last_10_pct:]):.2f}")
    print(f"  Max reward: {np.max(y):.2f}")
    print(f"  Final reward: {y[-1]:.2f}")


def compare_gamma_values(gamma_values=[0.9, 0.99], **kwargs):
    """
    Train and compare PPO with different gamma values.
    
    Args:
        gamma_values: List of gamma values to compare
        **kwargs: Additional arguments passed to train_ppo
    """
    log_dirs = []
    
    # Train for each gamma value
    for gamma in gamma_values:
        log_dir = f'./logs_gamma{gamma}/'
        if not os.path.exists(log_dir) or not os.listdir(log_dir):
            train_ppo(gamma=gamma, log_dir=log_dir, **kwargs)
        else:
            print(f"Using existing results from {log_dir}")
        log_dirs.append((gamma, log_dir))
    
    # Plot comparison
    fig, axes = plt.subplots(1, len(gamma_values), figsize=(7*len(gamma_values), 5))
    if len(gamma_values) == 1:
        axes = [axes]
    
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    results = []
    
    for i, (gamma, log_dir) in enumerate(log_dirs):
        x, y = ts2xy(load_results(log_dir), "timesteps")
        x = x[len(x) - len(y):]
        
        axes[i].plot(x, y, color=colors[i % len(colors)])
        axes[i].set_xlabel("Number of Timesteps")
        axes[i].set_ylabel("Rewards")
        axes[i].set_title(f"gamma={gamma}")
        axes[i].set_ylim(-2000, 100)
        axes[i].grid(True, alpha=0.3)
        
        last_10_pct = int(len(y) * 0.9)
        avg_reward = np.mean(y[last_10_pct:])
        results.append((gamma, avg_reward))
    
    plt.tight_layout()
    plt.savefig('./gamma_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print comparison summary
    print(f"\n{'='*60}")
    print("Comparison Summary - Average reward in last 10% of training:")
    print(f"{'='*60}")
    for gamma, avg_reward in results:
        print(f"  gamma={gamma}: {avg_reward:.2f}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='PPO for Pendulum Control')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='Discount factor (default: 0.9)')
    parser.add_argument('--clip_range', type=float, default=0.2,
                        help='PPO clipping range (default: 0.2)')
    parser.add_argument('--gae_lambda', type=float, default=0.95,
                        help='GAE lambda (default: 0.95)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--timesteps', type=int, default=120000,
                        help='Total training timesteps (default: 120000)')
    parser.add_argument('--compare', action='store_true',
                        help='Compare gamma=0.9 vs gamma=0.99')
    parser.add_argument('--plot_only', type=str, default=None,
                        help='Only plot results from specified log directory')
    
    args = parser.parse_args()
    
    if args.plot_only:
        plot_results(args.plot_only, title=f"Learning Curve")
    elif args.compare:
        compare_gamma_values([0.9, 0.99], 
                            clip_range=args.clip_range,
                            gae_lambda=args.gae_lambda,
                            learning_rate=args.learning_rate,
                            total_timesteps=args.timesteps)
    else:
        log_dir = train_ppo(gamma=args.gamma,
                           clip_range=args.clip_range,
                           gae_lambda=args.gae_lambda,
                           learning_rate=args.learning_rate,
                           total_timesteps=args.timesteps)
        plot_results(log_dir, title=f"Learning Curve (gamma={args.gamma})")


if __name__ == "__main__":
    main()
