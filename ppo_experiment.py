"""
PPO Hyperparameter Study: Effect of Discount Factor (Gamma)
=============================================================
Scientific experiment to analyze the impact of the discount factor
on PPO performance for the Pendulum-v1 control task.

Author: Advanced AI Course - Assignment 1
Date: January 2026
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
from scipy.ndimage import uniform_filter1d
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# EXPERIMENT CONFIGURATION
# ============================================================================

# Parameter under study: Discount Factor (Gamma)
PARAMETER_NAME = "gamma"
PARAMETER_VALUES = [0.8, 0.9, 0.95, 0.99]  # Values to test

# Fixed hyperparameters
FIXED_PARAMS = {
    "clip_range": 0.2,
    "gae_lambda": 0.95,
    "learning_rate": 0.001,
}

# Training configuration
TOTAL_TIMESTEPS = 120000
NUM_SEEDS = 15  # Number of runs per configuration for statistical significance

# Output directory
OUTPUT_DIR = "./experiment_results/"


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_single_run(gamma, seed, log_dir, total_timesteps=TOTAL_TIMESTEPS):
    """Train a single PPO run with specified parameters."""
    os.makedirs(log_dir, exist_ok=True)
    
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Create environment
    env = gym.make('Pendulum-v1')
    env = Monitor(env, log_dir, allow_early_resets=True)
    env = DummyVecEnv([lambda: env])
    
    # Create and train model
    model = PPO(
        "MlpPolicy", env, verbose=0,
        clip_range=FIXED_PARAMS["clip_range"],
        gae_lambda=FIXED_PARAMS["gae_lambda"],
        gamma=gamma,
        learning_rate=FIXED_PARAMS["learning_rate"],
        seed=seed
    )
    
    model.learn(total_timesteps=total_timesteps)
    env.close()
    
    return log_dir


def run_experiment(gamma_values=PARAMETER_VALUES, num_seeds=NUM_SEEDS, total_timesteps=TOTAL_TIMESTEPS):
    """Run full experiment with multiple gamma values and seeds."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    results = {}
    total_runs = len(gamma_values) * num_seeds
    current_run = 0
    
    for gamma in gamma_values:
        results[gamma] = []
        for seed in range(num_seeds):
            current_run += 1
            log_dir = f"{OUTPUT_DIR}gamma_{gamma}_seed_{seed}/"
            
            # Skip if already trained
            if os.path.exists(log_dir) and os.listdir(log_dir):
                print(f"[{current_run}/{total_runs}] Using existing: gamma={gamma}, seed={seed}")
            else:
                print(f"[{current_run}/{total_runs}] Training: gamma={gamma}, seed={seed}")
                train_single_run(gamma, seed, log_dir, total_timesteps)
            
            results[gamma].append(log_dir)
    
    return results


def load_all_results(results_dict, total_timesteps=TOTAL_TIMESTEPS):
    """Load training results from all log directories."""
    data = {}
    for gamma, log_dirs in results_dict.items():
        data[gamma] = []
        for log_dir in log_dirs:
            try:
                x, y = ts2xy(load_results(log_dir), "timesteps")
                x = x[len(x) - len(y):]
                data[gamma].append((x, y))
            except Exception as e:
                print(f"Warning: Could not load {log_dir}: {e}")
    return data


# ============================================================================
# FIGURE GENERATION FUNCTIONS
# ============================================================================

def figure1_individual_curves(data, save_path=None):
    """
    Figure 1: Individual Learning Curves for Each Gamma Value
    Shows raw learning curves for each configuration.
    """
    n_gamma = len(data)
    fig, axes = plt.subplots(1, n_gamma, figsize=(4*n_gamma, 4))
    if n_gamma == 1:
        axes = [axes]
    
    colors = plt.cm.viridis(np.linspace(0, 0.8, n_gamma))
    
    for i, (gamma, runs) in enumerate(sorted(data.items())):
        ax = axes[i]
        for j, (x, y) in enumerate(runs):
            ax.plot(x, y, alpha=0.7, label=f'Run {j+1}')
        
        ax.set_xlabel("Timesteps", fontsize=10)
        ax.set_ylabel("Episode Reward", fontsize=10)
        ax.set_title(f"γ = {gamma}", fontsize=12, fontweight='bold')
        ax.set_ylim(-2000, 100)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=8)
    
    fig.suptitle("Figure 1: Individual Learning Curves by Discount Factor (γ)", 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def figure2_mean_with_std(data, save_path=None, total_timesteps=TOTAL_TIMESTEPS):
    """
    Figure 2: Mean Learning Curves with Standard Deviation
    Shows averaged performance with confidence bands.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(data)))
    
    for i, (gamma, runs) in enumerate(sorted(data.items())):
        # Interpolate to common x-axis
        x_common = np.linspace(0, total_timesteps, 500)
        y_interp = []
        
        for x, y in runs:
            if len(x) > 1:
                y_interp.append(np.interp(x_common, x, y))
        
        if y_interp:
            y_interp = np.array(y_interp)
            y_mean = np.mean(y_interp, axis=0)
            y_std = np.std(y_interp, axis=0)
            
            # Smooth for visualization
            y_mean_smooth = uniform_filter1d(y_mean, size=20)
            y_std_smooth = uniform_filter1d(y_std, size=20)
            
            ax.plot(x_common, y_mean_smooth, color=colors[i], 
                   linewidth=2, label=f'γ = {gamma}')
            ax.fill_between(x_common, 
                           y_mean_smooth - y_std_smooth,
                           y_mean_smooth + y_std_smooth,
                           color=colors[i], alpha=0.2)
    
    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Episode Reward", fontsize=12)
    ax.set_title("Figure 2: Mean Learning Curves with Standard Deviation", 
                 fontsize=14, fontweight='bold')
    ax.set_ylim(-2000, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def figure3_convergence_analysis(data, save_path=None, total_timesteps=TOTAL_TIMESTEPS):
    """
    Figure 3: Convergence Speed Analysis
    Compares how quickly each configuration reaches good performance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left plot: Time to reach threshold rewards
    thresholds = [-500, -300, -200, -150]
    results = {gamma: [] for gamma in data.keys()}
    
    for gamma, runs in data.items():
        for x, y in runs:
            y_smooth = uniform_filter1d(y, size=10)
            for thresh in thresholds:
                idx = np.where(y_smooth >= thresh)[0]
                if len(idx) > 0:
                    results[gamma].append((thresh, x[idx[0]]))
    
    # Plot convergence times
    ax = axes[0]
    gammas = sorted(data.keys())
    x_pos = np.arange(len(thresholds))
    width = 0.2
    
    for i, gamma in enumerate(gammas):
        times = []
        for thresh in thresholds:
            thresh_times = [t for (th, t) in results[gamma] if th == thresh]
            times.append(np.mean(thresh_times) if thresh_times else total_timesteps)
        ax.bar(x_pos + i*width, times, width, label=f'γ = {gamma}')
    
    ax.set_xlabel("Reward Threshold", fontsize=11)
    ax.set_ylabel("Timesteps to Reach", fontsize=11)
    ax.set_title("(a) Convergence Speed", fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos + width * (len(gammas)-1) / 2)
    ax.set_xticklabels([str(t) for t in thresholds])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Right plot: Final performance comparison
    ax = axes[1]
    final_rewards = []
    labels = []
    
    for gamma in gammas:
        rewards = []
        for x, y in data[gamma]:
            # Average of last 10% of training
            last_idx = int(len(y) * 0.9)
            rewards.append(np.mean(y[last_idx:]))
        final_rewards.append(rewards)
        labels.append(f'γ = {gamma}')
    
    bp = ax.boxplot(final_rewards, labels=labels, patch_artist=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(gammas)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax.set_xlabel("Discount Factor (γ)", fontsize=11)
    ax.set_ylabel("Average Reward (last 10%)", fontsize=11)
    ax.set_title("(b) Final Performance Distribution", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle("Figure 3: Convergence and Performance Analysis", 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def figure4_stability_analysis(data, save_path=None, total_timesteps=TOTAL_TIMESTEPS):
    """
    Figure 4: Training Stability Analysis
    Analyzes variance and stability during training.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    gammas = sorted(data.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(gammas)))
    
    # Left: Rolling standard deviation (stability metric)
    ax = axes[0]
    for i, gamma in enumerate(gammas):
        all_stds = []
        x_common = np.linspace(0, total_timesteps, 200)
        
        for x, y in data[gamma]:
            # Calculate rolling std with window
            window = max(10, len(y) // 20)
            rolling_std = []
            for j in range(len(y)):
                start = max(0, j - window)
                rolling_std.append(np.std(y[start:j+1]))
            
            std_interp = np.interp(x_common, x, rolling_std)
            all_stds.append(std_interp)
        
        if all_stds:
            mean_std = np.mean(all_stds, axis=0)
            ax.plot(x_common, uniform_filter1d(mean_std, 10), 
                   color=colors[i], linewidth=2, label=f'γ = {gamma}')
    
    ax.set_xlabel("Timesteps", fontsize=11)
    ax.set_ylabel("Rolling Std Dev", fontsize=11)
    ax.set_title("(a) Training Stability (Lower = More Stable)", 
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Right: Reward improvement rate
    ax = axes[1]
    improvements = []
    
    for gamma in gammas:
        gamma_improvements = []
        for x, y in data[gamma]:
            # Compare early vs late performance
            early = np.mean(y[:len(y)//4])
            late = np.mean(y[-len(y)//4:])
            gamma_improvements.append(late - early)
        improvements.append(gamma_improvements)
    
    bp = ax.boxplot(improvements, labels=[f'γ={g}' for g in gammas], patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Discount Factor (γ)", fontsize=11)
    ax.set_ylabel("Reward Improvement", fontsize=11)
    ax.set_title("(b) Total Improvement (Late - Early)", 
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle("Figure 4: Training Stability Analysis", 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def figure5_summary_table(data, save_path=None, total_timesteps=TOTAL_TIMESTEPS):
    """
    Figure 5: Summary Statistics Table
    Creates a visual table of key metrics.
    """
    gammas = sorted(data.keys())
    
    # Calculate metrics
    metrics = {
        'Gamma': [],
        'Final Reward\n(mean ± std)': [],
        'Max Reward': [],
        'Convergence\nTimestep': [],
        'Stability\n(lower=better)': []
    }
    
    for gamma in gammas:
        final_rewards = []
        max_rewards = []
        convergence_times = []
        stabilities = []
        
        for x, y in data[gamma]:
            last_idx = int(len(y) * 0.9)
            final_rewards.append(np.mean(y[last_idx:]))
            max_rewards.append(np.max(y))
            
            # Time to reach -300
            y_smooth = uniform_filter1d(y, size=10)
            idx = np.where(y_smooth >= -300)[0]
            convergence_times.append(x[idx[0]] if len(idx) > 0 else total_timesteps)
            
            # Stability = mean rolling std
            window = max(10, len(y) // 20)
            rolling_std = [np.std(y[max(0,j-window):j+1]) for j in range(len(y))]
            stabilities.append(np.mean(rolling_std))
        
        metrics['Gamma'].append(f'{gamma}')
        metrics['Final Reward\n(mean ± std)'].append(
            f'{np.mean(final_rewards):.1f} ± {np.std(final_rewards):.1f}')
        metrics['Max Reward'].append(f'{np.mean(max_rewards):.1f}')
        metrics['Convergence\nTimestep'].append(f'{np.mean(convergence_times):.0f}')
        metrics['Stability\n(lower=better)'].append(f'{np.mean(stabilities):.1f}')
    
    # Create table figure
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')
    
    table_data = list(zip(*[metrics[k] for k in metrics.keys()]))
    columns = list(metrics.keys())
    
    table = ax.table(cellText=table_data, colLabels=columns,
                     cellLoc='center', loc='center',
                     colColours=['lightblue']*len(columns))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    # Highlight best values
    for i, gamma in enumerate(gammas):
        table[(i+1, 0)].set_facecolor('lightyellow')
    
    ax.set_title("Figure 5: Summary Statistics for Different Discount Factors", 
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    
    # Also print as text
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    for i, gamma in enumerate(gammas):
        print(f"\nγ = {gamma}:")
        print(f"  Final Reward: {metrics['Final Reward' + chr(10) + '(mean ± std)'][i]}")
        print(f"  Max Reward: {metrics['Max Reward'][i]}")
        print(f"  Convergence Time: {metrics['Convergence' + chr(10) + 'Timestep'][i]} timesteps")
    print("="*70)


def generate_all_figures(data, total_timesteps=TOTAL_TIMESTEPS):
    """Generate all figures for the scientific report."""
    os.makedirs(f"{OUTPUT_DIR}figures/", exist_ok=True)
    
    print("\n" + "="*70)
    print("GENERATING FIGURES FOR SCIENTIFIC REPORT")
    print("="*70 + "\n")
    
    figure1_individual_curves(data, f"{OUTPUT_DIR}figures/fig1_individual_curves.png")
    figure2_mean_with_std(data, f"{OUTPUT_DIR}figures/fig2_mean_std.png", total_timesteps)
    figure3_convergence_analysis(data, f"{OUTPUT_DIR}figures/fig3_convergence.png", total_timesteps)
    figure4_stability_analysis(data, f"{OUTPUT_DIR}figures/fig4_stability.png", total_timesteps)
    figure5_summary_table(data, f"{OUTPUT_DIR}figures/fig5_summary.png", total_timesteps)
    
    print("\n" + "="*70)
    print(f"All figures saved to: {OUTPUT_DIR}figures/")
    print("="*70)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='PPO Hyperparameter Study: Discount Factor Analysis')
    parser.add_argument('--run', action='store_true',
                        help='Run the full experiment')
    parser.add_argument('--figures', action='store_true',
                        help='Generate figures from existing results')
    parser.add_argument('--seeds', type=int, default=NUM_SEEDS,
                        help=f'Number of seeds per configuration (default: {NUM_SEEDS})')
    parser.add_argument('--timesteps', type=int, default=TOTAL_TIMESTEPS,
                        help=f'Training timesteps (default: {TOTAL_TIMESTEPS})')
    
    args = parser.parse_args()
    
    total_timesteps = args.timesteps
    num_seeds = args.seeds
    
    if args.run or not args.figures:
        print("\n" + "="*70)
        print("PPO HYPERPARAMETER STUDY: DISCOUNT FACTOR (γ)")
        print("="*70)
        print(f"\nParameter under study: {PARAMETER_NAME}")
        print(f"Values to test: {PARAMETER_VALUES}")
        print(f"Number of seeds: {num_seeds}")
        print(f"Total timesteps: {total_timesteps}")
        print(f"Fixed parameters: {FIXED_PARAMS}")
        print("="*70 + "\n")
        
        results = run_experiment(PARAMETER_VALUES, num_seeds, total_timesteps)
        data = load_all_results(results, total_timesteps)
        generate_all_figures(data, total_timesteps)
    
    elif args.figures:
        # Load existing results
        results = {}
        for gamma in PARAMETER_VALUES:
            results[gamma] = []
            for seed in range(num_seeds):
                log_dir = f"{OUTPUT_DIR}gamma_{gamma}_seed_{seed}/"
                if os.path.exists(log_dir):
                    results[gamma].append(log_dir)
        
        data = load_all_results(results, total_timesteps)
        if any(data.values()):
            generate_all_figures(data, total_timesteps)
        else:
            print("No existing results found. Run with --run first.")


if __name__ == "__main__":
    main()
