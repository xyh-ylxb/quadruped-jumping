# MP1: Quadruped Jumping

This repository contains code to implement and optimize a quadruped jumping controller in simulation.
The controller is inspired from the Quadruped-Frog paper [1].

## Quick start 
```bash
# 1. Create environment (with conda, recommended)
conda create -n quadruped python=3.9
conda activate quadruped

# 2. Install dependencies
pip install -r requirements.txt
# If pybullet fails, install through conda before installing requirements again:
conda install conda-forge::pybullet

# 3. Run your first controller script
python quadruped_jump.py --motion forward --jump_type single
```

## Repository structure
```bash
.
├── a1_description/          # Robot description
├── data                     # Data for analysis
├── env/                     # Library code 
│   ├── utils.py             # Filepath utilities
│   └── simulation.py        # Quadruped simulation class 
├── images                   # Image for analysis
├── videos                   # Jumping videos
├── quadruped_jump.py        # Main script
├── quadruped_jump_opt.py    # Optimization script
├── profiles.py              # force profiles
└── requirements.txt         # Dependencies
```

## Installation

### 1. Create a virtual environment


After downloading the repository, create the virtual environment as follows:
```bash
conda create -n quadruped python=3.9
conda activate quadruped
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

⚠️ If pybullet fails to install (compilation issues), install through conda and then install the `requirements.txt` again:
```bash
conda install conda-forge::pybullet
```

## Running the Code

### Controller Simulation (`quadruped_jump.py`)

Run the jumping controller with different motion types and jump configurations:
```bash
# Single forward jump (default)
python quadruped_jump.py --motion forward --jump_type single
```

**Arguments:**
- `--motion`: Type of jump motion
  - Options: `forward`, `lateral_left`, `lateral_right`, `twist_clockwise`, `twist_counterclockwise`
  - Default: `forward`
- `--jump_type`: Type of jump configuration
  - Options: `single`, `hopping`, `fast_hopping`
  - Default: `single`
  - Note: `fast_hopping` only works with `forward` motion

### Optimization (`quadruped_jump_opt.py`)

Optimize the controller parameters using Bayesian optimization:
```bash
# Optimize single forward jump (5 runs, 50 trials each)
python quadruped_jump_opt.py --motion forward --opti_type single --n_runs 5 --n_trials 50
```

**Arguments:**
- `--motion`: Type of jump motion to optimize
  - Options: `forward`, `lateral_left`, `twist_counterclockwise`
  - Default: `forward`
- `--opti_type`: Type of optimization
  - Options: `single`, `fast_hopping`
  - Default: `single`
- `--n_runs`: Number of optimization runs with different seeds
  - Default: `5`
- `--n_trials`: Number of trials per optimization run
  - Default: `50`

**Output:**
- Optimization results saved to `data/optuna_opti/optuna_results_{motion}_{opti_type}.npz`
- Visualization plots saved to `images/optuna_opti/optuna_boxplots_{motion}_{opti_type}.png`

## References
```
[1] G. Bellegarda, M. Shafiee, M. E. Özberk and A. Ijspeert, "Quadruped-Frog: Rapid Online Optimization of Continuous Quadruped Jumping," 2024 IEEE International Conference on Robotics and Automation (ICRA), Yokohama, Japan, 2024, pp. 1443-1450.

[2] Akiba, T., et al, "Optuna: A Next-generation Hyperparameter Optimization Framework," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2019, pp. 2623–2631.
```
