import optuna
import numpy as np
import argparse
import matplotlib.pyplot as plt
import os
from datetime import datetime
import warnings
from functools import partial
from optuna.trial import Trial
from env.simulation import QuadSimulator, SimulationOptions

from profiles import FootForceProfile

from quadruped_jump import (
    nominal_position,
    gravity_compensation,
    apply_force_profile,
    virtual_model,
)

N_LEGS = 4
N_JOINTS = 3

def quadruped_jump_optimization(motion: str = 'forward', opti_type: str = 'single', n_runs: int = 5, n_trials: int = 50):

    if opti_type == 'fast_hopping' and motion != 'forward':
        warnings.warn("Fast hopping is only implemented for forward motion. Switching to forward motion.", UserWarning)
        motion = 'forward'

    print(f"Starting optimization for motion: {motion}, jump type: {opti_type} and number of runs: {n_runs}")
    for _ in range(n_runs):
        seed = np.random.randint(0, 10000)
        print(f"Run with seed: {seed}")

        # Initialize simulation
        sim_options = SimulationOptions(
            on_rack=False,  # Whether to suspend the robot in the air (helpful for debugging)
            render=False,  # Whether to use the GUI visualizer (slower than running in the background)
            record_video=False,  # Whether to record a video to file (needs render=True)
            tracking_camera=True,  # Whether the camera follows the robot (instead of free)
        )
        simulator = QuadSimulator(sim_options)

        # Create a maximization problem
        objective = partial(evaluate_jumping, simulator=simulator, motion=motion, opti_type=opti_type)
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(
            study_name="Quadruped Jumping Optimization",
            sampler=sampler,
            direction="maximize",
        )

        # Run the optimization
        study.optimize(objective, n_trials=n_trials)

        # Close the simulation
        simulator.close()

        # Log the results
        print(f"Optimization completed with seed: {seed}")
        best_trial = study.best_trial
        print(f"Best trial: {best_trial}, best value: {best_trial.value}, best params: {best_trial.params}")

        # Create data folder 
        os.makedirs('data/optuna_opti', exist_ok=True)
        results_file = f'data/optuna_opti/optuna_results_{motion}_{opti_type}.npz'

        # Load existing results if file exists
        if os.path.exists(results_file):
            existing_data = np.load(results_file, allow_pickle=True)
            timestamps = existing_data['timestamps'].tolist()
            trial_numbers = existing_data['trial_numbers'].tolist()
            best_values = existing_data['best_values'].tolist()
            best_params = existing_data['best_params'].tolist()
            seeds = existing_data['seeds'].tolist()
        else:
            timestamps = []
            trial_numbers = []
            best_values = []
            best_params = []
            seeds = []

         # Append new result
        timestamps.append(datetime.now().isoformat())
        trial_numbers.append(best_trial.number)
        best_values.append(best_trial.value)
        best_params.append(best_trial.params)
        seeds.append(seed)

        # Save back to file
        np.savez(results_file,
                timestamps=np.array(timestamps, dtype=object),
                trial_numbers=np.array(trial_numbers),
                best_values=np.array(best_values),
                best_params=np.array(best_params, dtype=object),
                seeds=np.array(seeds))

        print(f"\nSaved results to {results_file}")
        print(f"Total runs saved: {len(best_values)}")  

def evaluate_jumping(trial: Trial, simulator: QuadSimulator, motion: str, opti_type: str) -> float:

    # Fixed controller parameters
    Kp = np.array([400.0, 400.0, 400.0])
    Kd = np.array([8.0, 8.0, 8.0])
    Kd_joint = np.array([0.8, 0.8, 0.8])
    Kvmc = 200.0
    foot_height = 0.1
    hip_length = 0.0838

    # Optimization variables
    if motion == 'forward':

        if opti_type == 'single':
            Fx_variable = trial.suggest_float(name="Fx", low=120, high=180.0)
            Fz_variable = trial.suggest_float(name="Fz", low=200, high=350.0)
            f0_variable = trial.suggest_float(name="f0", low=1.2, high=1.8)
            force_profile = FootForceProfile(f0=f0_variable, f1=0.6, Fx=Fx_variable, Fy=0, Fz=Fz_variable)
        elif opti_type == 'fast_hopping':
            Fx_variable = trial.suggest_float(name="Fx", low=100, high=200.0)
            Fz_variable = trial.suggest_float(name="Fz", low=100, high=200.0)
            f0_variable = trial.suggest_float(name="f0", low=1.8, high=2.6)
            f1_variable = trial.suggest_float(name="f1", low=0.8, high=1.6)
            force_profile = FootForceProfile(f0=f0_variable, f1=f1_variable, Fx=Fx_variable, Fy=0, Fz=Fz_variable)
    elif motion == 'lateral_left':
        hip_length = 0.1 # increase hip length for lateral jumps
        Fx_variable = trial.suggest_float(name="Fx", low=-60, high=0.0) # backward force for longitudinal stability
        Fy_variable = trial.suggest_float(name="Fy", low=30.0, high=80.0)
        Fz_variable = trial.suggest_float(name="Fz", low=150, high=250.0)
        f0_variable = trial.suggest_float(name="f0", low=1.2, high=1.8)
        force_profile = FootForceProfile(f0=f0_variable, f1=0.6, Fx=Fx_variable, Fy=Fy_variable, Fz=Fz_variable)
    elif motion == 'twist_counterclockwise':
        Fy_variable = trial.suggest_float(name="Fy", low=180.0, high=300.0)
        Fz_variable = trial.suggest_float(name="Fz", low=200, high=350.0)
        f0_variable = trial.suggest_float(name="f0", low=1.2, high=1.8)
        force_profile = FootForceProfile(f0=f0_variable, f1=0.6, Fx=0.0, Fy=Fy_variable, Fz=Fz_variable)
    else:
        raise ValueError(f"Unknown motion type: {motion}")

    # Reset the simulation
    simulator.reset()

    # Extract simulation options
    sim_options = simulator.options

    # Determine number of jumps to simulate
    n_jumps = 1 if opti_type == 'single' else 10
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration() 
    n_steps = int((n_jumps * jump_duration + 0.6) / sim_options.timestep)

    robot_position = []
    robot_orientation = []
    robot_velocity = []
    prev_position = simulator.get_base_position()

    for _ in range(n_steps):
        # Step the oscillator
        force_profile.step(sim_options.timestep)

        # Collect data
        current_position = simulator.get_base_position()
        robot_position.append(current_position)
        robot_orientation.append(simulator.get_base_orientation_roll_pitch_yaw())
        robot_velocity.append((current_position - prev_position) / sim_options.timestep)
        prev_position = current_position

        # Compute torques as motor targets 
        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += nominal_position(simulator, Kp, Kd, Kd_joint, foot_height, hip_length)
        tau += apply_force_profile(simulator, force_profile, motion)
        tau += gravity_compensation(simulator)

        # If touching the ground, add virtual model
        on_ground = np.all(simulator.get_foot_contacts())  
        if on_ground:
            tau += virtual_model(simulator, Kvmc)

        # Set the motor commands and step the simulation
        simulator.set_motor_targets(tau)
        simulator.step()

    robot_position = np.array(robot_position) 
    robot_orientation = np.array(robot_orientation) 
    robot_velocity = np.array(robot_velocity) 

    if motion == 'forward':
        forward_distance = robot_position[-1, 0] - robot_position[0, 0] # Optimize forward distance
        if opti_type == 'single':
            objective = forward_distance
        elif opti_type == 'fast_hopping':
            total_time = n_steps * sim_options.timestep
            avg_forward_speed = forward_distance / total_time

            # Penalties
            lateral_deviation = np.std(robot_position[:, 1]) # Lateral deviation
            height_variation = np.std(robot_position[:, 2]) # Height variation
            roll_std, pitch_std, yaw_std = np.std(robot_orientation[:, 0]), np.std(robot_orientation[:, 1]), np.std(robot_orientation[:, 2]) # Orientation fluctuations
            forward_vel_std = np.std(robot_velocity[:, 0]) # Forward velocity fluctuations
            tipped = np.max(np.abs(robot_orientation[:, 0])) > 0.8 or np.max(np.abs(robot_orientation[:, 1])) > 0.8 # Tipping over
            objective = 2.0 * avg_forward_speed
            objective -= 0.5 * lateral_deviation
            objective -= 0.2 * yaw_std
            objective -= 0.2 * height_variation
            objective -= 0.1 * forward_vel_std
            objective -= 0.1 * (roll_std + pitch_std)

            if tipped:
                objective = 0.0

    elif motion == 'lateral_left':
        lateral_distance = robot_position[-1, 1] - robot_position[0, 1] # Optimize lateral distance
        longitudinal_deviation = np.abs(robot_position[-1, 0] - robot_position[0, 0]) # Penalize forward/backward deviation
        objective = lateral_distance - 0.5*longitudinal_deviation

    elif motion == 'twist_counterclockwise':
        yaw_change = 0.0
        for i in range(1, robot_orientation.shape[0]): # Accumulate yaw change
            delta_yaw = robot_orientation[i, 2] - robot_orientation[i-1, 2]
            delta_yaw = (delta_yaw + np.pi) % (2 * np.pi) - np.pi
            yaw_change += delta_yaw
        yaw_change = abs(yaw_change)  # Optimize total yaw change
        objective = yaw_change

    fell = np.min(robot_position[:, 2]) < 0.06 # Check if the robot fell (z < 0.06 m)
    if fell:
        objective = 0.0  # Penalize falling

    return objective # Return the computed objective value

def visualize_results(motion: str, opti_type: str):

    data = np.load(f'data/optuna_results_{motion}_{opti_type}.npz', allow_pickle=True)
    
    best_values = data['best_values']
    best_params = data['best_params']
    
    # Extract all parameter names from the first entry
    param_names = list(best_params[0].keys())
    
    # Collect values for each parameter
    param_values = {}
    for param_name in param_names:
        param_values[param_name] = [params[param_name] for params in best_params]
    
    # Number of plots needed (objective + all parameters)
    n_plots = len(param_names) + 1
    
    # Create figure
    fig, axes = plt.subplots(1, n_plots, figsize=(12, 2.5))
    axes = axes.flatten()
    
    # Plot 1: Objective function
    ax = axes[0]
    bp = ax.boxplot([best_values], tick_labels=['Objective'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    ax.set_ylabel('Value')
    ax.grid(True, alpha=0.3)
    
    # Plot parameters
    for i, param_name in enumerate(param_names):
        ax = axes[i+1]
        values = param_values[param_name]
        
        bp = ax.boxplot([values], tick_labels=[param_name], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightgreen')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images/optuna_opti', exist_ok=True)
    plt.savefig(f'images/optuna_opti/optuna_boxplots_{motion}_{opti_type}.png', dpi=300, bbox_inches='tight')
    print(f"Saved box plots to images/optuna_opti/optuna_boxplots_{motion}_{opti_type}.png")

    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"Objective Function: Mean={np.mean(best_values):.4f}, Std={np.std(best_values):.4f}")
    for param_name in param_names:
        values = param_values[param_name]
        print(f"{param_name}: Mean={np.mean(values):.4f}, Std={np.std(values):.4f}")

    plt.show()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'twist_counterclockwise'], # Optimize for these motions (exclude lateral_right and twist_clockwise)
                       default='forward',
                       help='Type of motion for the quadruped jump')
    parser.add_argument('--opti_type', 
                       type=str, 
                       choices=['single', 'fast_hopping'],
                       default='single',
                       help='Type of optimization for the quadruped')
    parser.add_argument('--n_runs', 
                       type=int, 
                       default=5,
                       help='Number of optimization runs to perform')
    parser.add_argument('--n_trials', 
                       type=int, 
                       default=50,
                       help='Number of optimization trials to perform')
    args = parser.parse_args()

    quadruped_jump_optimization(motion=args.motion, opti_type=args.opti_type, n_runs=args.n_runs, n_trials=args.n_trials)
    visualize_results(motion=args.motion, opti_type=args.opti_type)