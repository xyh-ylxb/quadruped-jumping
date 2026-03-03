import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from enum import Enum, auto
from env.simulation import QuadSimulator, SimulationOptions

from quadruped_jump import (
    gravity_compensation,
    virtual_model
)

N_LEGS = 4
N_JOINTS = 3

class JumpState(Enum):
    PREPARE = auto()
    JUMP = auto()
    FLIGHT = auto()
    LANDING = auto()
    RECOVER = auto()

def nominal_position_backflip(
    simulator: QuadSimulator,
    Kp: np.ndarray = np.array([400.0, 400.0, 400.0]),
    Kd: np.ndarray = np.array([8.0, 8.0, 8.0]),
    Kd_joint: np.ndarray = np.array([0.8, 0.8, 0.8]),
    foot_height: float = 0.1,
    hip_length: float = 0.0838,
    foot_x_offset: float = 0.0
) -> np.ndarray:

    # All motor torques are in a single array
    tau = np.zeros(N_JOINTS * N_LEGS)

    for leg_id in range(N_LEGS):

        if leg_id in [0, 2]:  # Right legs (FR and RR)
            p_des = np.array([foot_x_offset, -hip_length, -foot_height])
        else:  # Left legs (FL and RL)
            p_des = np.array([foot_x_offset, hip_length, -foot_height])

        J, p = simulator.get_jacobian_and_position(leg_id)
        qd = simulator.get_motor_velocities(leg_id)
        v = J @ qd

        # Cartesian PD control
        cartesian_control = J.T @ (Kp * (p_des - p) - Kd * v)

        # Joint damping
        joint_damping = -Kd_joint * qd

        # Total impedance torque
        tau_i = cartesian_control + joint_damping

        # Store in torques array
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i
    return tau

def apply_forces(
    simulator: QuadSimulator,
    front_force: np.ndarray,
    rear_force: np.ndarray
) -> np.ndarray:

    tau = np.zeros(N_JOINTS * N_LEGS)

    for leg_id in range(N_LEGS):
        J, _ = simulator.get_jacobian_and_position(leg_id)

        if leg_id in [0, 1]: # Front legs (FR, FL)
            F_leg = front_force
        else: # Rear legs (RR, RL)
            F_leg = rear_force

        tau_i = J.T @ F_leg
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i

    return tau

def quadruped_backflip(render=False):
    # Initialize simulation
    sim_options = SimulationOptions(
        on_rack=False,
        render=render,
        record_video=False,
        tracking_camera=True,
    )
    simulator = QuadSimulator(sim_options)

    # Controller parameters
    Kp = np.array([800.0, 800.0, 800.0])
    Kd = np.array([15.0, 15.0, 15.0])
    Kd_joint = np.array([1.5, 1.5, 1.5])
    Kvmc = 300.0

    # State machine variables
    state = JumpState.PREPARE
    state_time = 0.0

    # Timeline parameters (rough guess, need tuning)
    prepare_duration = 0.8
    jump_duration = 0.15
    flight_timeout = 1.0 # Max time in flight before we abort or switch

    n_steps = int((prepare_duration + jump_duration + flight_timeout + 1.5) / sim_options.timestep)

    # Data collection
    time_data = []
    state_data = []
    robot_position = []
    robot_orientation = []
    current_time = 0.0

    # Nominal standing geometry
    nom_foot_height = 0.28
    nom_hip_length = 0.0838

    for _ in range(n_steps):
        if not simulator.is_connected():
            break

        current_time += sim_options.timestep
        state_time += sim_options.timestep

        time_data.append(current_time)
        state_data.append(state.value)
        robot_pos = simulator.get_base_position()
        robot_ori = simulator.get_base_orientation_roll_pitch_yaw()
        robot_position.append(robot_pos)
        robot_orientation.append(robot_ori)

        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += gravity_compensation(simulator)

        on_ground = np.all(simulator.get_foot_contacts())
        any_on_ground = np.any(simulator.get_foot_contacts())

        # State Machine Logic
        if state == JumpState.PREPARE:
            # Lower body to store energy
            foot_height = nom_foot_height - 0.1 * (state_time / prepare_duration) # go down to 0.18
            # Slightly move feet forward/backward to prepare for push
            tau += nominal_position_backflip(simulator, Kp, Kd, Kd_joint, foot_height=0.15, hip_length=nom_hip_length, foot_x_offset=0.0)

            if state_time >= prepare_duration:
                state = JumpState.JUMP
                state_time = 0.0
                print("Transitioning to JUMP")

        elif state == JumpState.JUMP:
            # Push off: High force on front legs (up and backward)
            # Rear legs push up to elevate the COM
            front_f = np.array([-150.0, 0.0, 600.0])
            rear_f = np.array([50.0, 0.0, 400.0])

            tau += apply_forces(simulator, front_f, rear_f)

            # Maintain leg position slightly to track push
            tau += nominal_position_backflip(simulator, Kp*0.1, Kd, Kd_joint, foot_height=0.28, hip_length=nom_hip_length)

            if state_time >= jump_duration or not any_on_ground:
                state = JumpState.FLIGHT
                state_time = 0.0
                print("Transitioning to FLIGHT")

        elif state == JumpState.FLIGHT:
            # Retract legs to spin faster (reduce moment of inertia)
            retract_height = 0.05
            tau += nominal_position_backflip(simulator, Kp, Kd, Kd_joint, foot_height=retract_height, hip_length=nom_hip_length)

            pitch = robot_ori[1]

            # If pitch crosses a certain threshold and we are going down
            # Actually, pitch goes from 0 to +pi (or -pi depending on convention)
            # Let's say pitch > 2.0 or < -2.0 means we are mostly upside down or past it.
            # In simulation, we need to track continuous rotation or just wait until pitch is near 0 again and we are falling
            # But just tracking pitch can be jumpy (-pi to pi wrap around).
            # For simplicity, just wait until we are past the apex and pitch is close to upright or we are close to ground.

            # Assuming pitch wraps [-pi, pi]. Backflip means pitch increases or decreases rapidly.
            # We can just look for when we've been in flight for a bit, and pitch is somewhat upright, and falling.
            v_z = simulator.get_base_linear_velocity()[2] # linear velocity z

            if state_time > 0.3 and (abs(pitch) < 0.8 or abs(pitch) > 5.0) and v_z < 0:
                state = JumpState.LANDING
                state_time = 0.0
                print("Transitioning to LANDING")

        elif state == JumpState.LANDING:
            # Extend legs to brace for impact
            brace_height = 0.28
            tau += nominal_position_backflip(simulator, Kp, Kd, Kd_joint, foot_height=brace_height, hip_length=nom_hip_length)

            if any_on_ground:
                state = JumpState.RECOVER
                state_time = 0.0
                print("Transitioning to RECOVER")

        elif state == JumpState.RECOVER:
            # High damping, VMC to stabilize
            tau += nominal_position_backflip(simulator, Kp, Kd*2, Kd_joint*2, foot_height=nom_foot_height, hip_length=nom_hip_length)
            tau += virtual_model(simulator, Kvmc)

            if state_time > 1.0:
                break # Done

        # Set the motor commands and step the simulation
        simulator.set_motor_targets(tau)
        simulator.step()

    simulator.close()
    print("Simulation finished.")

    # Plot
    time_data = np.array(time_data)
    state_data = np.array(state_data)
    robot_position = np.array(robot_position)
    robot_orientation = np.array(robot_orientation)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    ax1 = axes[0]
    ax1.plot(time_data, state_data, 'b-', linewidth=2)
    ax1.set_ylabel('State')
    ax1.set_yticks([1, 2, 3, 4, 5])
    ax1.set_yticklabels(['PREPARE', 'JUMP', 'FLIGHT', 'LANDING', 'RECOVER'])
    ax1.grid(True)

    ax2 = axes[1]
    ax2.plot(time_data, robot_position[:, 0], 'r-', label='X')
    ax2.plot(time_data, robot_position[:, 1], 'g-', label='Y')
    ax2.plot(time_data, robot_position[:, 2], 'b-', label='Z')
    ax2.set_ylabel('Position (m)')
    ax2.legend()
    ax2.grid(True)

    ax3 = axes[2]
    ax3.plot(time_data, robot_orientation[:, 0], 'r-', label='Roll')
    ax3.plot(time_data, robot_orientation[:, 1], 'g-', label='Pitch')
    ax3.plot(time_data, robot_orientation[:, 2], 'b-', label='Yaw')
    ax3.set_ylabel('Orientation (rad)')
    ax3.set_xlabel('Time (s)')
    ax3.legend()
    ax3.grid(True)

    os.makedirs('images', exist_ok=True)
    plt.tight_layout()
    plt.savefig('images/quadruped_backflip.png', dpi=150)
    print("Plot saved as 'images/quadruped_backflip.png'")
    # plt.show() # Disable show to prevent blocking

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Quadruped backflip simulation')
    parser.add_argument('--render', action='store_true', help='Render the simulation')
    args = parser.parse_args()
    quadruped_backflip(render=args.render)
