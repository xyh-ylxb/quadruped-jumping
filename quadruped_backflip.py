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
    PITCH_UP = auto()
    PUSH_OFF = auto()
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

    tau = np.zeros(N_JOINTS * N_LEGS)

    for leg_id in range(N_LEGS):
        if leg_id in [0, 2]:
            p_des = np.array([foot_x_offset, -hip_length, -foot_height])
        else:
            p_des = np.array([foot_x_offset, hip_length, -foot_height])

        J, p = simulator.get_jacobian_and_position(leg_id)
        qd = simulator.get_motor_velocities(leg_id)
        v = J @ qd

        cartesian_control = J.T @ (Kp * (p_des - p) - Kd * v)
        joint_damping = -Kd_joint * qd
        tau_i = cartesian_control + joint_damping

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

        if leg_id in [0, 1]:
            F_leg = front_force
        else:
            F_leg = rear_force

        tau_i = J.T @ F_leg
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i

    return tau

def quadruped_backflip(render=False):
    sim_options = SimulationOptions(
        on_rack=False,
        render=render,
        record_video=False,
        tracking_camera=True,
    )
    simulator = QuadSimulator(sim_options)

    # Optimal parameters found from two stage and phase 2 search
    prepare_duration = 0.2589
    pitch_up_duration = 0.2105
    push_off_duration = 0.2936
    pitch_threshold = 0.4836

    front_fx_pitch = -754.6
    front_fz_pitch = 529.0
    rear_fx_pitch = 105.9
    rear_fz_pitch = 228.9

    rear_fx_push = 114.5
    rear_fz_push = 585.0

    front_thigh_pitch_ff = -91.7
    front_calf_pitch_ff = 89.6
    rear_thigh_push_ff = -19.4
    rear_calf_push_ff = 76.2

    flight_thigh_ff = 68.1
    flight_hip_ff = -2.0

    retract_height = 0.056
    prepare_height = 0.133

    flight_timeout = 0.5
    landing_height = 0.28
    recover_Kd_mult = 2.0
    Kvmc = 300.0

    Kp_roll = 100.0
    Kd_roll = 5.0

    Kp = np.array([100.0, 100.0, 100.0])
    Kd = np.array([2.0, 2.0, 2.0])
    Kd_joint = np.array([0.2, 0.2, 0.2])

    state = JumpState.PREPARE
    state_time = 0.0

    n_steps = int((prepare_duration + pitch_up_duration + push_off_duration + flight_timeout + 1.5) / sim_options.timestep)

    # Data collection
    time_data = []
    state_data = []
    robot_position = []
    robot_orientation = []
    current_time = 0.0

    # Nominal standing geometry
    nom_foot_height = 0.28
    nom_hip_length = 0.0838

    cumulative_pitch = 0.0
    prev_pitch = None

    for _ in range(n_steps):
        if not simulator.is_connected():
            break

        current_time += sim_options.timestep
        state_time += sim_options.timestep

        time_data.append(current_time)
        state_data.append(state.value)
        robot_pos = simulator.get_base_position()
        robot_ori = simulator.get_base_orientation_roll_pitch_yaw()
        robot_vel = simulator.get_base_angular_velocity()
        robot_position.append(robot_pos)
        robot_orientation.append(robot_ori)

        pitch = robot_ori[1]
        roll = robot_ori[0]
        roll_vel = robot_vel[0]

        if prev_pitch is not None:
            delta_pitch = pitch - prev_pitch
            if delta_pitch < -np.pi:
                delta_pitch += 2 * np.pi
            elif delta_pitch > np.pi:
                delta_pitch -= 2 * np.pi
            cumulative_pitch += delta_pitch
        prev_pitch = pitch

        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += gravity_compensation(simulator)

        on_ground = np.all(simulator.get_foot_contacts())
        any_on_ground = np.any(simulator.get_foot_contacts())

        # State Machine Logic
        if state == JumpState.PREPARE:
            foot_height = nom_foot_height - (nom_foot_height - prepare_height) * (state_time / prepare_duration)
            tau += nominal_position_backflip(simulator, Kp, Kd, Kd_joint, foot_height=foot_height, hip_length=nom_hip_length)

            if state_time >= prepare_duration:
                state = JumpState.PITCH_UP
                state_time = 0.0
                print("Transitioning to PITCH_UP")

        elif state == JumpState.PITCH_UP:
            front_f = np.array([front_fx_pitch, 0.0, front_fz_pitch])
            rear_f = np.array([rear_fx_pitch, 0.0, rear_fz_pitch])
            for leg_id in range(N_LEGS):
                J, p = simulator.get_jacobian_and_position(leg_id)
                if leg_id in [0, 1]:
                    ff_control = J.T @ front_f
                    ff_control[1] += front_thigh_pitch_ff
                    ff_control[2] += front_calf_pitch_ff
                    tau[leg_id*3:leg_id*3+3] += ff_control
                else:
                    ff_control = J.T @ rear_f
                    tau[leg_id*3:leg_id*3+3] += ff_control

            if abs(pitch) > pitch_threshold or state_time >= pitch_up_duration:
                state = JumpState.PUSH_OFF
                state_time = 0.0
                print(f"Transitioning to PUSH_OFF at pitch {pitch:.2f}")

        elif state == JumpState.PUSH_OFF:
            front_f = np.array([0.0, 0.0, 0.0])
            rear_f = np.array([rear_fx_push, 0.0, rear_fz_push])
            for leg_id in range(N_LEGS):
                J, p = simulator.get_jacobian_and_position(leg_id)
                if leg_id in [2, 3]:
                    ff_control = J.T @ rear_f
                    ff_control[1] += rear_thigh_push_ff
                    ff_control[2] += rear_calf_push_ff
                    tau[leg_id*3:leg_id*3+3] += ff_control

            if state_time >= push_off_duration:
                state = JumpState.FLIGHT
                state_time = 0.0
                print("Transitioning to FLIGHT")

        elif state == JumpState.FLIGHT:
            tau += nominal_position_backflip(simulator, Kp, Kd, Kd_joint, foot_height=retract_height, hip_length=nom_hip_length)

            for leg_id in range(N_LEGS):
                tau[leg_id * 3 + 1] += flight_thigh_ff
                tau[leg_id * 3 + 0] += flight_hip_ff

            # Roll stabilization
            roll_correction = Kp_roll * (0.0 - roll) - Kd_roll * roll_vel
            tau[0*3 + 0] += roll_correction
            tau[2*3 + 0] += roll_correction
            tau[1*3 + 0] -= roll_correction
            tau[3*3 + 0] -= roll_correction

            v_z = simulator.get_base_linear_velocity()[2]

            # Wait for pitch to cross positive 4.5, wait, A1 pitches BACKWARDS which means POSITIVE pitch!
            if state_time > 0.3 and abs(cumulative_pitch) > 4.5 and v_z < 0:
                state = JumpState.LANDING
                state_time = 0.0
                print("Transitioning to LANDING")
            elif state_time > flight_timeout:
                state = JumpState.LANDING
                state_time = 0.0
                print("Transitioning to LANDING (Timeout)")

        elif state == JumpState.LANDING:
            tau += nominal_position_backflip(simulator, Kp, Kd, Kd_joint, foot_height=landing_height, hip_length=nom_hip_length)

            roll_correction = Kp_roll * (0.0 - roll) - Kd_roll * roll_vel
            tau[0*3 + 0] += roll_correction
            tau[2*3 + 0] += roll_correction
            tau[1*3 + 0] -= roll_correction
            tau[3*3 + 0] -= roll_correction

            if any_on_ground:
                state = JumpState.RECOVER
                state_time = 0.0
                print("Transitioning to RECOVER")

        elif state == JumpState.RECOVER:
            tau += nominal_position_backflip(simulator, Kp, Kd*recover_Kd_mult, Kd_joint*recover_Kd_mult, foot_height=nom_foot_height, hip_length=nom_hip_length)
            tau += virtual_model(simulator, Kvmc)

            if state_time > 1.0:
                break

        # Set the motor commands and step the simulation
        simulator.set_motor_targets(tau)
        simulator.step()

    simulator.close()
    print("Simulation finished.")

    time_data = np.array(time_data)
    state_data = np.array(state_data)
    robot_position = np.array(robot_position)
    robot_orientation = np.array(robot_orientation)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    ax1 = axes[0]
    ax1.plot(time_data, state_data, 'b-', linewidth=2)
    ax1.set_ylabel('State')
    ax1.set_yticks([1, 2, 3, 4, 5, 6])
    ax1.set_yticklabels(['PREPARE', 'PITCH_UP', 'PUSH_OFF', 'FLIGHT', 'LANDING', 'RECOVER'])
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Quadruped backflip simulation')
    parser.add_argument('--render', action='store_true', help='Render the simulation')
    args = parser.parse_args()
    quadruped_backflip(render=args.render)
