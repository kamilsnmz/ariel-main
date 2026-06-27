# Standard libraries
import gc
import random
import warnings
from typing import Literal, cast, List, Optional, Any
from pathlib import Path
import time
import os
import threading
import cv2
import multiprocessing as mp


# Pretty little errors and progress bars
from rich.console import Console
from rich.traceback import install

# Initialize rich console and traceback handler
install()
console = Console()

# TPA fires check_consistency warnings on noisy stochastic simulators — harmless.
# See wiki/CMA-ES_Mirrored_Sampling.md for details.
warnings.filterwarnings(
    "ignore",
    message="TPA: apparent inconsistency",
    category=UserWarning,
    module="cma",
)

# Third-party libraries
import numpy as np
import mujoco
import matplotlib.pyplot as plt
import ray

# Network imports
import torch
from torch import nn
from torch.nn import Tanh

# Learner
import nevergrad as ng

# Local libraries
from ariel.simulation.environments import SimpleFlatWorld
from ariel.body_phenotypes.robogen_lite.prebuilt_robots.spider import spider
from ariel.simulation.controllers.utils.data_get import get_state_from_data as get_robot_state
from ariel.utils.renderers import VideoRecorder, video_renderer
from ariel.simulation.tasks.targeted_locomotion import (
    fitness_delta_distance,
    fitness_distance_and_efficiency,
    fitness_survival_and_locomotion,
    fitness_direct_path,
    distance_to_target,
    fitness_speed_to_target,
)

# Set up command line argument parsing
# If none given, default values are used.
import argparse
parser = argparse.ArgumentParser(description='Evolution simulation with configurable budget')
parser.add_argument('--budget', type=int, default=200, help='Number of generations for learning')
parser.add_argument('--dur', type=int, default=10, help="Duration of an evaluation")
parser.add_argument('--population', type=int, default=48, help="Population size")
parser.add_argument('--fitness', type=str, default='distance', choices=['delta', 'efficiency', 'survival', 'direct', 'distance', 'speed'])
parser.add_argument('--reach-radius', type=float, default=0.25, help='Planar distance threshold for counting target arrival')
parser.add_argument('--workers', type=int, default=max(1, os.cpu_count() or 1), help='Number of worker processes for parallel candidate evaluation')
parser.add_argument('--seed', type=int, default=42, help='Base random seed for reproducibility')
args = parser.parse_args()

BUDGET = args.budget
DURATION = args.dur
POP_SIZE = args.population
REACH_RADIUS = max(0.01, args.reach_radius)
NUM_WORKERS = max(1, args.workers)
BASE_SEED = int(args.seed)


def _seed_everything(seed: int) -> None:
    """Seed all RNGs used by this script."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

#1. Defined 3 target positions to prevent overfitting
TARGET_POSITIONS = [
    [-2.0, 2.0, 0.1],
    [0.0,  2.0, 0.1],
    [2.0,  2.0, 0.1],
]

CURRICULUM = [
    {
        "name": "stage_1_center_visible",
        "until_gen": 40,
        "targets": [[0.0, -1.5, 0.1]],
        "weights": {
            "distance": 0.00,
            "visibility": 0.35,
            "center_visibility": 0.40,
            "centering": 0.10,
            "detection": 0.15,
        },
    },
    {
        "name": "stage_2_three_easy",
        "until_gen": 120,
        "targets": [
            [-0.5, -2.0, 0.1],
            [0.0,  -2.0, 0.1],
            [0.5,  -2.0, 0.1],
        ],
        "weights": {
            "distance": 0.35,
            "visibility": 0.20,
            "center_visibility": 0.20,
            "centering": 0.10,
            "detection": 0.15,
        },
    },
    {
        "name": "stage_3_full_task",
        "until_gen": BUDGET,
        "targets": TARGET_POSITIONS,
        "weights": {
            "distance": 0.70,
            "visibility": 0.10,
            "center_visibility": 0.05,
            "centering": 0.05,
            "detection": 0.10,
        },
    },
]

def get_curriculum_stage(gen: int) -> dict[str, Any]:
    for stage in CURRICULUM:
        if gen < stage["until_gen"]:
            return stage
    return CURRICULUM[-1]

# Global constants
# Get file name and location to create data save folder.
SCRIPT_NAME = __file__.split("/")[-1][:-3]
CWD = Path.cwd()
DATA = Path(CWD / "__data__" / SCRIPT_NAME)
DATA.mkdir(exist_ok=True, parents=True)



# ============================================================================ #
#                       Network and Helper function                            #
# ============================================================================ #
class Network(nn.Module):
    def __init__(
        self, input_size: int, output_size: int, hidden_size: int
    ) -> None:
        super(Network, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, output_size)

        self.hidden_activation = nn.ELU()
        self.output_activation = nn.Tanh()

        self.input = input_size

        # Disable gradients for all parameters
        for param in self.parameters():
            param.requires_grad = False

    @torch.inference_mode()
    def forward(self, model, data, state):
        x = torch.Tensor(state)

        x = self.hidden_activation(self.fc1(x))
        x = self.hidden_activation(self.fc2(x))
        x = self.output_activation(self.fc4(x)) * (torch.pi / 2)

        return x.detach().numpy()

@torch.no_grad()
def fill_parameters(net: nn.Module, vector: torch.Tensor):
    """Fill the parameters of a torch module (net) from a vector.

    No gradient information is kept.

    The vector's length must be exactly the same with the number
    of parameters of the PyTorch module.

    Args:
        net: The torch module whose parameter values will be filled.
        vector: A 1-D torch tensor which stores the parameter values.
    """
    address = 0
    for p in net.parameters():
        d = p.data.view(-1)
        n = len(d)
        d[:] = torch.as_tensor(vector[address : address + n], device=d.device)
        address += n

    if address != len(vector):
        raise IndexError("The parameter vector is larger than expected")



# ============================================================================ #
#                         Camera frame processing                              #
# ============================================================================ #

def isolate_orange(frame):
    # Convert to HSV color space
    # Enhances colours, makes it easier to detect target colour
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    # Define range for orange color
    # At the moment hardcoding seems to work best
    lower_orange = np.array([5, 100, 100])
    upper_orange = np.array([25, 255, 255])

    # Create mask for orange color
    orange_mask = cv2.inRange(hsv, lower_orange, upper_orange)

    return orange_mask

def analyze_sections(orange_mask):
    sections = np.array_split(orange_mask, 3, axis=1)
    left_section, middle_section, right_section = sections[0], sections[1], sections[2]

    # Calculate percentage of orange pixels in each section
    def get_orange_percentage(section):
        total_pixels = section.size
        if total_pixels == 0:
            return 0.0
        orange_pixels = cv2.countNonZero(section)
        return (orange_pixels / total_pixels)

    left_percent = get_orange_percentage(left_section)
    middle_percent = get_orange_percentage(middle_section)
    right_percent = get_orange_percentage(right_section)

    return [left_percent, middle_percent, right_percent]

# ============================================================================ #
#                  Custom simulation runner with camera                        #
# ============================================================================ #

def run_vision_simulation(model,
                          data,
                          network: Network,
                          duration: int,
                          target_position: Optional[np.ndarray] = None,
                          renderer=None,
                          cam_name=None,
                          control_step_freq=20,
                          target_mocap_id=None
                          ):
    """Custom runner that processes vision."""

    # Setup Renderer if not passed (creates a new context)
    owns_renderer = renderer is None
    if renderer is None:
        renderer = mujoco.Renderer(model, height=24, width=32)

    timestep = model.opt.timestep

    # Initialize control placeholder
    current_action = np.zeros(model.nu)

    last_pos = np.array(data.qpos[0:3].copy())
    total_path_length = 0.0
    min_distance_to_target = float("inf")
    time_to_target: Optional[float] = None

    trajectory = []
    # Integer step counter avoids float-division drift that caused np.ceil to
    # skip or double-fire a control step after thousands of accumulations.
    step = 0

    # --- Battery settings ---
    BATTERY_MAX = 100.0
    battery_level = 21.0
    idle_drain = 0.08 # Baseline power consumed per second
    mech_drain_coeff = 0.01 # Power drained from physical motor strain
    
    best_target_visibility = 0.0
    center_visibility_sum = 0.0
    center_offset_sum = 0.0
    vision_samples = 0
    first_seen_time: Optional[float] = None
    
    try:
        while data.time < duration:
            # --- CONTROL STEP ---
            # Only run expensive vision and network pass every N steps
            if step % control_step_freq == 0:
                renderer.update_scene(data, camera=cam_name)
                img = renderer.render()

                # 2. Process Vision
                mask = isolate_orange(img)
                vision_inputs = analyze_sections(mask)
                left, center, right = vision_inputs
                total_orange = left + center + right
                best_target_visibility = max(best_target_visibility, total_orange)
                center_visibility_sum += center
                center_offset_sum += abs(left - right)
                vision_samples += 1
                
                if first_seen_time is None and total_orange > 0.01:
                    first_seen_time = float(data.time)

                # 3. Prepare Inputs
                robot_state = get_robot_state(data)

                # Using both sin and cos gives the network a smooth, circular sense of time
                phase_inputs = [
                    2*np.sin(data.time * 2.0 * np.pi),
                    2*np.cos(data.time * 2.0 * np.pi)
                ]
                
                # 4. Network Forward Pass
                total_orange = sum(vision_inputs)

                battery_percentage = (battery_level / BATTERY_MAX) * 100
                # state + battery check
                if battery_level <= 0:
                    current_action = np.zeros(model.nu)  # No control when battery is dead
                elif target_position is not None and np.linalg.norm(data.qpos[:2] - target_position[:2]) < REACH_RADIUS:
                    current_action = np.zeros(model.nu)  # Stop control when target is reached
                elif battery_percentage < 20:
                    # AFTER — rebuild state_input with extra context, then let network decide:
                    spin_speed = 1.5
                    turn_wave = float(np.sin(data.time * spin_speed * np.pi))
                    is_searching = 1.0 if total_orange < 0.01 else 0.0

                    state_input = np.concatenate([
                        robot_state,
                        vision_inputs,
                        phase_inputs,
                        [turn_wave, is_searching]         # ← the 2 new inputs
                    ]).astype(np.float32)

                    current_action = network.forward(model, data, state_input)
                else:
                    current_action = np.zeros(model.nu)
                trajectory.append((data.qpos[0], data.qpos[1]))

            # 5. Apply Control (Hold previous action if not a control step)
            data.ctrl[:] = current_action

            # Force absolute location anchor on physical mocap space every frame
            if target_mocap_id is not None:
                data.mocap_pos[target_mocap_id] = target_position
                
            # 6. Step Physics
            mujoco.mj_step(model, data)
            step += 1
            
            # 7. Calculate battery drain (which source)
            if battery_level > 0:
                # Mechanical power: sum of |Torque * Velocity| across all motors
                mechanical_power = np.sum(np.abs(data.actuator_force * data.actuator_velocity))
                # Drain = (Idle Cost) + (Mechanical Cost)
                energy_used = (idle_drain * timestep) + (mechanical_power * mech_drain_coeff * timestep)
                battery_level -= energy_used

            current_pos = np.array(data.qpos[0:3].copy())
            total_path_length += np.linalg.norm(current_pos - last_pos)
            last_pos = current_pos

            if target_position is not None:
                planar_distance = float(np.linalg.norm(current_pos[:2] - target_position[:2]))
                min_distance_to_target = min(min_distance_to_target, planar_distance)
                if time_to_target is None and planar_distance <= REACH_RADIUS:
                    time_to_target = float(data.time)
    finally:
        if owns_renderer:
            renderer.close()

    if target_position is None:
        min_distance_to_target = float(np.linalg.norm(last_pos[:2]))

    return {
        "path_length": total_path_length,
        "trajectory": trajectory,
        "min_distance_to_target": min_distance_to_target,
        "time_to_target": time_to_target,
        "best_target_visibility": best_target_visibility,
        "mean_center_visibility": center_visibility_sum / max(1, vision_samples),
        "mean_center_offset": center_offset_sum / max(1, vision_samples),
        "first_seen_time": first_seen_time,
    }

# ============================================================================ #
#                         Define evolutionary loop                             #
# ============================================================================ #
_process_local_ctx = None


def _build_simulation_context() -> dict[str, Any]:
    """Build one isolated simulation context for a worker process."""
    world = SimpleFlatWorld()

    target_pos = TARGET_POSITIONS[0]
    target_body = world.spec.worldbody.add_body(name="orange_target", mocap=True, pos=target_pos)
    target_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.1, 0.1, 0.1],
        rgba=[1.0, 0.5, 0.0, 1.0],
    )

    world.spec.worldbody.add_camera(
        name="video_cam",
        pos=[0, -1, 10],
        xyaxes=[1, 0, 0, 0, 3, 0],
    )

    spider_core = spider()
    world.spawn(spider_core.spec, position=[0, 0, 0.1])

    model = world.spec.compile()
    data = mujoco.MjData(model)

    robot_cam_name = None
    for i in range(model.ncam):
        name = model.camera(i).name
        if "camera" in name or "core" in name:
            robot_cam_name = name
            break
    if robot_cam_name is None and model.ncam > 0:
        robot_cam_name = model.camera(0).name

    target_mocap_id = model.body("orange_target").mocapid[0]
    num_joints = len(data.qpos) - 7
    input_dim = 3 + num_joints + 3 + 2 + 2

    network = Network(
        input_size=input_dim,
        output_size=model.nu,
        hidden_size=32,
    )

    renderer = mujoco.Renderer(model, height=24, width=32)

    return {
        "model": model,
        "data": data,
        "network": network,
        "renderer": renderer,
        "robot_cam_name": robot_cam_name,
        "target_mocap_id": target_mocap_id,
        "input_dim": input_dim,
    }


def _get_process_context() -> dict[str, Any]:
    """Lazily initialize one Mujoco context per worker process."""
    global _process_local_ctx
    if _process_local_ctx is None:
        # comment
        torch.set_num_threads(1)
        worker_seed = (BASE_SEED + os.getpid()) % (2**32 - 1)
        _seed_everything(worker_seed)
        _process_local_ctx = _build_simulation_context()
    return cast(dict[str, Any], _process_local_ctx)


def _fitness_from_metrics(
    initial_pos: np.ndarray,
    final_pos: np.ndarray,
    final_z_height: float,
    target_pos_arr: np.ndarray,
    metrics: dict[str, Any],
    stage_weights: dict[str, float],
) -> float:
    distance_term = float(distance_to_target(final_pos, target_pos_arr))
    visibility_term = -float(metrics["best_target_visibility"])
    center_visibility_term = -float(metrics["mean_center_visibility"])
    centering_offset_term = float(metrics["mean_center_offset"])


    if metrics["first_seen_time"] is None:
        detection_term = 1.0
    else:
        detection_term = float(metrics["first_seen_time"] / DURATION)

    return (
        stage_weights["distance"] * distance_term
        + stage_weights["visibility"] * visibility_term
        + stage_weights["center_visibility"] * center_visibility_term
        + stage_weights["centering"] * centering_offset_term
        + stage_weights["detection"] * detection_term
    )

@ray.remote
def _evaluate_candidate(weights: np.ndarray, stage: dict[str, Any]) -> float:
    """Evaluate one candidate controller in a process-local simulation context."""
    ctx = _get_process_context()
    model = cast(mujoco.MjModel, ctx["model"])
    data = cast(mujoco.MjData, ctx["data"])
    network = cast(Network, ctx["network"])
    renderer = cast(mujoco.Renderer, ctx["renderer"])
    robot_cam_name = cast(Optional[str], ctx["robot_cam_name"])
    target_mocap_id = cast(int, ctx["target_mocap_id"])

    fill_parameters(network, torch.as_tensor(weights, dtype=torch.float32))

    total_fitness = 0.0
    stage_targets = cast(List[List[float]], stage["targets"])
    stage_weights = cast(dict[str, float], stage["weights"])

    for target_pos in stage_targets:
        mujoco.mj_resetData(model, data)
        
        target_pos_arr = np.array(target_pos)
        data.mocap_pos[target_mocap_id] = target_pos

        initial_pos = np.array(data.qpos[0:3].copy())

        metrics = run_vision_simulation(
            model,
            data,
            network=network,
            duration=DURATION,
            target_position=target_pos_arr,
            renderer=renderer,
            cam_name=robot_cam_name,
            control_step_freq=20,
            target_mocap_id=target_mocap_id
        )

        final_pos = np.array(data.qpos[0:3].copy())
        final_z_height = final_pos[2]
        total_fitness += _fitness_from_metrics(
            initial_pos=initial_pos,
            final_pos=final_pos,
            final_z_height=final_z_height,
            target_pos_arr=target_pos_arr,
            metrics=metrics,
            stage_weights=stage_weights,
        )

    return total_fitness / len(stage_targets)

def evolve(world, model, data) -> tuple[np.ndarray, int]:
    """Evolve the robot's movement using multiprocessing candidate evaluation."""
    del world, data
    console.log(f"Evolving for {BUDGET} generations with Vision Input")

    num_joints = model.nq - 7
    input_dim = 3 + num_joints + 3 + 2 + 2

    dummy_net = Network(input_size=input_dim, output_size=model.nu, hidden_size=32)
    num_params = sum(p.numel() for p in dummy_net.parameters())

    # Enforce CMA-ES minimum population size λ ≥ 4 + floor(3·ln(n)).
    # Below this threshold covariance adaptation degrades severely.
    min_lambda = 4 + int(3 * np.log(max(num_params, 2)))
    pop_size = max(POP_SIZE, min_lambda)
    # TPA (activated when num_workers > 1) requires paired candidates; odd λ
    # breaks mirrored pairs and triggers check_consistency warnings.
    if pop_size % 2 != 0:
        pop_size += 1

    
    # --- CHECK FOR PREVIOUS BRAIN ---
    weights_path = DATA / "best_weights.npy"
    if weights_path.exists():
        console.log(f"[yellow]Loading previous brain from {weights_path}... Resuming evolution![/yellow]")
        initial_guess = np.load(weights_path)
    else:
        console.log("[blue]No previous brain found. Starting from scratch.[/blue]")
        initial_guess = np.random.uniform(low=-0.5, high=0.5, size=num_params)
    param = ng.p.Array(init=initial_guess)
    
    # σ⁰ = 0.3·(b−a) = 0.3·1.0 = 0.3 for weights initialised in [−0.5, 0.5].
    # The previous value of 0.075 was 4× too small, limiting reachable solutions
    # to ±0.225 from the initial mean (see wiki/CMA-ES_Parameters.md).
    param.set_mutation(sigma=0.3)

    cma_config = ng.optimizers.ParametrizedCMA(popsize=pop_size)
    optimizer = cma_config(
        parametrization=param,
        budget=(BUDGET * pop_size),
        num_workers=pop_size,
    )

    #
    if not ray.is_initialized():
        ray.init(num_cpus=NUM_WORKERS, ignore_reinit_error=True)
        
    console.log(f"Population size: {pop_size} (requested {POP_SIZE}) | Workers: {NUM_WORKERS}")

    
    # range(BUDGET) not range(BUDGET+1): the extra iteration exhausted the
    # optimizer budget and returned POP_SIZE identical cached candidates.
    for bud in range(BUDGET):
        stage = get_curriculum_stage(bud)

        candidates = [optimizer.ask() for _ in range(pop_size)]
        fitness_futures = [_evaluate_candidate.remote(c.value, stage) for c in candidates]
        fitnesses = ray.get(fitness_futures)

        for candidate, fit in zip(candidates, fitnesses):
            optimizer.tell(candidate, fit)

        gen_best = float(np.min(fitnesses))
        console.rule(f"Budget: {bud + 1}/{BUDGET}")
        console.log(f"Stage: {stage['name']}")
        console.log(f"Best Fit (Gen): {gen_best:.4f}")

    best_ind = optimizer.provide_recommendation().value
    return best_ind, input_dim

# ============================================================================ #
#                           Main entry function                                #
# ============================================================================ #

def main():
    _seed_everything(BASE_SEED)
    mujoco.set_mjcb_control(None)

    # Initialise world
    world = SimpleFlatWorld()

    # Add Orange Target Object
    target_pos = TARGET_POSITIONS[0] # left
    target_body = world.spec.worldbody.add_body(name="orange_target", mocap=True, pos=target_pos)
    target_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.1, 0.1, 0.1],
        rgba=[1.0, 0.5, 0.0, 1.0]
    )

    # Add Global Camera for Video Recording
    world.spec.worldbody.add_camera(
        name="video_cam",
        pos=[0, -1, 10],
        xyaxes=[1, 0, 0, 0, 3, 0]
    )

    # Spawn Spider
    spider_core = spider()
    world.spawn(spider_core.spec, position=[0, 0, 0.1])

    model = world.spec.compile()
    data = mujoco.MjData(model)

    best_weights, final_input_dim = evolve(world, model, data)

    return model, data, best_weights, world, final_input_dim

if __name__ == "__main__":
    start = time.time()
    model, data, best_weights, world, input_dim = main()
    gc.disable()

    end = time.time()

    console.log(f"Evolution took {(end-start)/60:.2f} minutes")

    weights_path = DATA / "best_weights.npy"
    np.save(weights_path, best_weights)
    console.log(f"[dark_orange]Best weights saved to {weights_path}[/dark_orange]")

# ============================================================================ #
#                           Initialise world and                               #
#                           load best performer                                #
#                           for video recording                                #
# ============================================================================ #
    network = Network(
        input_size=input_dim,
        output_size=model.nu,
        hidden_size=32
    )
    fill_parameters(network, torch.Tensor(best_weights))

    # Identify robot camera
    robot_cam_name = None
    for i in range(model.ncam):
        cam_name = model.camera(i).name
        # Check for 'core' to match the spider's camera naming convention
        if ("camera" in cam_name or "core" in cam_name) and "video" not in cam_name:
            robot_cam_name = cam_name
            break

    path_to_video_folder = str(DATA / "videos")
    os.makedirs(path_to_video_folder, exist_ok=True) # Ensure folder exists

    # Reset Simulation & Target
    mujoco.mj_resetData(model, data)
    target_mocap_id = model.body("orange_target").mocapid[0]
    data.mocap_pos[target_mocap_id] = TARGET_POSITIONS[0]

    # 1. Setup separate renderer for the Robot's Vision (Low Res)
    control_renderer = mujoco.Renderer(model, height=24, width=32)

    def get_vision_control_signal(m, d, current_battery_pct):
        if robot_cam_name:
            control_renderer.update_scene(d, camera=robot_cam_name)
            img = control_renderer.render()
            mask = isolate_orange(img)
            vision_inputs = analyze_sections(mask)
        else:
            mask = np.zeros((24, 32), dtype=np.uint8) #added later
            vision_inputs = [0,0,0]

        robot_state = get_robot_state(d)

        phase_inputs = [
            2*np.sin(d.time * 2.0 * np.pi),
            2*np.cos(d.time * 2.0 * np.pi)
        ]

        #return network.forward(m, d, state)
        total_orange = sum(vision_inputs)

        # --- REPLAY LOGIC TRIGGER OVERRIDES ---
        if current_battery_pct >= 20.0:
            # Standby state strategy 2 execution
            return np.zeros(m.nu), vision_inputs, mask, "ECO STANDBY (Conserving)"
        
        spin_speed = 1.5
        turn_wave = float(np.sin(d.time * spin_speed * np.pi))
        is_searching = 1.0 if total_orange < 0.01 else 0.0

        state = np.concatenate([
                robot_state,
                vision_inputs,
                phase_inputs,
                [turn_wave, is_searching]
            ]).astype(np.float32)

        action = network.forward(m, d, state)
        state_str = "LOW BATTERY: Searching" if is_searching else "LOW BATTERY: Heading to Box"
        return action, vision_inputs, mask, state_str

# --- REPLAY BEST & RECORD VIDEO ---
    console.log("[cyan]Rendering Best Video...[/cyan]")

    # Setup VideoRecorder
    video_recorder = VideoRecorder(
        file_name="spider_vision_best",
        output_folder=path_to_video_folder
    )

    # Setup Visualization Options
    viz_options = mujoco.MjvOption()
    viz_options.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False
    viz_options.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    viz_options.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = False
    viz_options.flags[mujoco.mjtVisFlag.mjVIS_BODYBVH] = False

    # Get Camera ID ("video_cam")
    try:
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "video_cam")
    except Exception:
        camera_id = -1 # Fallback to default free camera if not found

    # Timing Variables
    fps = 30
    dt = model.opt.timestep
    # Prevent infinite loops when dt is large enough that 1/(fps*dt) < 1.
    steps_per_frame = max(1, int(round(1.0 / (fps * dt))))
    control_step_freq = 20
    current_ctrl = np.zeros(model.nu)
    render_step = 0
    
    # --- BATTERY SETTINGS FOR VIDEO ---
    BATTERY_MAX = 100.0
    battery_level = 21.0
    idle_drain = 0.08
    mech_drain_coeff = 0.01

    # Added later
    current_state_str = "IDLE"
    vis_in = [0.0, 0.0, 0.0]
    current_mask = np.zeros((24, 32), dtype=np.uint8)

    # Main Rendering Loop (Using Context Manager for safe memory handling)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        
        while data.time < DURATION:
            # INNER LOOP: Step physics N times to match Video FPS
            for _ in range(steps_per_frame):
                dist = np.linalg.norm(data.qpos[:2] - TARGET_POSITIONS[0][:2])
                bat_pct = (battery_level / BATTERY_MAX) * 100.0
                
                if battery_level <= 0:
                    current_ctrl = np.zeros(model.nu)  
                    current_state_str = "DEAD (No Battery)"
                elif dist < REACH_RADIUS:
                    current_ctrl = np.zeros(model.nu)  
                    current_state_str = "ARRIVED & CHARGING!"
                elif render_step % control_step_freq == 0:
                   current_ctrl, vis_in, current_mask, current_state_str = get_vision_control_signal(model, data, bat_pct)
                # Safely copy control array
                np.copyto(data.ctrl, current_ctrl)
                mujoco.mj_step(model, data)
                render_step += 1
                
                # Calculate battery drain for video replay
                if battery_level > 0:
                    mechanical_power = np.sum(np.abs(data.actuator_force * data.actuator_velocity))
                    # Drain = (Idle Cost) + (Mechanical Cost)
                    energy_used = (idle_drain * dt) + (mechanical_power * mech_drain_coeff * dt)
                    battery_level -= energy_used

            # OUTER LOOP: Render Frame (Once per 1/30th second)
            renderer.update_scene(
                data,
                scene_option=viz_options,
                camera=camera_id
            )
            main_frame = renderer.render().copy() # Copy to allow drawing
            
            # --- DRAW THE HUD ---
            text_color = (255, 255, 255)
            # 1. Draw Text stats
            cv2.putText(main_frame, f"State: {current_state_str}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
            cv2.putText(main_frame, f"Battery: {max(0, battery_level):.1f}%", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
            cv2.putText(main_frame, f"Vision [L/C/R]: {vis_in[0]:.2f} | {vis_in[1]:.2f} | {vis_in[2]:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
            
            # 2. Draw Robot's Camera (Picture-in-Picture)
            mask_rgb = cv2.cvtColor(current_mask, cv2.COLOR_GRAY2RGB)
            pip_size = (160, 120)
            pip_frame = cv2.resize(mask_rgb, pip_size, interpolation=cv2.INTER_NEAREST)

            h, w, _ = main_frame.shape
            main_frame[h-pip_size[1]-10:h-10, w-pip_size[0]-10:w-10] = pip_frame # Place in bottom right corner
            cv2.putText(main_frame, "Robot POV", (w-pip_size[0]-10, h-pip_size[1]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            
            #video_recorder.write(frame=renderer.render())
            video_recorder.write(frame=main_frame)

        # Finish Video
        video_recorder.release()
        console.log(f"[dark_orange]Video rendering complete. Saved to {path_to_video_folder}[/dark_orange]")
        
    control_renderer.close()

# ============================================================================ #
#                           Plotting the Trajectory                            #
# ============================================================================ #
    console.log("[cyan]Generating Trajectory Plot...[/cyan]")

    # Pick one target position to test on (e.g., the first one)
    test_target = TARGET_POSITIONS[0]
    mujoco.mj_resetData(model, data)
    data.mocap_pos[target_mocap_id] = test_target

    # Run the simulation once more to get the path
    metrics = run_vision_simulation(
        model,
        data,
        network=network,
        duration=DURATION,
        target_position=np.asarray(test_target),
        renderer=None, # No need to render video for this
        cam_name=robot_cam_name,
        control_step_freq=20,
        target_mocap_id=target_mocap_id
    )

    # Extract X and Y coordinates
    path = metrics["trajectory"]
    x_coords = [p[0] for p in path]
    y_coords = [p[1] for p in path]

    # Create the plot
    plt.figure(figsize=(8, 8))

    # Plot the robot's starting position
    plt.plot(x_coords[0], y_coords[0], 'go', markersize=10, label='Start')

    # Plot the Target position
    plt.plot(test_target[0], test_target[1], 'r*', markersize=15, label='Target')

    # Plot the actual path
    plt.plot(x_coords, y_coords, 'b-', linewidth=2, label='Robot Path')

    plt.title(f"Robot Trajectory Map (Fitness: {args.fitness})")
    plt.xlabel("X Position (meters)")
    plt.ylabel("Y Position (meters)")
    plt.legend()
    plt.grid(True)

    # Save the plot next to your videos
    plot_path = os.path.join(path_to_video_folder, f"trajectory_{args.fitness}.png")
    plt.savefig(plot_path)
    plt.close()
    console.log(f"[dark_orange]Trajectory map saved to {plot_path}[/dark_orange]")
    os._exit(0)
