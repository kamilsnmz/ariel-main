# Standard libraries
import gc
import random
import warnings
from pathlib import Path
import time
import os
import cv2
import multiprocessing as mp
from typing import Optional, Any, cast
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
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

# Network imports
import torch
from torch import nn

# Learner
import nevergrad as ng

# Local libraries
from concurrent.futures import ProcessPoolExecutor
from ariel.simulation.environments import SimpleFlatWorld
from ariel.body_phenotypes.robogen_lite.prebuilt_robots.spider import spider
from ariel.simulation.controllers.utils.data_get import get_state_from_data as get_robot_state
from ariel.utils.renderers import VideoRecorder
from ariel.simulation.tasks.targeted_locomotion import (
    fitness_direct_path,
    distance_to_target,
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
    
def _init_worker(base_seed: int) -> None:
    global _process_local_ctx
    torch.set_num_threads(1)
    worker_seed = (base_seed + os.getpid()) % (2**32 - 1)
    _seed_everything(worker_seed)
    _process_local_ctx = _build_simulation_context()

#1. Defined 3 target positions to prevent overfitting
TARGET_POSITIONS = [
    [-0.5, -2.0, 0.1],  # front-left
    [ 0.0, -2.0, 0.1],  # front-center
    [ 0.5, -2.0, 0.1],  # front-right

    [ 0.0,  2.0, 0.1],  # back-center
    [-0.5,  2.0, 0.1],  # back-left
    [ 0.5,  2.0, 0.1],  # back-right
]

MODES = ["SEARCH", "APPROACH"]

VISION_VISIBLE_THRESH = 0.01
EARLY_CHECK_EVERY = 50
STALL_CHECK_EVERY = 1000
STALL_DIST_EPS = 0.02
MAX_DRIFT_DISTANCE = 5.0
MAX_TIME_WITHOUT_SEEING = 40.0

# Global constants
# Get file name and location to create data save folder.
SCRIPT_NAME = __file__.split("/")[-1][:-3]
CWD = Path.cwd()
DATA = Path(CWD / "__data__" / SCRIPT_NAME)
DATA.mkdir(exist_ok=True, parents=True)

LOGS = DATA / "logs"
PLOTS = DATA / "plots"
VIDEOS = DATA / "videos"

LOGS.mkdir(exist_ok=True, parents=True)
PLOTS.mkdir(exist_ok=True, parents=True)
VIDEOS.mkdir(exist_ok=True, parents=True)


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
    lower_orange = np.array([0, 50, 50])
    upper_orange = np.array([40, 255, 255])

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

def get_visible_and_alpha(vision_inputs, eps: float = 1e-6):
    left, center, right = vision_inputs
    total = left + center + right

    visible = total > VISION_VISIBLE_THRESH
    if not visible:
        return False, None

    alpha_proxy = (right - left) / max(total, eps)
    alpha_proxy = float(np.clip(alpha_proxy, -1.0, 1.0))
    return True, alpha_proxy

def build_search_input(data, vision_inputs):
    robot_state = get_robot_state(data)
    phase_inputs = [
        2 * np.sin(data.time * 2.0 * np.pi),
        2 * np.cos(data.time * 2.0 * np.pi),
    ]
    aux = [0.0, -1.0]
    return np.concatenate([
        robot_state,
        vision_inputs,
        phase_inputs,
        aux,
    ]).astype(np.float32)


def build_approach_input(data, vision_inputs):
    robot_state = get_robot_state(data)
    phase_inputs = [
        2 * np.sin(data.time * 2.0 * np.pi),
        2 * np.cos(data.time * 2.0 * np.pi),
    ]
    aux = [0.0, 0.0]
    return np.concatenate([
        robot_state,
        vision_inputs,
        phase_inputs,
        aux,
    ]).astype(np.float32)
# ============================================================================ #
#                     Replay FSM / HUD helper functions                        #
# ============================================================================ #

APPROACH_ENTER_TOTAL = 0.008
APPROACH_EXIT_TOTAL  = 0.003
APPROACH_ENTER_CENTER = 0.005
APPROACH_EXIT_CENTER  = 0.002

def update_replay_fsm(current_state: str, vision_inputs, dist: float) -> str:
    if dist < REACH_RADIUS:
        return "ARRIVED"
    
    left, center, right = vision_inputs
    total = left + center + right

    if current_state == "SEARCH":
        if total > APPROACH_ENTER_TOTAL or center > APPROACH_ENTER_CENTER:
            return "APPROACH"
        return "SEARCH"

    if current_state == "APPROACH":
        if total < APPROACH_EXIT_TOTAL and center < APPROACH_EXIT_CENTER:
            return "SEARCH"
        return "APPROACH"

    return "SEARCH"


def draw_hud(frame, state_str, battery_level, vis_in, current_mask):
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (440, 112), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    text_color = (255, 255, 255)
    cv2.putText(frame, f"State: {state_str}", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, text_color, 2)
    cv2.putText(frame, f"Battery: {max(0, battery_level):.1f}%", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.70, text_color, 2)
    cv2.putText(frame, f"Vision [L/C/R]: {vis_in[0]:.2f} | {vis_in[1]:.2f} | {vis_in[2]:.2f}", (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.65, text_color, 2)

    mask_rgb = cv2.cvtColor(current_mask, cv2.COLOR_GRAY2RGB)
    pip_size = (160, 120)
    pip_frame = cv2.resize(mask_rgb, pip_size, interpolation=cv2.INTER_NEAREST)

    h, w, _ = frame.shape
    x0 = w - pip_size[0] - 10
    y0 = h - pip_size[1] - 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 4, y0 - 24), (x0 + pip_size[0] + 4, y0 + pip_size[1] + 4), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    frame[y0:y0 + pip_size[1], x0:x0 + pip_size[0]] = pip_frame
    cv2.putText(frame, "Robot POV", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
    return frame

# ============================================================================ #
#                  Custom simulation runner with camera                        #
# ============================================================================ #

def run_vision_simulation(model,
                          data,
                          networks: dict[str, Network],
                          duration: int,
                          target_position: Optional[np.ndarray] = None,
                          renderer=None,
                          cam_name=None,
                          control_step_freq=50,
                          target_mocap_id=None,
                          log_data: bool = False,
                          ):
    """Custom runner that processes vision."""

    replay_rows = []
    
    # Setup Renderer if not passed (creates a new context)
    owns_renderer = renderer is None
    if renderer is None:
        renderer = mujoco.Renderer(model, height=24, width=32)

    timestep = model.opt.timestep

    # Initialize control placeholder
    current_action = np.zeros(model.nu)
    fsm_state = "SEARCH"

    last_pos = np.array(data.qpos[0:3].copy())
    total_path_length = 0.0
    min_distance_to_target = float("inf")
    time_to_target: Optional[float] = None
    
    trajectory = []
    step = 0
    last_progress_pos = np.array(data.qpos[:2].copy())
    last_seen_step = 0

    # --- Battery settings ---
    BATTERY_MAX = 100.0
    battery_level = 20.1
    idle_drain = 0.08 # Baseline power consumed per second
    mech_drain_coeff = 0.01 # Power drained from physical motor strain
    
    best_target_visibility = 0.0
    center_visibility_sum = 0.0
    center_offset_sum = 0.0
    vision_samples = 0
    first_seen_time: Optional[float] = None
    alpha_abs_sum = 0.0
    alpha_samples = 0
    last_visible_alpha = None
    
    try:
        while data.time < duration:
            # --- CONTROL STEP ---
            # Only run expensive vision and network pass every N steps
            if step % control_step_freq == 0:
                renderer.update_scene(data, camera=cam_name)
                img = renderer.render()

                mask = isolate_orange(img)
                vision_inputs = analyze_sections(mask)
                left, center, right = vision_inputs
                total_orange = left + center + right
                best_target_visibility = max(best_target_visibility, total_orange)
                center_visibility_sum += center
                center_offset_sum += abs(left - right)
                vision_samples += 1
                visible_now, alpha_now = get_visible_and_alpha(vision_inputs)
                
                if visible_now and alpha_now is not None:
                    alpha_abs_sum += abs(alpha_now)
                    alpha_samples += 1
                    last_visible_alpha = float(alpha_now)
                    last_seen_step = step

                if first_seen_time is None and total_orange > 0.01:
                    first_seen_time = float(data.time)

                battery_percentage = (battery_level / BATTERY_MAX) * 100

                if battery_level <= 0:
                    current_action = np.zeros(model.nu)
                elif target_position is not None and np.linalg.norm(data.qpos[:2] - target_position[:2]) < REACH_RADIUS:
                    current_action = np.zeros(model.nu)
                elif battery_percentage >= 20:
                    current_action = np.zeros(model.nu)
                else:
                    dist = np.linalg.norm(data.qpos[:2] - target_position[:2])
                    fsm_state = update_replay_fsm(fsm_state, vision_inputs, dist)

                    if fsm_state == "SEARCH":
                        state_input = build_search_input(data, vision_inputs)
                        current_action = networks["SEARCH"].forward(model, data, state_input)
                    else:
                        state_input = build_approach_input(data, vision_inputs)
                        current_action = networks["APPROACH"].forward(model, data, state_input)
                    
                if fsm_state == "SEARCH":
                    fsm_state_num = 0
                elif fsm_state == "APPROACH":
                    fsm_state_num = 1
                else:
                    fsm_state_num = 2

                if log_data:
                    replay_rows.append({
                        "t": float(data.time),
                        "x": float(data.qpos[0]),
                        "y": float(data.qpos[1]),
                        "fsm_state": fsm_state,
                        "fsm_state_num": fsm_state_num,
                        "left_orange": float(left),
                        "center_orange": float(center),
                        "right_orange": float(right),
                        "total_orange": float(total_orange),
                        "battery_level": float(battery_level),
                    })
                trajectory.append((data.qpos[0], data.qpos[1]))

            # 5. Apply Control (Hold previous action if not a control step)
            data.ctrl[:] = current_action

            # Force absolute location anchor on physical mocap space every frame
            if target_mocap_id is not None:
                data.mocap_pos[target_mocap_id] = target_position
                
            # 6. Step Physics
            mujoco.mj_step(model, data)
            step += 1
            
            # 7. Calculate battery drain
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
                    
            # EARLY STOPPING CHECKS
                if step % EARLY_CHECK_EVERY == 0:
                    # 1. Success: reached target
                    if planar_distance <= REACH_RADIUS:
                        break

                    # 2. Failure: drifted too far away
                    if planar_distance > MAX_DRIFT_DISTANCE:
                        break

                    # 3. Failure: target not seen for too long
                    if best_target_visibility > 0.0:
                        unseen_time = (step - last_seen_step) * timestep
                        if unseen_time > MAX_TIME_WITHOUT_SEEING:
                            break

                    # 4. Stall detection
                    if step % STALL_CHECK_EVERY == 0:
                        if np.linalg.norm(current_pos[:2] - last_progress_pos) < STALL_DIST_EPS:
                            break
                        last_progress_pos = current_pos[:2].copy()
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
        "mean_abs_alpha": alpha_abs_sum / max(1, alpha_samples),
        "last_visible_alpha": last_visible_alpha,
        "replay_rows": replay_rows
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

    networks = {
        "SEARCH": Network(input_size=input_dim, output_size=model.nu, hidden_size=32),
        "APPROACH": Network(input_size=input_dim, output_size=model.nu, hidden_size=32),
    }

    renderer = mujoco.Renderer(model, height=24, width=32)

    return {
        "model": model,
        "data": data,
        "networks": networks,
        "renderer": renderer,
        "robot_cam_name": robot_cam_name,
        "target_mocap_id": target_mocap_id,
        "input_dim": input_dim,
    }

def _get_process_context() -> dict[str, Any]:
    global _process_local_ctx
    if _process_local_ctx is None:
        raise RuntimeError("Worker context not initialized")
    return cast(dict[str, Any], _process_local_ctx)

def _fitness_from_metrics(
        mode: str,
        initial_pos: np.ndarray,
        final_pos: np.ndarray,
        target_pos_arr: np.ndarray,
        metrics: dict[str, Any],
    ) -> float:

        visibility_term = -float(metrics["best_target_visibility"])

        if metrics["first_seen_time"] is None:
            detection_term = 1.0
        else:
            detection_term = float(metrics["first_seen_time"] / DURATION)

        if mode == "SEARCH":
            # Penalize only the translational drift (X, Y change)
            translational_drift = float(np.linalg.norm(final_pos[:2] - initial_pos[:2]))
            
            return (0.60 * visibility_term
                    + 0.30 * detection_term
                    + 0.10 * translational_drift)
            
            
        else:  # APPROACH
            return float(
                distance_to_target(final_pos, target_pos_arr)
                + 0.25 * fitness_direct_path(
                    initial_pos=initial_pos,
                    final_pos=final_pos,
                    target_pos=target_pos_arr,
                    total_path_length=float(metrics["path_length"]),
                ),
            )

def _evaluate_candidate(task: tuple[np.ndarray, str, list[list[float]]]) -> float:
    """Evaluate one candidate controller in a process-local simulation context."""
    weights, mode, targets = task
    ctx = _get_process_context()
    model = cast(mujoco.MjModel, ctx["model"])
    data = cast(mujoco.MjData, ctx["data"])
    networks = cast(dict[str, Network], ctx["networks"])
    renderer = cast(mujoco.Renderer, ctx["renderer"])
    robot_cam_name = cast(Optional[str], ctx["robot_cam_name"])
    target_mocap_id = cast(int, ctx["target_mocap_id"])

    fill_parameters(networks[mode], torch.as_tensor(weights, dtype=torch.float32))

    total_fitness = 0.0

    for target_pos in targets:
        mujoco.mj_resetData(model, data)
        target_pos_arr = np.array(target_pos)
        data.mocap_pos[target_mocap_id] = target_pos

        initial_pos = np.array(data.qpos[0:3].copy())

        metrics = run_vision_simulation(
            model,
            data,
            networks=networks,
            duration=DURATION,
            target_position=target_pos_arr,
            renderer=renderer,
            cam_name=robot_cam_name,
            control_step_freq=50,
            target_mocap_id=target_mocap_id,
        )

        final_pos = np.array(data.qpos[0:3].copy())
        
        total_fitness += _fitness_from_metrics(
            initial_pos=initial_pos,
            final_pos=final_pos,
            target_pos_arr=target_pos_arr,
            metrics=metrics,
            mode=mode,
        )

    return total_fitness / len(targets)

def evolve(world, model, data) -> tuple[dict[str, np.ndarray], int, list[dict[str, Any]]]:
    """Evolve the robot's movement using multiprocessing candidate evaluation."""
    history_rows: list[dict[str, Any]] = []
    num_joints = len(data.qpos) - 7
    del world, data
    console.log(f"Evolving for {BUDGET} generations with Vision FSM")

    input_dim = 3 + num_joints + 3 + 2 + 2

    dummy_net = Network(input_size=input_dim, output_size=model.nu, hidden_size=32)
    num_params = sum(p.numel() for p in dummy_net.parameters())

    min_lambda = 4 + int(3 * np.log(max(num_params, 2)))
    pop_size = max(POP_SIZE, min_lambda)
    if pop_size % 2 != 0:
        pop_size += 1

    targets_by_mode = {
        "SEARCH": [
            [0.0,  2.0, 0.1],   # back-center
            [-0.5, 2.0, 0.1],   # back-left
            [0.5,  2.0, 0.1],   # back-right
        ],
        "APPROACH": TARGET_POSITIONS,
    }

    best_weights: dict[str, np.ndarray] = {}

    console.log(f"Population size: {pop_size} (requested {POP_SIZE}) | Workers: {NUM_WORKERS}")

    with ProcessPoolExecutor(
        max_workers=NUM_WORKERS,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(BASE_SEED,),
    ) as executor:
        for mode in MODES:
            console.rule(f"Training {mode}")

            weights_path = DATA / f"best_weights_{mode.lower()}.npy"
            if weights_path.exists():
                initial_guess = np.load(weights_path)
            else:
                initial_guess = np.random.uniform(low=-0.5, high=0.5, size=num_params)

            param = ng.p.Array(init=initial_guess)
            param.set_mutation(sigma=0.3)

            cma_config = ng.optimizers.ParametrizedCMA(popsize=pop_size)
            optimizer = cma_config(
                parametrization=param,
                budget=(BUDGET * pop_size),
                num_workers=pop_size,
            )

            for bud in range(BUDGET):
                candidates = [optimizer.ask() for _ in range(pop_size)]
                tasks = [(c.value, mode, targets_by_mode[mode]) for c in candidates]
                fitnesses = list(executor.map(_evaluate_candidate, tasks))

                for candidate, fit in zip(candidates, fitnesses):
                    optimizer.tell(candidate, fit)

                gen_best = float(np.min(fitnesses))
                gen_mean = float(np.mean(fitnesses))
                gen_std = float(np.std(fitnesses))
                evaluations = (bud + 1) * pop_size
                
                history_rows.append({
                    "seed": BASE_SEED,
                    "mode": mode,
                    "generation": bud + 1,
                    "evaluations": evaluations,
                    "best_fitness": gen_best,
                    "mean_fitness": gen_mean,
                    "std_fitness": gen_std,
                })
                                
                console.rule(f"{mode} | Budget: {bud + 1}/{BUDGET}")
                console.log(f"Best Fit (Gen): {gen_best:.4f}")

            best_weights[mode] = optimizer.provide_recommendation().value
            np.save(weights_path, best_weights[mode])

    return best_weights, input_dim, history_rows

def plot_fsm_and_vision(df, out_path):
    fig, ax1 = plt.subplots(figsize=(12, 5))

    ax1.plot(df["t"], df["total_orange"], label="Total orange", linewidth=2)
    ax1.plot(df["t"], df["center_orange"], label="Center orange", linewidth=1.8, alpha=0.9)
    ax1.plot(df["t"], df["left_orange"], label="Left orange", linewidth=1.2, alpha=0.6)
    ax1.plot(df["t"], df["right_orange"], label="Right orange", linewidth=1.2, alpha=0.6)
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Orange pixel fraction")
    ax1.set_title("Target visibility and FSM state")
    ax1.grid(True, alpha=0.3)

    search_mask = df["fsm_state_num"] == 0
    approach_mask = df["fsm_state_num"] == 1

    ax1.fill_between(df["t"], 0, 1, where=search_mask,
                     transform=ax1.get_xaxis_transform(),
                     alpha=0.08, color="red", label="SEARCH")
    ax1.fill_between(df["t"], 0, 1, where=approach_mask,
                     transform=ax1.get_xaxis_transform(),
                     alpha=0.08, color="green", label="APPROACH")

    ax1.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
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

    best_weights, final_input_dim, history_rows = evolve(world, model, data)

    history_df = pd.DataFrame(history_rows)
    history_csv = LOGS / f"fitness_history_seed_{BASE_SEED}.csv"
    history_df.to_csv(history_csv, index=False)

    return model, data, best_weights, world, final_input_dim

if __name__ == "__main__":
    start = time.time()
    model, data, best_weights, world, input_dim = main()
    gc.disable()

    end = time.time()

    console.log(f"Evolution took {(end-start)/60:.2f} minutes")
    summary_rows = []

# ============================================================================ #
#                           Initialise world and                               #
#                           load best performer                                #
#                           for video recording                                #
# ============================================================================ #
    networks = {
        "SEARCH": Network(input_size=input_dim, output_size=model.nu, hidden_size=32),
        "APPROACH": Network(input_size=input_dim, output_size=model.nu, hidden_size=32),
    }
    for mode in MODES:
        fill_parameters(networks[mode], torch.Tensor(best_weights[mode]))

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

    def record_scenario(
        scenario_name: str,
        target_position: list[float],
        model,
        data,
        networks,
        robot_cam_name,
        target_mocap_id,
        path_to_video_folder,
    ):
        console.log(f"[cyan]Rendering scenario: {scenario_name}[/cyan]")

        mujoco.mj_resetData(model, data)
        data.mocap_pos[target_mocap_id] = target_position

        video_recorder = VideoRecorder(
            file_name=f"spider_vision_{scenario_name}",
            output_folder=path_to_video_folder
        )

        viz_options = mujoco.MjvOption()
        viz_options.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False
        viz_options.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
        viz_options.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = False
        viz_options.flags[mujoco.mjtVisFlag.mjVIS_BODYBVH] = False

        try:
            camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "video_cam")
        except Exception:
            camera_id = -1

        fps = 30
        dt = model.opt.timestep
        steps_per_frame = max(1, int(round(1.0 / (fps * dt))))
        control_step_freq = 50

        current_ctrl = np.zeros(model.nu)
        render_step = 0

        BATTERY_MAX = 100.0
        battery_level = 20.1
        idle_drain = 0.08
        mech_drain_coeff = 0.01

        current_state_str = "ECO STANDBY (Conserving)"
        current_fsm_state = "SEARCH"
        vis_in = [0.0, 0.0, 0.0]
        current_mask = np.zeros((24, 32), dtype=np.uint8)

        control_renderer = mujoco.Renderer(model, height=24, width=32)

        with mujoco.Renderer(model, height=480, width=640) as renderer:
            while data.time < DURATION:
                for _ in range(steps_per_frame):
                    bat_pct = (battery_level / BATTERY_MAX) * 100.0

                    if render_step % control_step_freq == 0:
                        if robot_cam_name:
                            control_renderer.update_scene(data, camera=robot_cam_name)
                            img = control_renderer.render()
                            current_mask = isolate_orange(img)
                            vis_in = analyze_sections(current_mask)
                        else:
                            current_mask = np.zeros((24, 32), dtype=np.uint8)
                            vis_in = [0.0, 0.0, 0.0]

                        dist = np.linalg.norm(data.qpos[:2] - data.mocap_pos[target_mocap_id][:2])

                        if battery_level <= 0:
                            current_ctrl = np.zeros(model.nu)
                            current_state_str = "DEAD (No Battery)"
                        elif bat_pct >= 20.0:
                            current_ctrl = np.zeros(model.nu)
                            current_state_str = "ECO STANDBY (Conserving)"
                        else:
                            current_fsm_state = update_replay_fsm(current_fsm_state, vis_in, dist)

                            if current_fsm_state == "ARRIVED":
                                current_ctrl = np.zeros(model.nu)
                                current_state_str = "ARRIVED & CHARGING!"
                            elif current_fsm_state == "SEARCH":
                                state_input = build_search_input(data, vis_in)
                                current_ctrl = networks["SEARCH"].forward(model, data, state_input)
                                current_state_str = "SEARCHING"
                            else:
                                state_input = build_approach_input(data, vis_in)
                                current_ctrl = networks["APPROACH"].forward(model, data, state_input)
                                current_state_str = "APPROACHING"

                    np.copyto(data.ctrl, current_ctrl)
                    data.mocap_pos[target_mocap_id] = target_position
                    mujoco.mj_step(model, data)
                    render_step += 1

                    if battery_level > 0:
                        mechanical_power = np.sum(np.abs(data.actuator_force * data.actuator_velocity))
                        energy_used = (idle_drain * dt) + (mechanical_power * mech_drain_coeff * dt)
                        battery_level -= energy_used

                renderer.update_scene(
                    data,
                    scene_option=viz_options,
                    camera=camera_id
                )
                main_frame = renderer.render().copy()
                main_frame = draw_hud(main_frame, current_state_str, battery_level, vis_in, current_mask)
                video_recorder.write(frame=main_frame)

                dist = np.linalg.norm(data.qpos[:2] - data.mocap_pos[target_mocap_id][:2])
                if dist < REACH_RADIUS and data.time > 2.0:
                    break

        control_renderer.close()
        video_recorder.release()
        console.log(f"[dark_orange]Finished scenario: {scenario_name}[/dark_orange]")

    # --- REPLAY BEST & RECORD VIDEO ---
    scenarios = {
        "front_left":  [-0.5, -2.0, 0.1],
        "front_center": [0.0, -2.0, 0.1],
        "front_right":  [0.5, -2.0, 0.1],
        "back_left":   [-0.5,  2.0, 0.1],
        "back_center": [ 0.0,  2.0, 0.1],
        "back_right":  [ 0.5,  2.0, 0.1],
    }

    for scenario_name, target_position in scenarios.items():
        record_scenario(
            scenario_name=scenario_name,
            target_position=target_position,
            model=model,
            data=data,
            networks=networks,
            robot_cam_name=robot_cam_name,
            target_mocap_id=target_mocap_id,
            path_to_video_folder=path_to_video_folder,
        )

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
        networks=networks,
        duration=DURATION,
        target_position=np.asarray(test_target),
        renderer=None,
        cam_name=robot_cam_name,
        control_step_freq=50,
        target_mocap_id=target_mocap_id,
        log_data=True,
    )
    
    summary_rows.append({
        "seed": BASE_SEED,
        "target_x": float(test_target[0]),
        "target_y": float(test_target[1]),
        "min_distance_to_target": float(metrics["min_distance_to_target"]),
        "time_to_target": (
            float(metrics["time_to_target"])
            if metrics["time_to_target"] is not None else np.nan
        ),
        "path_length": float(metrics["path_length"]),
        "best_target_visibility": float(metrics["best_target_visibility"]),
    })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = LOGS / f"seed_summary_{BASE_SEED}.csv"
    summary_df.to_csv(summary_csv, index=False)
    
    replay_df = pd.DataFrame(metrics["replay_rows"])
    replay_csv = LOGS / f"best_replay_seed_{BASE_SEED}.csv"
    replay_df.to_csv(replay_csv, index=False)

    if replay_df.empty:
        raise RuntimeError("Replay log is empty. No trajectory data was recorded.")
    
    plt.figure(figsize=(8, 8))

    plt.plot(replay_df["x"].iloc[0], replay_df["y"].iloc[0], 'go', markersize=10, label='Start')
    plt.plot(test_target[0], test_target[1], 'r*', markersize=15, label='Target')

    search_df = replay_df[replay_df["fsm_state_num"] == 0]
    approach_df = replay_df[replay_df["fsm_state_num"] == 1]

    if not search_df.empty:
        plt.plot(search_df["x"], search_df["y"], color="red", linewidth=2, label="SEARCH")
    if not approach_df.empty:
        plt.plot(approach_df["x"], approach_df["y"], color="green", linewidth=2, label="APPROACH")

    plt.title("Robot Trajectory Map (Vision FSM)")
    plt.xlabel("X Position (meters)")
    plt.ylabel("Y Position (meters)")
    plt.legend()
    plt.grid(True)

    plot_path = PLOTS / f"trajectory_vision_fsm_seed_{BASE_SEED}.png"
    plt.savefig(plot_path)
    plt.close()
    console.log(f"[dark_orange]Trajectory map saved to {plot_path}[/dark_orange]")
    
    plot_fsm_and_vision(
        replay_df,
        PLOTS / f"fsm_vision_seed_{BASE_SEED}.png"
    )
    
    os._exit(0)