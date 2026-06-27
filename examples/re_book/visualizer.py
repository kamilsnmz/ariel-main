# ============================= Imports ============================= #
# Third-party libraries
import mujoco
import numpy as np
from mujoco import viewer
from pathlib import Path
import sys
import time
import torch

# Controller imports
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ARIEL — robot bodies
from ariel.body_phenotypes.robogen_lite.prebuilt_robots.spider import spider

# ARIEL — simulation environments
from ariel.simulation.environments import SimpleFlatWorld, OlympicArena, SimpleTiltedWorld

# ============================= Create new world =========================== #
# Always reset the control callback before building a new simulation.
mujoco.set_mjcb_control(None)

# Create the world
world = SimpleFlatWorld()
# =============================== Sprawn robots ============================== #

# Spawn the robot at the origin
spider_core = spider()
world.spawn(spider_core.spec,position=[0,0,0])

# Gecko for testing
# gecko_core = gecko()
# world.spawn(gecko_core.spec, position=[0, 1, 0.1])


# =============================== Target ============================== #
# Charging station
target_pos = np.array([1.0, -2.0, 0.01], dtype=float) # minus y = robot's visual front

target_body = world.spec.worldbody.add_body(name="charging_station",
                                                mocap=True,
                                                pos=target_pos)

base_half_width = 0.125
base_half_height = 0.0125
lower_collar_radius = 0.105
upper_collar_radius = 0.085
cone_bottom_z = 0.07
cone_height = 0.40
bottom_radius = 0.095
top_radius = 0.025

# Base platform
target_body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[base_half_width, base_half_width, base_half_height],
    pos=[0, 0, base_half_height],  # x, y, z
    rgba=[0.02, 0.025, 0.02, 1.0], # dark gray base
)

target_body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
    size=[lower_collar_radius, 0.015],
    pos=[0, 0, 0.04],
    rgba=[0.035, 0.04, 0.035, 1.0],
)

target_body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
    size=[upper_collar_radius, 0.008],
    pos=[0, 0, 0.062],
    rgba=[0.015, 0.018, 0.015, 1.0],
)

# Cone body
segments = 24
segment_height = cone_height / segments

for i in range(segments):
    z = cone_bottom_z + (i + 0.5) * segment_height
    t = (z - cone_bottom_z) / cone_height
    radius = bottom_radius + (top_radius - bottom_radius) * t

    if 0.17 <= t <= 0.32 or 0.52 <= t <= 0.66:
        rgba = [0.94, 0.94, 0.88, 1.0]
    else:
        rgba = [1.0, 0.12, 0.04, 1.0]

    target_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, segment_height / 2],
        pos=[0, 0, z],
        rgba=rgba,
    )

target_body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[0.028, 0.003, 0.012],
    pos=[0, -0.086, 0.17],
    rgba=[0.95, 0.92, 0.86, 1.0],
)
target_body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[0.018, 0.004, 0.006],
    pos=[0, -0.089, 0.17],
    rgba=[0.45, 0.45, 0.42, 1.0],
)

# =============================== Add a camera ============================== #
world.spec.worldbody.add_camera(
        name="video_cam",
        # pos: camera's x, y, z position in world coordinates
        # (minus y = forward to the robot's travel direction)
        pos=[3.2, -0.5, 1.4],
        xyaxes=[0.1544, 0.988, 0.0, -0.3557, 0.0556, 0.9329],

        # xyaxes: camera's local X and Y axes in world coordinates
        # xyaxes = [x_axis_x, x_axis_y, x_axis_z, 
        #           y_axis_x, y_axis_y, y_axis_z]
        # x_axis: which world direction appears horizontally across the image.
        # y_axis: which world direction appears vertically across the image.

    )

# =============================== Mujoco Setup ============================== #
# Compile into a MuJoCo model and initialization data
model = world.spec.compile()
data = mujoco.MjData(model)

print(f"Number of actuators (joints): {model.nu}")
print(f"Number of dof: {model.nv}")

# =============================== Basic Controller Setup ============================== #
mujoco.mj_forward(model, data)

target_mocap_id = model.body("charging_station").mocapid[0]
data.mocap_pos[target_mocap_id] = target_pos
mujoco.mj_forward(model, data)

with viewer.launch_passive(model=model, data=data) as v:
    current_action = np.zeros(model.nu)
    step = 0
    control_step_freq = 50

    while v.is_running():
        if step % control_step_freq == 0:
            # set current_action here
            current_action = np.zeros(model.nu)

        data.ctrl[:] = current_action
        data.mocap_pos[target_mocap_id] = target_pos

        mujoco.mj_step(model, data)
        v.sync()
        step += 1
        time.sleep(model.opt.timestep)