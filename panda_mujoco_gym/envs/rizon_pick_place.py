from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL", "glfw"))

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"
XML_PATH = ASSET_DIR / "rizon_pick_and_place.xml"

DEFAULT_CAMERA_CONFIG = {
    "distance": 2.5,
    "azimuth": 135.0,
    "elevation": -20.0,
    "lookat": np.array([0.45, 0.0, 0.25], dtype=float),
}


def _name_id(model: mujoco.MjModel, objtype, name: str) -> int:
    idx = mujoco.mj_name2id(model, objtype, name)
    if idx < 0:
        raise ValueError(f"MuJoCo object not found: {name}")
    return int(idx)


def _joint_qpos_addr(model: mujoco.MjModel, name: str) -> int:
    jid = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.jnt_qposadr[jid])


def _joint_dof_addr(model: mujoco.MjModel, name: str) -> int:
    jid = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.jnt_dofadr[jid])


def _site_quat(model: mujoco.MjModel, data: mujoco.MjData, site_id: int) -> np.ndarray:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site_id])
    return quat


def _mat_to_euler_zyx(mat_flat: np.ndarray) -> np.ndarray:
    # Minimal dependency-free euler approximation for observation only.
    R = np.asarray(mat_flat, dtype=float).reshape(3, 3)
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0.0
    return np.array([x, y, z], dtype=np.float32)


class FlexivRizonPickAndPlaceEnv(gym.Env):
    """
    Panda-mujoco-gym style env with Flexiv Rizon 4s.

    It intentionally follows the original Panda pick-and-place API/logic:
      - action = [dx, dy, dz, gripper]
      - pos_ctrl *= 0.05
      - pos_ctrl += current_ee_position
      - fixed initial EE orientation
      - one object named obj with obj_site
      - red target site visualized like original Panda env
      - observation dict: observation / achieved_goal / desired_goal

    This is for environment checking first, not for guaranteed task success with random actions.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    ARM_JOINT_NAMES = [f"_joint{i}" for i in range(1, 8)]
    ARM_ACT_NAMES = [f"act_joint{i}" for i in range(1, 8)]
    GRIPPER_JOINT_NAME = "_finger_width_joint"
    GRIPPER_ACT_NAME = "act_gripper"
    EE_SITE_NAME = "ee_site"
    OBJ_SITE_NAME = "obj_site"
    OBJ_JOINT_NAME = "obj_joint"
    TARGET_SITE_NAME = "target"
    MOCAP_BODY_NAME = "panda_mocap"

    ACTION_SCALE = 0.05
    GRIPPER_SCALE = 0.2
    OPEN_WIDTH = 0.10
    DISTANCE_THRESHOLD = 0.05

    # Panda-style env keeps the task in a compact reachable region.
    # This prevents random action accumulation from dragging the Rizon arm into impossible poses.
    WORKSPACE_LOW = np.array([0.35, -0.30, 0.02], dtype=np.float64)
    WORKSPACE_HIGH = np.array([0.85, 0.30, 0.60], dtype=np.float64)

    def __init__(
        self,
        render_mode: str | None = None,
        reward_type: str = "sparse",
        n_substeps: int = 20,
        fixed_task: bool = True,
        seed: int = 42,
        width: int = 128,
        height: int = 128,
        camera_name: str = "watching",
        goal_xy_range: float = 0.20,
        obj_xy_range: float = 0.16,
        goal_x_offset: float = 0.15,
        goal_z_range: float = 0.18,
    ):
        super().__init__()
        assert reward_type in ("sparse", "dense")
        self.render_mode = render_mode
        self.reward_type = reward_type
        self.n_substeps = int(n_substeps)
        self.fixed_task = bool(fixed_task)
        self.seed_value = int(seed)
        self.np_random = np.random.default_rng(self.seed_value)
        self.width = int(width)
        self.height = int(height)
        self.camera_name = camera_name

        self.goal_xy_range = float(goal_xy_range)
        self.obj_xy_range = float(obj_xy_range)
        self.goal_x_offset = float(goal_x_offset)
        self.goal_z_range = float(goal_z_range)

        # Same idea as Panda: sample object/goal around a reachable forward workspace.
        # Rizon home may differ from Panda, so ranges are a little tighter by default.
        self.obj_range_low = np.array([0.50, -self.obj_xy_range / 2, 0.02], dtype=np.float64)
        self.obj_range_high = np.array([0.50 + self.obj_xy_range, self.obj_xy_range / 2, 0.02], dtype=np.float64)
        self.goal_range_low = np.array([0.55 + self.goal_x_offset, -self.goal_xy_range / 2, 0.02], dtype=np.float64)
        self.goal_range_high = np.array([0.55 + self.goal_x_offset + self.goal_xy_range, self.goal_xy_range / 2, 0.02 + self.goal_z_range], dtype=np.float64)

        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)

        self.ee_site_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.EE_SITE_NAME)
        self.obj_site_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.OBJ_SITE_NAME)
        self.target_site_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.TARGET_SITE_NAME)
        self.obj_qpos_addr = _joint_qpos_addr(self.model, self.OBJ_JOINT_NAME)
        self.obj_dof_addr = _joint_dof_addr(self.model, self.OBJ_JOINT_NAME)
        self.gripper_qpos_addr = _joint_qpos_addr(self.model, self.GRIPPER_JOINT_NAME)
        self.gripper_act_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.GRIPPER_ACT_NAME)
        self.arm_qpos_addrs = np.array([_joint_qpos_addr(self.model, n) for n in self.ARM_JOINT_NAMES], dtype=int)
        self.arm_act_ids = np.array([_name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.ARM_ACT_NAMES], dtype=int)

        mocap_body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.MOCAP_BODY_NAME)
        self.mocap_id = int(self.model.body_mocapid[mocap_body_id])
        if self.mocap_id < 0:
            raise RuntimeError("panda_mocap exists but is not mocap=true")

        self.viewer = None
        self.renderer = None
        self.neutral_arm_q = np.array([0.0, -0.69813, 0.0, 1.570796, 0.0, 0.69813, 0.0], dtype=np.float64)
        self.initial_mocap_position = np.zeros(3, dtype=np.float64)
        self.grasp_site_pose = np.array([1, 0, 0, 0], dtype=np.float64)
        self.initial_object_height = 0.02
        self.goal = np.array([0.70, 0.0, 0.02], dtype=np.float32)

        obs, _ = self.reset(seed=self.seed_value)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(-np.inf, np.inf, shape=obs["observation"].shape, dtype=np.float32),
                "achieved_goal": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
                "desired_goal": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            }
        )

    def reset_mocap_welds(self) -> None:
        # Same reset idea as Panda env: reset weld relative pose.
        if self.model.nmocap > 0 and self.model.eq_data is not None:
            for i in range(self.model.eq_data.shape[0]):
                if self.model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:
                    self.model.eq_data[i, 3:10] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.model, self.data)

    def _set_joint_neutral(self):
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetData(self.model, self.data)
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        # Let the keyframe define the pose — don't override with neutral_arm_q
        # unless you've verified it matches your Rizon XML
        mujoco.mj_forward(self.model, self.data)

    def _env_setup(self) -> None:
        self._set_joint_neutral()
        self.reset_mocap_welds()
        mujoco.mj_forward(self.model, self.data)
        self.initial_mocap_position = self.get_ee_position().copy().astype(np.float64)
        self.grasp_site_pose = self.get_ee_orientation().copy().astype(np.float64)
        self.set_mocap_pose(self.initial_mocap_position, self.grasp_site_pose)
        self._mujoco_step()
        self.initial_object_height = float(self.get_object_position()[2])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.seed_value = int(seed)
            self.np_random = np.random.default_rng(self.seed_value)
        self._env_setup()
        self._sample_object()
        self.goal = self._sample_goal().astype(np.float32)
        mujoco.mj_forward(self.model, self.data)
        self._render_callback()
        obs = self._get_obs().copy()
        info = {"is_success": self._is_success(obs["achieved_goal"], self.goal)}
        if self.render_mode == "human":
            self.render()
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Action dimension mismatch: expected {self.action_space.shape}, got {action.shape}")
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._set_action(action)
        self._mujoco_step(action)
        if self.render_mode == "human":
            self.render()
        obs = self._get_obs().copy()
        info = {"is_success": self._is_success(obs["achieved_goal"], self.goal)}
        terminated = bool(info["is_success"])
        truncated = False
        reward = self.compute_reward(obs["achieved_goal"], self.goal, info)
        return obs, float(reward), terminated, truncated, info

    def _set_action(self, action: np.ndarray) -> None:
        pos_ctrl, gripper_ctrl = action[:3].copy(), float(action[3])

        # Panda-style incremental gripper. Rizon has one width actuator, not two finger joints.
        fingers_ctrl = gripper_ctrl * self.GRIPPER_SCALE
        fingers_width = self.get_fingers_width() + fingers_ctrl
        fingers_width = float(np.clip(fingers_width, 0.0, self.OPEN_WIDTH))
        self.data.ctrl[self.gripper_act_id] = fingers_width

        # EXACT Panda-style logic requested.
        pos_ctrl *= self.ACTION_SCALE
        pos_ctrl += self.data.mocap_pos[self.mocap_id].copy()

        # Critical: keep mocap target inside a Panda-like reachable workspace.
        # Original Panda task is implicitly bounded by object/goal sampling around the table.
        pos_ctrl = np.clip(pos_ctrl, self.WORKSPACE_LOW, self.WORKSPACE_HIGH)

        self.set_mocap_pose(pos_ctrl, self.grasp_site_pose)

    def _mujoco_step(self, action=None):
        # Don't fight the mocap weld with joint position control
        # Just step physics and let the weld constraint drive the arm
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)

    def compute_reward(self, achieved_goal, desired_goal, info):
        d = self.goal_distance(achieved_goal, desired_goal)
        if self.reward_type == "sparse":
            return -(d > self.DISTANCE_THRESHOLD).astype(np.float32)
        return -d

    def _get_obs(self) -> dict[str, np.ndarray]:
        ee_position = self.get_ee_position().copy().astype(np.float32)
        ee_velocity = np.zeros(3, dtype=np.float32)  # Panda-style field; kept simple for this check env.
        fingers_width = np.array([self.get_fingers_width()], dtype=np.float32)
        object_position = self.get_object_position().copy().astype(np.float32)
        object_rotation = _mat_to_euler_zyx(self.data.site_xmat[self.obj_site_id])
        object_velp = np.zeros(3, dtype=np.float32)
        object_velr = np.zeros(3, dtype=np.float32)
        obs = np.concatenate([
            ee_position,
            ee_velocity,
            fingers_width,
            object_position,
            object_rotation,
            object_velp,
            object_velr,
        ]).astype(np.float32)
        return {
            "observation": obs.copy(),
            "achieved_goal": object_position.copy(),
            "desired_goal": self.goal.copy(),
        }

    def _is_success(self, achieved_goal, desired_goal) -> np.float32:
        d = self.goal_distance(achieved_goal, desired_goal)
        return (d < self.DISTANCE_THRESHOLD).astype(np.float32)

    def _render_callback(self) -> None:
        # Same target-site visualization approach as Panda env.
        sites_offset = (self.data.site_xpos - self.model.site_pos).copy()
        self.model.site_pos[self.target_site_id] = self.goal - sites_offset[self.target_site_id]
        mujoco.mj_forward(self.model, self.data)

    def _sample_goal(self) -> np.ndarray:
        if self.fixed_task:
            # Ground goal by default, same as many Panda sparse starts.
            return np.array([0.70, 0.00, 0.02], dtype=np.float64)
        noise = self.np_random.uniform(self.goal_range_low, self.goal_range_high)
        # Like Panda pick-and-place: sometimes choose ground-level goal.
        if self.np_random.random() < 0.3:
            noise[2] = self.initial_object_height
        return noise

    def _sample_object(self) -> None:
        object_position = np.array([
            self.np_random.uniform(0.42, 0.58),
            self.np_random.uniform(-0.13, 0.13),
            0.02,
        ], dtype=np.float64)

        object_qpos = np.concatenate([
            object_position,
            np.array([1.0, 0.0, 0.0, 0.0])
        ])

        self.data.qpos[self.obj_qpos_addr:self.obj_qpos_addr + 7] = object_qpos
        self.data.qvel[self.obj_dof_addr:self.obj_dof_addr + 6] = 0.0

    def goal_distance(self, goal_a, goal_b):
        goal_a = np.asarray(goal_a)
        goal_b = np.asarray(goal_b)
        assert goal_a.shape == goal_b.shape
        return np.linalg.norm(goal_a - goal_b, axis=-1)

    def set_mocap_pose(self, position, orientation) -> None:
        self.data.mocap_pos[self.mocap_id] = np.asarray(position, dtype=np.float64)
        self.data.mocap_quat[self.mocap_id] = np.asarray(orientation, dtype=np.float64)

    def get_ee_orientation(self) -> np.ndarray:
        return _site_quat(self.model, self.data, self.ee_site_id)

    def get_ee_position(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_object_position(self) -> np.ndarray:
        return self.data.site_xpos[self.obj_site_id].copy()

    def get_fingers_width(self) -> float:
        return float(self.data.qpos[self.gripper_qpos_addr])

    def render(self):
        self._render_callback()
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self.viewer.cam.distance = DEFAULT_CAMERA_CONFIG["distance"]
                self.viewer.cam.azimuth = DEFAULT_CAMERA_CONFIG["azimuth"]
                self.viewer.cam.elevation = DEFAULT_CAMERA_CONFIG["elevation"]
                self.viewer.cam.lookat[:] = DEFAULT_CAMERA_CONFIG["lookat"]
            # Guard: if viewer was closed by the user, clean it up and stop rendering.
            if not self.viewer.is_running():
                self.viewer.close()
                self.viewer = None
                return None
            self.viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self.renderer.update_scene(self.data, camera=self.camera_name)
            return self.renderer.render().copy()
        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class FlexivRizonPickAndPlaceSparseEnv(FlexivRizonPickAndPlaceEnv):
    def __init__(self, **kwargs):
        kwargs.setdefault("reward_type", "sparse")
        super().__init__(**kwargs)


class FlexivRizonPickAndPlaceDenseEnv(FlexivRizonPickAndPlaceEnv):
    def __init__(self, **kwargs):
        kwargs.setdefault("reward_type", "dense")
        super().__init__(**kwargs)
