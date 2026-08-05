from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# For visible local viewer, use: export MUJOCO_GL=glfw
os.environ.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL", "glfw"))

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np

XML_PATH = Path(__file__).resolve().parents[1] / "xml" / "flexiv_rizon_single_cube_world.xml"


def _jid(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"Joint not found: {name}")
    return int(jid)


def _qpos_addr(model: mujoco.MjModel, joint: str) -> int:
    return int(model.jnt_qposadr[_jid(model, joint)])


def _dof_addr(model: mujoco.MjModel, joint: str) -> int:
    return int(model.jnt_dofadr[_jid(model, joint)])


def _bid(model: mujoco.MjModel, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise ValueError(f"Body not found: {name}")
    return int(bid)


def _sid(model: mujoco.MjModel, name: str) -> int:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid < 0:
        raise ValueError(f"Site not found: {name}")
    return int(sid)


def _aid(model: mujoco.MjModel, name: str) -> int:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
        raise ValueError(f"Actuator not found: {name}")
    return int(aid)


def _quat_from_xmat(xmat_flat: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(xmat_flat, dtype=np.float64))
    return q


class FlexivRizonPickAndPlaceEnv(gym.Env):
    """
    Drop-in test environment registered under the panda_mujoco_gym Franka names,
    but the robot XML is Flexiv Rizon 4s + gripper.

    Action, matching the Panda-style benchmark idea:
      action[:3] = delta Cartesian EE position in [-1, 1]
      action[3]  = incremental gripper command in [-1, 1]

    Control:
      pos_ctrl = action[:3] * 0.05
      pos_ctrl += current_ee_position
      mocap target position = clipped pos_ctrl
      mocap orientation is fixed from reset
    """

    metadata = {"render_modes": ["human", "rgb_array", None], "render_fps": 50}

    ARM_JOINTS = [f"_joint{i}" for i in range(1, 8)]
    ARM_ACTS = [f"act_joint{i}" for i in range(1, 8)]
    GRIPPER_JOINT = "_finger_width_joint"
    GRIPPER_ACT = "act_gripper"
    EE_SITE = "ee_site"
    MOCAP_BODY = "panda_mocap"

    ACTION_SCALE = 0.05
    GRIPPER_SCALE = 0.2
    OPEN_WIDTH = 0.10
    SUBSTEPS = 20
    SUCCESS_THRESHOLD = 0.05

    def __init__(
        self,
        render_mode: str | None = None,
        reward_type: str = "sparse",
        max_episode_steps: int = 200,
        fixed_task: bool = True,
        seed: int = 42,
        image_size: int = 128,
        camera_name: str = "cam",
        workspace_low=(0.25, -0.45, 0.02),
        workspace_high=(0.90, 0.35, 0.75),
    ):
        super().__init__()
        assert reward_type in ("sparse", "dense")
        self.render_mode = render_mode
        self.reward_type = reward_type
        self.max_episode_steps = int(max_episode_steps)
        self.fixed_task = bool(fixed_task)
        self.seed_value = int(seed)
        self.rng = np.random.default_rng(self.seed_value)
        self.image_size = int(image_size)
        self.camera_name = camera_name
        self.workspace_low = np.asarray(workspace_low, dtype=np.float64)
        self.workspace_high = np.asarray(workspace_high, dtype=np.float64)

        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)

        self.ee_sid = _sid(self.model, self.EE_SITE)
        self.box_bid = _bid(self.model, "box")
        self.box_qidx = _qpos_addr(self.model, "box_free")
        self.box_didx = _dof_addr(self.model, "box_free")
        self.goal_marker_bid = _bid(self.model, "goal_marker")
        self.object_marker_bid = _bid(self.model, "object_marker")
        self.goal_marker_mocap_id = int(self.model.body_mocapid[self.goal_marker_bid])
        self.object_marker_mocap_id = int(self.model.body_mocapid[self.object_marker_bid])

        self.mocap_bid = _bid(self.model, self.MOCAP_BODY)
        self.mocap_id = int(self.model.body_mocapid[self.mocap_bid])
        if self.mocap_id < 0:
            raise RuntimeError("panda_mocap must be a mocap body")

        self.arm_qidx = np.array([_qpos_addr(self.model, j) for j in self.ARM_JOINTS], dtype=int)
        self.arm_didx = np.array([_dof_addr(self.model, j) for j in self.ARM_JOINTS], dtype=int)
        self.arm_act_ids = np.array([_aid(self.model, a) for a in self.ARM_ACTS], dtype=int)
        self.gripper_qidx = _qpos_addr(self.model, self.GRIPPER_JOINT)
        self.gripper_didx = _dof_addr(self.model, self.GRIPPER_JOINT)
        self.gripper_act_id = _aid(self.model, self.GRIPPER_ACT)

        self.viewer = None
        self.renderer = None
        if self.render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)

        self.goal = np.array([0.66, 0.14, 0.03], dtype=np.float32)
        self.initial_mocap_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.step_count = 0

        obs, _ = self.reset(seed=self.seed_value)
        self.observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(-np.inf, np.inf, shape=obs["observation"].shape, dtype=np.float32),
                "achieved_goal": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
                "desired_goal": gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def _init_robot(self) -> None:
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetData(self.model, self.data)
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.arm_act_ids] = self.data.qpos[self.arm_qidx]
        self.data.ctrl[self.gripper_act_id] = self.OPEN_WIDTH
        mujoco.mj_forward(self.model, self.data)

    def _sync_mocap_to_current_ee(self) -> None:
        self.data.mocap_pos[self.mocap_id] = self._ee_pos().astype(np.float64)
        self.initial_mocap_quat = _quat_from_xmat(self.data.site_xmat[self.ee_sid])
        self.data.mocap_quat[self.mocap_id] = self.initial_mocap_quat.copy()
        mujoco.mj_forward(self.model, self.data)

    def _set_box(self, pos: np.ndarray) -> None:
        self.data.qpos[self.box_qidx : self.box_qidx + 7] = np.array([pos[0], pos[1], pos[2], 1, 0, 0, 0], dtype=np.float64)
        self.data.qvel[self.box_didx : self.box_didx + 6] = 0.0

    def _sample_task(self) -> tuple[np.ndarray, np.ndarray]:
        if self.fixed_task:
            box = np.array([0.56, -0.20, 0.03], dtype=np.float32)
            goal = np.array([0.66, 0.14, 0.03], dtype=np.float32)
        else:
            box = np.array([
                self.rng.uniform(0.45, 0.68),
                self.rng.uniform(-0.30, -0.12),
                0.03,
            ], dtype=np.float32)
            goal = np.array([
                self.rng.uniform(0.52, 0.78),
                self.rng.uniform(0.02, 0.18),
                0.03,
            ], dtype=np.float32)
        return box, goal

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)
        self.step_count = 0
        self._init_robot()
        box, goal = self._sample_task()
        self.goal = goal.astype(np.float32)
        self._set_box(box)
        mujoco.mj_forward(self.model, self.data)
        self._sync_mocap_to_current_ee()
        self._update_markers()
        obs = self._obs()
        info = self._info()
        self._render_if_needed()
        return obs, info

    def _ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_sid].copy().astype(np.float32)

    def _box_pos(self) -> np.ndarray:
        return self.data.xpos[self.box_bid].copy().astype(np.float32)

    def _gripper_width(self) -> float:
        return float(self.data.qpos[self.gripper_qidx])

    def _update_markers(self) -> None:
        box = self._box_pos().astype(np.float64)
        object_marker = box.copy()
        object_marker[2] += 0.08
        self.data.mocap_pos[self.goal_marker_mocap_id] = self.goal.astype(np.float64)
        self.data.mocap_quat[self.goal_marker_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.mocap_pos[self.object_marker_mocap_id] = object_marker
        self.data.mocap_quat[self.object_marker_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.model, self.data)

    def _obs(self) -> dict[str, np.ndarray]:
        ee = self._ee_pos()
        box = self._box_pos()
        goal = self.goal.astype(np.float32)
        q = self.data.qpos[self.arm_qidx].astype(np.float32)
        qd = self.data.qvel[self.arm_didx].astype(np.float32)
        grip = np.array([self._gripper_width()], dtype=np.float32)
        obs = np.concatenate([
            ee, box, goal,
            box - ee, goal - box, goal - ee,
            grip,
            q,
            np.array([np.linalg.norm(qd)], dtype=np.float32),
        ]).astype(np.float32)
        return {"observation": obs, "achieved_goal": box.astype(np.float32), "desired_goal": goal.astype(np.float32)}

    def compute_reward(self, achieved_goal, desired_goal, info):
        achieved_goal = np.asarray(achieved_goal, dtype=np.float32)
        desired_goal = np.asarray(desired_goal, dtype=np.float32)
        d = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        if self.reward_type == "sparse":
            return np.where(d < self.SUCCESS_THRESHOLD, 0.0, -1.0).astype(np.float32)
        return (-d).astype(np.float32)

    def _info(self) -> dict[str, Any]:
        ee = self._ee_pos()
        box = self._box_pos()
        dist = float(np.linalg.norm(box - self.goal))
        ee_to_box = float(np.linalg.norm(ee - box))
        success = bool(dist < self.SUCCESS_THRESHOLD)
        return {
            "is_success": success,
            "success": success,
            "box_to_place_dist": dist,
            "ee_to_box_dist": ee_to_box,
            "gripper_width": self._gripper_width(),
            "robot": "Flexiv Rizon 4s",
            "control": "Panda-style mocap delta xyz + gripper, fixed orientation",
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(4)
        action = np.clip(action, -1.0, 1.0)

        # This is the exact Panda-style line you asked for:
        pos_ctrl = action[:3].astype(np.float64) * self.ACTION_SCALE
        pos_ctrl = pos_ctrl + self._ee_pos().astype(np.float64)
        pos_ctrl = np.clip(pos_ctrl, self.workspace_low, self.workspace_high)

        self.data.mocap_pos[self.mocap_id] = pos_ctrl
        self.data.mocap_quat[self.mocap_id] = self.initial_mocap_quat.copy()  # fixed orientation

        current_width = self._gripper_width()
        next_width = np.clip(current_width + float(action[3]) * self.GRIPPER_SCALE, 0.0, self.OPEN_WIDTH)

        for _ in range(self.SUBSTEPS):
            self.data.ctrl[self.arm_act_ids] = self.data.qpos[self.arm_qidx]
            self.data.ctrl[self.gripper_act_id] = next_width
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        self._update_markers()
        obs = self._obs()
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], self._info()))
        info = self._info()
        terminated = bool(info["is_success"])
        truncated = bool(self.step_count >= self.max_episode_steps)
        self._render_if_needed()
        return obs, reward, terminated, truncated, info

    def _render_if_needed(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self.viewer.cam.distance = 1.8
                self.viewer.cam.azimuth = 140
                self.viewer.cam.elevation = -25
                self.viewer.cam.lookat[:] = [0.55, -0.02, 0.35]
            if self.viewer.is_running():
                self.viewer.sync()

    def render(self):
        if self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
            self.renderer.update_scene(self.data, camera=self.camera_name)
            return self.renderer.render().copy()
        if self.render_mode == "human":
            self._render_if_needed()
            return None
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
