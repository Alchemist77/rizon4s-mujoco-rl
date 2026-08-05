from gymnasium.envs.registration import register

# Correct public IDs for Flexiv Rizon 4s
register(
    id="Rizon4sPickAndPlaceSparse-v0",
    entry_point="panda_mujoco_gym.envs:FlexivRizonPickAndPlaceSparseEnv",
    max_episode_steps=200,
)

register(
    id="Rizon4sPickAndPlaceDense-v0",
    entry_point="panda_mujoco_gym.envs:FlexivRizonPickAndPlaceDenseEnv",
    max_episode_steps=200,
)
