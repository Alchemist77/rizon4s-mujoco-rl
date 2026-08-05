from __future__ import annotations

import argparse
from pathlib import Path

from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv

from panda_rl.common import DEFAULT_ENV_ID, ROOT, SuccessEvalCallback, her_kwargs, make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-task", action="store_true", help="Use the easy fixed object/goal task. Good for debugging only.")
    parser.add_argument("--log-dir", default=str(ROOT / "runs" / "rizon_pick_place_tqc_her"))
    parser.add_argument("--eval-freq", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--pretrained", default=None)

    args = parser.parse_args()
    log_dir = Path(args.log_dir)
    model_dir = log_dir / "models"


    print("DEBUG ENV ID:", repr(args.env_id))

    log_dir = Path(args.log_dir)
    model_dir = log_dir / "models"
    env = DummyVecEnv([
        make_env("Rizon4sPickAndPlaceSparse-v0", seed=args.seed)
    ])
    if args.pretrained is not None:
        model = TQC.load(args.pretrained, env=env)
        model.tensorboard_log = str(log_dir / "tb")
        model.verbose = 1
    else:
        model = TQC(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=1e-3,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=512,
            tau=0.05,
            gamma=0.95,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            policy_kwargs={"net_arch": [256, 256, 256], "n_critics": 2, "n_quantiles": 25},
            top_quantiles_to_drop_per_net=2,
            tensorboard_log=str(log_dir / "tb"),
            seed=args.seed,
            verbose=1,
            **her_kwargs(n_sampled_goal=4),
        )

    callback = SuccessEvalCallback(
        env_id=args.env_id,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        seed=args.seed,
        fixed_task=args.fixed_task,
        save_path=str(model_dir),
    )
    model.learn(total_timesteps=args.total_timesteps, callback=callback, progress_bar=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir / "final_model"))
    env.close()
    print(f"Saved final model: {model_dir / 'final_model.zip'}")


if __name__ == "__main__":
    main()
