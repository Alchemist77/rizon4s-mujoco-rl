from __future__ import annotations

import argparse

from stable_baselines3 import SAC

from panda_rl.common import make_env
import time

DENSE_ENV_ID = "Rizon4sPickAndPlaceDense-v0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--env-id", default=DENSE_ENV_ID)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--fixed-task", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    env = make_env(args.env_id, seed=args.seed, fixed_task=args.fixed_task, render_mode="human" if args.render else None)()
    model = SAC.load(args.model, env=env)
    successes = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        total_r = 0.0
        steps = 0
        last_info = {}
        while not done and steps < 200:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, last_info = env.step(action)
            time.sleep(0.05)
            done = bool(terminated or truncated)
            total_r += float(reward)
            steps += 1
        s = float(last_info.get("is_success", 0.0))
        successes.append(s)
        print(f"episode={ep:03d} success={s:.0f} return={total_r:.2f} steps={steps}")
    print(f"success_rate={sum(successes)/len(successes):.3f}")
    env.close()


if __name__ == "__main__":
    main()
