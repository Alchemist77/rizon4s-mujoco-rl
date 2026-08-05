from __future__ import annotations

import argparse

from sb3_contrib import TQC

from panda_rl.common import make_env
import time
from gymnasium.wrappers import RecordVideo
import time
DENSE_ENV_ID = "Rizon4sPickAndPlaceDense-v0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .zip model, e.g. runs/rizon_pick_place_tqc_her/models/best_model.zip")
    parser.add_argument("--env-id", default=DENSE_ENV_ID)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--fixed-task", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    env = make_env(args.env_id, seed=args.seed, fixed_task=args.fixed_task, render_mode="rgb_array", width=1280, height=720 if args.render else None)()  
    if args.render:
         env = RecordVideo(env,video_folder="videos",episode_trigger=lambda e: True)
    model = TQC.load(args.model, env=env)
    successes = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        total_r = 0.0
        steps = 0
        last_info = {}
        success_hold_steps = 100  # 추가

        while steps < 200:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, last_info = env.step(action)

            done = bool(terminated or truncated)

            if done:
                # 성공 후 영상 늘리기
                for _ in range(success_hold_steps):
                    env.render()
                    # time.sleep(0.05)
                break

            total_r += float(reward)
            steps += 1
            # time.sleep(0.05)
        s = float(last_info.get("is_success", 0.0))
        successes.append(s)
        print(f"episode={ep:03d} success={s:.0f} return={total_r:.2f} steps={steps}")
    print(f"success_rate={sum(successes)/len(successes):.3f}")
    env.close()


if __name__ == "__main__":
    main()
