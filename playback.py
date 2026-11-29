"""Play back a trained r2dreamer policy and write a GIF.

Usage:
    .venv/bin/python playback.py --logdir /tmp/opencode/r2_run --task atari_breakout --steps 200
"""
import argparse, os, subprocess, tempfile
from pathlib import Path

import torch
from PIL import Image

from envs import make_envs
from dreamer import Dreamer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--task", default="atari_breakout")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logdir = Path(args.logdir)
    ckpt = logdir / "latest.pt"
    if not ckpt.exists():
        raise SystemExit("no checkpoint at %s" % ckpt)

    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
        cfg = compose(config_name="configs", overrides=[
            "env=atari100k", "env.task=%s" % args.task, "env.eval_episode_num=1",
            "model=size12M", "device=cuda:0",
        ])

    device = torch.device("cuda:0")
    train_envs, eval_envs, obs_space, act_space = make_envs(cfg.env)
    envs = eval_envs if eval_envs is not None else train_envs

    agent = Dreamer(cfg.model, obs_space, act_space).to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck["agent_state_dict"] if "agent_state_dict" in ck else ck.get("agent", ck)
    agent.load_state_dict(sd, strict=False)
    agent.eval()
    print("loaded %s (step %s)" % (ckpt, ck.get("step", ck.get("env_steps", "?"))))

    done = torch.ones(envs.env_num, dtype=torch.bool, device=device)
    state = agent.get_initial_state(envs.env_num)
    act = torch.zeros(envs.env_num, agent.act_dim, dtype=torch.float32, device=device)
    frames = []
    total_ret = 0.0
    n = 0
    for i in range(args.steps):
        trans, step_done = envs.step(act.detach(), done)
        trans = trans.to(device, non_blocking=True)
        done = step_done.to(device)
        frames.append(trans["image"][0].detach().cpu())
        total_ret += float(trans["reward"][0].item()) if "reward" in trans else 0.0
        act, state = agent.act(trans, state, eval=True)
        n += 1
        if bool(done.all()):
            break

    print("rollout %d steps, return ~%.2f" % (n, total_ret))

    out = Path(args.out) if args.out else (logdir / "playback.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    arrs = [f.numpy() if hasattr(f, "numpy") else f for f in frames]
    arrs = [a[0] if a.ndim == 4 else a for a in arrs]

    try:
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            for i, a in enumerate(arrs):
                Image.fromarray(a).save("%s/f%04d.png" % (td, i))
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10",
                 "-i", "%s/f%%04d.png" % td, "-loop", "0", str(out)],
                check=True,
            )
        print("wrote %s (%d frames)" % (out, len(arrs)))
    except Exception as e:
        print("ffmpeg failed (%s); saving with PIL" % e)
        imgs = [Image.fromarray(a) for a in arrs]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=100, loop=0)
        print("wrote %s (%d frames)" % (out, len(arrs)))


if __name__ == "__main__":
    main()