"""Closed-loop rollouts against an openpi policy server in LIBERO / LangGap (Python 3.8 client venv).

Episode loop follows openpi's examples/libero/main.py. Adds:
  * task lists: --benchmark libero (LIBERO registry) or --benchmark manifest --tasks-json F
    (e.g. from scr/langgap_manifest.py; init_file may be null -> seeded random reset)
  * sharding: job i goes to client i % num_shards, so N clients share one server
  * resume: one fsync'd JSON line per episode; finished episodes are skipped on rerun

  python scr/closed_loop_eval.py --out-dir OUT --suites libero_spatial --trials 5 --shard 0 --num-shards 2
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import logging
import math
import os
import pathlib
import socket
import time

import numpy as np

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256          # resolution used to render the training data
LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# openpi examples/libero/main.py: longest training demo per suite plus a margin
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
MAX_CONSECUTIVE_ERRORS = 3           # e.g. the policy server died: stop instead of burning the job list


# ---------------------------------------------------------------------------
# Task lists
# ---------------------------------------------------------------------------
def libero_tasks(suites) -> list:
    from libero.libero import benchmark, get_libero_path

    bench = benchmark.get_benchmark_dict()
    tasks = []
    for suite in suites:
        task_suite = bench[suite]()
        for task_id in range(task_suite.n_tasks):
            task = task_suite.get_task(task_id)
            tasks.append({
                "benchmark": "libero",
                "suite": suite,
                "variant": "original",
                "task_id": task_id,
                "task_key": "%s/%02d" % (suite, task_id),
                "task_name": task.name,
                "prompt": task.language,
                "bddl_file": str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                "init_file": str(pathlib.Path(get_libero_path("init_states")) / task.problem_folder
                                 / task.init_states_file),
                "max_steps": MAX_STEPS[suite],
            })
    return tasks


def manifest_tasks(path: str) -> list:
    tasks = json.loads(pathlib.Path(path).read_text())
    keys = set()
    for i, t in enumerate(tasks):
        for field in ("task_key", "prompt", "bddl_file", "init_file", "max_steps"):
            if field not in t:
                raise SystemExit("%s: task %d has no %r" % (path, i, field))
        if t["task_key"] in keys:
            raise SystemExit("%s: duplicate task_key %r" % (path, t["task_key"]))
        keys.add(t["task_key"])
        t.setdefault("benchmark", "manifest")
        t.setdefault("suite", "")
        t.setdefault("variant", "")
        t.setdefault("task_id", i)
    return tasks


# ---------------------------------------------------------------------------
# Jobs, sharding, resume
# ---------------------------------------------------------------------------
def build_jobs(tasks: list, trials: int, shard: int, num_shards: int, done: set) -> list:
    """(task, ep) for this shard, minus finished ones. Ordered by task so each env is built once."""
    jobs = [(t, ep) for t in tasks for ep in range(trials)]
    return [(t, ep) for i, (t, ep) in enumerate(jobs)
            if i % num_shards == shard and (t["task_key"], ep) not in done]


def load_done(out_dir: pathlib.Path) -> set:
    """Episodes finished without an error in any shard file (errored ones are retried)."""
    done = set()
    for f in sorted(glob.glob(str(out_dir / "*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:          # half-written last line from a killed session
                    continue
                if not r.get("error"):
                    done.add((r["task_key"], r["ep"]))
    return done


def end_with_newline(path: pathlib.Path) -> None:
    """A killed session can leave a torn last line; start our lines on a fresh one."""
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        if last != b"\n":
            with open(path, "a") as f:
                f.write("\n")


def append_line(path: pathlib.Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# Episode (openpi examples/libero/main.py)
# ---------------------------------------------------------------------------
def quat2axisangle(quat):
    """Copied from robosuite (via openpi's LIBERO example)."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def make_env(task: dict, seed: int):
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=task["bddl_file"], camera_heights=LIBERO_ENV_RESOLUTION,
                             camera_widths=LIBERO_ENV_RESOLUTION)
    env.seed(seed)
    return env


def load_inits(task: dict):
    """The task's fixed initial states; [None] when it has none (3 LangGap tasks) -> random reset."""
    if not task.get("init_file"):
        return [None]
    import torch

    inits = torch.load(task["init_file"])
    return [inits] if isinstance(inits, dict) else inits


def run_episode(env, client, init_state, task: dict, args, frames=None, ep: int = 0) -> dict:
    from openpi_client import image_tools

    # openpi seeds the env once per task; re-seeding per episode keeps every episode independent
    # of which other episodes ran before it in this process (i.e. of the sharding).
    if init_state is None:
        # no fixed inits: the reset's random object placement is the init, so vary it by episode
        env.seed(args.seed + ep)
        obs = env.reset()
    else:
        env.seed(args.seed)
        env.reset()
        obs = env.set_init_state(init_state)
    action_plan = collections.deque()
    max_steps = int(task["max_steps"])
    t, n_actions, n_infer, infer_ms, success = 0, 0, 0, 0.0, False

    while t < max_steps + args.num_steps_wait:
        # do nothing for the first steps: the simulator drops the objects and they need to settle
        if t < args.num_steps_wait:
            obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        # rotate 180 degrees to match the training preprocessing
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, args.resize_size, args.resize_size))
        if frames is not None:
            frames.append(img)

        if not action_plan:
            element = {
                "observation/image": img,
                "observation/wrist_image": wrist,
                "observation/state": np.concatenate((
                    obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                "prompt": str(task["prompt"]),
            }
            response = client.infer(element)
            chunk = response["actions"]
            n_infer += 1
            infer_ms += float(response.get("server_timing", {}).get("infer_ms", 0.0))
            if len(chunk) < args.replan_steps:
                raise RuntimeError("policy returned %d actions, need %d" % (len(chunk), args.replan_steps))
            action_plan.extend(chunk[: args.replan_steps])

        obs, _, done, _ = env.step(action_plan.popleft().tolist())
        n_actions += 1
        if done:
            success = True
            break
        t += 1

    # infer_ms = GPU time on the server; the rest of "seconds" is simulation + waiting for other clients
    return {"success": success, "steps": n_actions, "infer_calls": n_infer, "infer_ms": round(infer_ms, 1)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--benchmark", choices=("libero", "manifest"), default="libero")
    p.add_argument("--suites", nargs="+", default=list(LIBERO_SUITES), help="LIBERO suites (--benchmark libero)")
    p.add_argument("--tasks-json", help="task list (--benchmark manifest)")
    p.add_argument("--trials", type=int, default=50, help="episodes per task; init = inits[ep %% len(inits)]")
    p.add_argument("--out-dir", required=True, help="results folder for this checkpoint (e.g. on Drive)")
    p.add_argument("--tag", default="", help="checkpoint label stored in every line, e.g. pi05_libero_al1.00")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--resize-size", type=int, default=224)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--video-dir", help="save some rollout videos here (the runner uses Drive)")
    p.add_argument("--video-every", type=int, default=25, help="save a video when ep %% this == 0")
    p.add_argument("--count-only", action="store_true", help="print the number of unfinished episodes and exit")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [shard " + str(args.shard) + "] %(message)s",
                        force=True)
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")

    if args.benchmark == "libero":
        tasks = libero_tasks(args.suites)
    else:
        if not args.tasks_json:
            raise SystemExit("--benchmark manifest needs --tasks-json")
        tasks = manifest_tasks(args.tasks_json)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = load_done(out_dir)
    if args.count_only:                   # all shards together: is this checkpoint finished?
        remaining = build_jobs(tasks, args.trials, 0, 1, done)
        print(len(remaining))
        return
    jobs = build_jobs(tasks, args.trials, args.shard, args.num_shards, done)
    logging.info("%d tasks x %d trials; %d already done; %d to run in this shard",
                 len(tasks), args.trials, len(done), len(jobs))
    if not jobs:
        return

    from openpi_client import websocket_client_policy

    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    out_file = out_dir / ("shard%d_of%d_%s.jsonl" % (args.shard, args.num_shards, socket.gethostname()))
    end_with_newline(out_file)
    if args.video_dir:
        import imageio
        pathlib.Path(args.video_dir).mkdir(parents=True, exist_ok=True)

    n_done, n_success, errors_in_row = 0, 0, 0
    t_start = time.time()
    current_key, env, inits = None, None, None
    for task, ep in jobs:
        if task["task_key"] != current_key:
            if env is not None:
                env.close()
            current_key = task["task_key"]
            env, inits = make_env(task, args.seed), load_inits(task)
            logging.info("task %s: %s (%d inits)", current_key, task["prompt"], len(inits))

        init_id = ep % len(inits) if inits[0] is not None else -1      # -1: random reset (seed + ep)
        save_video = args.video_dir and ep % args.video_every == 0
        frames = [] if save_video else None
        t0 = time.time()
        record = {"benchmark": task["benchmark"], "suite": task["suite"], "variant": task["variant"],
                  "task_key": task["task_key"], "task_id": task["task_id"], "prompt": task["prompt"],
                  "ep": ep, "init_id": init_id, "tag": args.tag, "seed": args.seed,
                  "max_steps": int(task["max_steps"])}
        try:
            record.update(run_episode(env, client, inits[ep % len(inits)], task, args, frames, ep))
            record["error"] = None
            errors_in_row = 0
        except Exception as e:            # noqa: BLE001 - one bad episode must not kill the shard
            logging.exception("episode %s ep %d failed", current_key, ep)
            record.update({"success": False, "steps": None, "infer_calls": None, "infer_ms": None,
                           "error": repr(e)})
            errors_in_row += 1
            # the env may be left in a broken state: rebuild it for the next episode
            try:
                env.close()
            except Exception:             # noqa: BLE001
                pass
            env, current_key = None, None
        record["seconds"] = round(time.time() - t0, 2)
        record["finished_at"] = round(time.time(), 1)      # for the runner's progress rate / ETA
        append_line(out_file, record)

        if save_video and frames:
            name = "%s_ep%02d_%s.mp4" % (task["task_key"].replace("/", "_"), ep, "ok" if record["success"] else "fail")
            try:                          # a video is nice to have; never lose the episode over it
                imageio.mimwrite(str(pathlib.Path(args.video_dir) / name), [np.asarray(x) for x in frames], fps=10)
            except Exception:             # noqa: BLE001
                logging.exception("could not save video %s", name)

        n_done += 1
        n_success += bool(record["success"])
        logging.info("%s ep %d: %s in %.1fs (%d/%d, TSR so far %.1f%%, %.1fs/episode)",
                     task["task_key"], ep, "success" if record["success"] else "fail", record["seconds"],
                     n_done, len(jobs), 100.0 * n_success / n_done, (time.time() - t_start) / n_done)
        if errors_in_row >= MAX_CONSECUTIVE_ERRORS:
            raise SystemExit("%d episodes in a row failed with errors; is the policy server alive?" % errors_in_row)

    if env is not None:
        env.close()
    logging.info("shard finished: %d episodes, TSR %.1f%%", n_done, 100.0 * n_success / max(n_done, 1))


if __name__ == "__main__":
    main()
