"""Offline loss basin: masked flow-matching loss L(alpha) of every merged checkpoint on LIBERO.

The same N_off frames and K (noise, time) pairs are used for every alpha, so differences in L come
from the weights only. Writes loss_basin_<config>.json (+ per-sample .npy) and resumes if rerun.

    python scr/loss_basin.py --config-name pi05_libero --merged-dir merged/ --out-dir results/
"""

import argparse
import dataclasses
import json
import logging
import math
import pathlib
import re
import shutil
import tarfile

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
import openpi.transforms as _transforms

LIBERO_ACTION_DIM = 7                                # LIBERO actions are 7-D; openpi pads them to 32
A_OFF = [round(0.1 * i, 2) for i in range(11)]      # loss-basin grid {0, 0.1, ..., 1}
TAR_RE = re.compile(r"_al(\d+\.\d+)_av1\.00\.tar$")
OBS_KEYS = ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask")


# ---------------------------------------------------------------------------
# D_off: fixed samples, masks, noise and time (identical for every alpha)
# ---------------------------------------------------------------------------
def build_eval_set(train_config, norm_assets_dir: pathlib.Path, n_off: int, k: int, seed: int) -> dict:
    model_cfg = train_config.model
    data_config = train_config.data.create(train_config.assets_dirs, model_cfg)
    # norm stats from the checkpoint's assets/ (the merged dirs carry the VLA's copy)
    norm_stats = _checkpoints.load_norm_stats(norm_assets_dir, data_config.asset_id)
    data_config = dataclasses.replace(data_config, norm_stats=norm_stats)

    # same LeRobot dataset + transforms as openpi training (data_loader.transform_dataset),
    # applied by hand so the raw "actions_is_pad" flag can be kept for the step mask
    raw = _data_loader.create_torch_dataset(data_config, model_cfg.action_horizon, model_cfg)
    transform = _transforms.compose([
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ])

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(raw), size=n_off, replace=False))
    logging.info("D_off: %d of %d frames (seed %d)", n_off, len(raw), seed)

    items, step_valid = [], []
    for n, index in enumerate(indices, start=1):
        item = raw[int(index)]
        pad = item.get("actions_is_pad")
        step_valid.append(
            np.ones(model_cfg.action_horizon, bool) if pad is None else ~np.asarray(pad, dtype=bool)
        )
        out = transform(item)
        items.append({key: out[key] for key in (*OBS_KEYS, "actions")})
        if n % 128 == 0 or n == n_off:
            logging.info("  prepared %d/%d samples", n, n_off)

    stacked = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *items)
    actions = stacked.pop("actions").astype(np.float32)          # (N, H, 32), normalized
    _, horizon, action_dim = actions.shape

    dim_valid = np.arange(action_dim) < LIBERO_ACTION_DIM
    mask = (np.stack(step_valid)[:, :, None] & dim_valid[None, None, :]).astype(np.float32)

    # fixed (eps, tau) pairs, drawn exactly like Pi0.compute_loss but with our own seeded RNG
    noise = rng.standard_normal((n_off, k, horizon, action_dim)).astype(np.float32)
    time = (rng.beta(1.5, 1.0, size=(n_off, k)) * 0.999 + 0.001).astype(np.float32)

    return {"obs": stacked, "actions": actions, "mask": mask, "noise": noise, "time": time,
            "indices": indices}


# ---------------------------------------------------------------------------
# Masked flow-matching loss (copy of Pi0.compute_loss with fixed noise/time + mask m)
# ---------------------------------------------------------------------------
@nnx.jit
def masked_flow_loss(model, obs, actions, noise, time, mask):
    obs = _model.preprocess_observation(None, obs, train=False)       # no augmentation
    t = time[:, None, None]
    x_t = t * noise + (1 - t) * actions
    u_t = noise - actions

    prefix_tokens, prefix_mask, prefix_ar = model.embed_prefix(obs)
    suffix_tokens, suffix_mask, suffix_ar, adarms_cond = model.embed_suffix(obs, x_t, time)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar, suffix_ar], axis=0)
    attn_mask = make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions,
        adarms_cond=[None, adarms_cond],
    )
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon:]).astype(jnp.float32)

    err = jnp.square(v_t - u_t)                                        # (B, H, 32)
    return (err * mask).sum(axis=(1, 2)) / jnp.maximum(mask.sum(axis=(1, 2)), 1.0)


def evaluate(model, data: dict, batch_size: int) -> np.ndarray:
    """Return per-sample, per-pair losses, shape (N_off, K)."""
    n_off, k = data["time"].shape
    losses = np.zeros((n_off, k), dtype=np.float64)
    for kk in range(k):
        for start in range(0, n_off, batch_size):
            sl = slice(start, start + batch_size)
            obs = _model.Observation.from_dict(jax.tree.map(lambda x: x[sl], data["obs"]))
            losses[sl, kk] = np.asarray(masked_flow_loss(
                model, obs, data["actions"][sl], data["noise"][sl, kk], data["time"][sl, kk], data["mask"][sl],
            ))
    return losses


# ---------------------------------------------------------------------------
# Loss barrier
# ---------------------------------------------------------------------------
def summarize(results: dict) -> dict | None:
    L = {r["alpha"]: r["L"] for r in results.values()}
    if 0.0 not in L or 1.0 not in L:
        return None
    gaps = {a: L[a] - ((1 - a) * L[0.0] + a * L[1.0]) for a in A_OFF if a in L}
    a_star = max(gaps, key=gaps.get)
    return {
        "B": gaps[a_star],
        "alpha_at_B": a_star,
        "B_over_L1": gaps[a_star] / L[1.0],
        "interference_alphas": [a for a in sorted(L) if L[a] > max(L[0.0], L[1.0])],
        "A_off_used": sorted(gaps),
    }


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------
def extract(tar_path: pathlib.Path, work_dir: pathlib.Path) -> pathlib.Path:
    dest = work_dir / tar_path.name[: -len(".tar")]
    if dest.exists():
        shutil.rmtree(dest)
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(work_dir, filter="data")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline loss basin over merged checkpoints")
    parser.add_argument("--config-name", required=True, help="pi05_libero or pi0_libero")
    parser.add_argument("--merged-dir", required=True, help="folder with <config>_al*_av1.00.tar")
    parser.add_argument("--out-dir", required=True, help="results folder (e.g. on Drive)")
    parser.add_argument("--work-dir", default="/content/eval_tmp", help="local scratch for extracted tars")
    parser.add_argument("--n-off", type=int, default=1024)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--alphas", type=float, nargs="*", help="only these alphas (smoke test)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    train_config = _config.get_config(args.config_name)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"loss_basin_{args.config_name}.json"
    settings = {"config_name": args.config_name, "n_off": args.n_off, "k": args.k, "seed": args.seed}

    # resume only when N_off, K and seed are unchanged
    results = {}
    if out_json.exists():
        saved = json.loads(out_json.read_text())
        if saved["settings"] != settings:
            raise SystemExit(f"{out_json} was made with {saved['settings']}, not {settings}; use another --out-dir")
        results = saved["results"]

    tars = sorted(pathlib.Path(args.merged_dir).glob(f"{args.config_name}_al*_av1.00.tar"))
    alpha_of = {t: float(TAR_RE.search(t.name).group(1)) for t in tars}
    if args.alphas:
        tars = [t for t in tars if any(math.isclose(alpha_of[t], a) for a in args.alphas)]
    tars.sort(key=lambda t: (alpha_of[t] not in (1.0, 0.0), alpha_of[t]))   # endpoints first
    logging.info("%d checkpoints: %s", len(tars), [alpha_of[t] for t in tars])

    data = None
    for tar in tars:
        alpha = alpha_of[tar]
        key = f"{alpha:.2f}"
        if key in results:
            logging.info("alpha=%s already done, skipping", key)
            continue

        logging.info("alpha=%s: extracting %s", key, tar.name)
        ckpt = extract(tar, pathlib.Path(args.work_dir))
        if data is None:
            data = build_eval_set(train_config, ckpt / "assets", args.n_off, args.k, args.seed)

        params = _model.restore_params(ckpt / "params", dtype=jnp.bfloat16)
        model = train_config.model.load(params)
        losses = evaluate(model, data, args.batch_size)
        per_sample = losses.mean(axis=1)                       # average over the K pairs

        results[key] = {
            "alpha": alpha,
            "L": float(losses.mean()),
            "se": float(per_sample.std(ddof=1) / math.sqrt(len(per_sample))),
        }
        np.save(out_dir / f"{args.config_name}_al{key}_per_sample.npy", losses)   # for paired tests later
        out_json.write_text(json.dumps(
            {"settings": settings, "results": results, "summary": summarize(results)}, indent=2))
        logging.info("alpha=%s  L=%.6f  se=%.6f", key, results[key]["L"], results[key]["se"])

        del model, params
        shutil.rmtree(ckpt)

    summary = summarize(results)
    logging.info("summary: %s", json.dumps(summary))
    print("ALL DONE")


if __name__ == "__main__":
    main()