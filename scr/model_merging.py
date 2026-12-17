"""Merge a pi0 / pi0.5 VLA with its PaliGemma VLM backbone by per-component linear interpolation.

Each parameter is assigned to one merge group (vision, llm, action_expert, aux_action) and
interpolated as (1 - alpha) * VLM + alpha * VLA, so alpha = 1 keeps the VLA and alpha = 0 takes the VLM.

    python scr/model_merging.py --config-name pi05_libero \
        --vla-checkpoint gs://openpi-assets/checkpoints/pi05_libero \
        --vlm-checkpoint paligemma-3b-pt-224.npz --alpha-l 1.0 0.9 0.8 --out-root merged/
"""

import dataclasses
import json
import logging
import pathlib
import re
import shutil
import tarfile
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

import openpi.models.model as _model
import openpi.shared.array_typing as at
from openpi.training import config as _config


# A set of parameters (selected by regex on the flattened key) that shares one mixing coefficient.
@dataclasses.dataclass(frozen=True)
class MergeGroup:
    name: str
    include_patterns: tuple[str, ...]
    coefficient_key: str
    exclude_patterns: tuple[str, ...] = ()


# Every model parameter must match exactly one group. "_1" marks the action-expert Gemma weights.
MERGE_GROUPS: tuple[MergeGroup, ...] = (
    MergeGroup(
        name="vision",
        include_patterns=(r"^PaliGemma/img(?:/|$)",),
        coefficient_key="vision_mixing_coeffs",
    ),
    MergeGroup(
        name="llm",
        include_patterns=(r"^PaliGemma/llm(?:/|$)",),
        coefficient_key="llm_mixing_coeffs",
        exclude_patterns=(r"_1(?:/|$)",),
    ),
    MergeGroup(
        name="action_expert",
        include_patterns=(r"^PaliGemma/llm(?:/|$)", r"_1(?:/|$)"),
        coefficient_key="action_expert_mixing_coeffs",
    ),
    MergeGroup(
        name="aux_action",
        include_patterns=(
            r"^(?:action_in_proj|action_out_proj|state_proj|"
            r"action_time_mlp_in|action_time_mlp_out|time_mlp_in|time_mlp_out)(?:/|$)",
        ),
        coefficient_key="action_expert_mixing_coeffs",
    ),
)

# Coefficients must lie in [0, 1], sum to 1, and match the number of checkpoints.
def validate_merging_coefficients(coeffs: list[float], checkpoint_dirs: list[pathlib.Path | str]) -> None:
    assert all(0 <= w <= 1 for w in coeffs), "All coefficients must be in the range [0, 1]"
    assert abs(sum(coeffs) - 1.0) < 1e-6, "The sum of coefficients must be equal to 1"
    assert len(coeffs) == len(checkpoint_dirs), (
        f"Expected {len(checkpoint_dirs)} coefficients, got {len(coeffs)}"
    )


def validate_params_list(
    train_config: _config.TrainConfig, params_list: list[at.Params], check_dtypes: bool = False
) -> None:
    model = nnx.eval_shape(train_config.model.create, jax.random.key(0))
    state = nnx.state(model)
    for params in params_list:
        at.check_pytree_equality(
            expected=state.to_pure_dict(),
            got=params,
            check_shapes=True,
            check_dtypes=check_dtypes,
        )

def linearly_merge_params(params_list: list[at.Params], mixing_coefficients: list[float]) -> at.Params:
    """Compute a weighted average of parameter pytrees."""
    logging.info(f"Merging {len(params_list)} param sets with coefficients: {mixing_coefficients}")
    if not params_list:
        raise ValueError("At least one parameter pytree is required")
    if len(params_list) != len(mixing_coefficients):
        raise ValueError("Expected one coefficient per parameter pytree")
    merged = jax.tree.map(
        lambda x: jnp.asarray(x, dtype=jnp.float32) * mixing_coefficients[0],
        params_list[0],
    )
    for coefficient, params in zip(mixing_coefficients[1:], params_list[1:]):
        merged = jax.tree.map(
            lambda acc, x: acc + jnp.asarray(x, dtype=jnp.float32) * coefficient,
            merged,
            params,
        )
    return merged

# Flattened key tuple -> "a/b/c" string for regex matching.
def _key_to_str(key: tuple[Any, ...]) -> str:
    return "/".join(str(part) for part in key)

# True if the key matches all include patterns and no exclude pattern.
def _matches_patterns(
    key_str: str,
    include_patterns: tuple[str, ...] | list[str],
    exclude_patterns: tuple[str, ...] | list[str],
) -> bool:
    return all(re.search(pattern, key_str) for pattern in include_patterns) and not any(
        re.search(pattern, key_str) for pattern in exclude_patterns
    )


def _filter_keys(flat_param, include_patterns=None, exclude_patterns=None):
    """Return subset of a flattened param dict whose keys match the given patterns."""
    include_patterns = include_patterns or []
    exclude_patterns = exclude_patterns or []
    filtered = {}
    for key, value in flat_param.items():
        if _matches_patterns(_key_to_str(key), include_patterns, exclude_patterns):
            filtered[key] = value
    return filtered


def _filter_keys_for_group(flat_param, group: MergeGroup):
    return _filter_keys(flat_param, group.include_patterns, group.exclude_patterns)


def _classify_key(key: tuple[Any, ...]) -> tuple[MergeGroup, ...]:
    key_str = _key_to_str(key)
    return tuple(
        group
        for group in MERGE_GROUPS
        if _matches_patterns(key_str, group.include_patterns, group.exclude_patterns)
    )

# Every expected parameter must belong to exactly one merge group.
def _validate_group_coverage(expected_flat: dict[tuple[Any, ...], Any], label: str = "model") -> None:
    unassigned = []
    overlaps = {}
    for key in expected_flat:
        groups = _classify_key(key)
        if not groups:
            unassigned.append(key)
        elif len(groups) > 1:
            overlaps[key] = tuple(group.name for group in groups)

    if unassigned:
        formatted = "\n".join(f"  {_key_to_str(key)}" for key in unassigned[:20])
        raise ValueError(
            f"{label}: {len(unassigned)} parameters matched by no merge group:\n{formatted}"
        )
    if overlaps:
        formatted = "\n".join(
            f"  {_key_to_str(key)} -> {list(groups)}"
            for key, groups in list(overlaps.items())[:20]
        )
        raise ValueError(
            f"{label}: {len(overlaps)} parameters matched by more than one merge group:\n{formatted}"
        )

# Flattened (abstract) parameter tree of the model in the training config.
def _expected_flat_params(train_config: _config.TrainConfig) -> dict[tuple[Any, ...], Any]:
    model = nnx.eval_shape(train_config.model.create, jax.random.key(0))
    return traverse_util.flatten_dict(nnx.state(model).to_pure_dict())

# Download a public gs:// file/folder into the openpi cache anonymously.
# (openpi's gsutil path picks up Colab's VM credentials and gets a 401; the buckets are public.)
def _download_gcs_anonymous(url: str) -> pathlib.Path:
    import gcsfs
    from openpi.shared import download

    remote_root = url[len("gs://"):].rstrip("/")
    local = download.get_cache_dir() / remote_root
    if local.exists():
        return local

    fs = gcsfs.GCSFileSystem(token="anon")
    partial = local.with_name(local.name + ".partial")  # leftover from a failed attempt is cleared
    if partial.is_dir():
        shutil.rmtree(partial)
    elif partial.exists():
        partial.unlink()
    partial.parent.mkdir(parents=True, exist_ok=True)

    if fs.isfile(remote_root):
        logging.info("Downloading %s (anonymous)", url)
        fs.get_file(remote_root, str(partial))
    else:
        files = [f for f in fs.find(remote_root) if not f.endswith("/")]
        if not files:
            raise FileNotFoundError(f"Nothing found at {url}")
        logging.info("Downloading %s (%d files, anonymous) to %s", url, len(files), local)
        for index, remote in enumerate(files, start=1):
            dest = partial / remote[len(remote_root):].lstrip("/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(remote, str(dest))
            if index % 50 == 0 or index == len(files):
                logging.info("  %d/%d files", index, len(files))
    partial.rename(local)
    return local


# gs:// -> cached local path; local paths pass through.
def _resolve_local_path(checkpoint: pathlib.Path | str) -> pathlib.Path:
    checkpoint_str = str(checkpoint)
    if checkpoint_str.startswith("gs://"):
        return _download_gcs_anonymous(checkpoint_str)
    return pathlib.Path(checkpoint)

def load_paligemma_params(
    checkpoint: pathlib.Path | str,
    *,
    dtype: jnp.dtype | None = None,
) -> at.Params:
    """Load an official PaliGemma JAX .npz checkpoint as an openpi-style params tree.

    ``dtype=None`` keeps the stored dtype (fp32 for the official checkpoints).
    """
    path = _resolve_local_path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"PaliGemma npz checkpoint not found: {path}")

    with path.open("rb") as f:
        flat_params = dict(np.load(f, allow_pickle=False))

    params = traverse_util.unflatten_dict(flat_params, sep="/")
    if "params" in params:
        params = params["params"]
    paligemma = params["PaliGemma"] if "PaliGemma" in params else params
    cast = (lambda x: jnp.asarray(x)) if dtype is None else (lambda x: jnp.asarray(x, dtype=dtype))
    return {"PaliGemma": jax.tree.map(cast, paligemma)}

# Restore a PaliGemma .npz or an openpi params dir. dtype=None keeps the stored dtype.
def _restore_params(checkpoint: pathlib.Path | str, *, dtype: jnp.dtype | None = None) -> at.Params:
    checkpoint_str = str(checkpoint)
    if checkpoint_str.startswith("gs://"):
        if checkpoint_str.endswith(".npz"):
            return load_paligemma_params(checkpoint_str, dtype=dtype)
        # download first: orbax reading gs:// directly fails on Colab with a 401
        return _model.restore_params(_resolve_local_path(checkpoint_str) / "params", dtype=dtype)

    path = pathlib.Path(checkpoint)
    if path.is_file() and path.suffix == ".npz":
        return load_paligemma_params(path, dtype=dtype)
    if path.is_dir() and (path / "params").exists():
        return _model.restore_params(path / "params", dtype=dtype)
    if path.is_dir():
        npz_files = sorted(path.glob("*.npz"))
        if len(npz_files) == 1:
            return load_paligemma_params(npz_files[0], dtype=dtype)

    raise FileNotFoundError(
        f"Could not find an openpi params directory or a single PaliGemma .npz under {checkpoint}"
    )

# Fill a vision/language-only VLM tree with the VLA's remaining params, checking keys and shapes.
def _overlay_partial_params(
    partial_params: at.Params,
    reference_params: at.Params,
    expected_flat: dict[tuple[Any, ...], Any],
) -> at.Params:
    flat_reference = traverse_util.flatten_dict(reference_params)
    flat_partial = traverse_util.flatten_dict(partial_params)
    expected_keys = set(expected_flat)
    partial_keys = set(flat_partial)

    # VLM keys the model does not have
    unexpected = partial_keys - expected_keys
    if unexpected:
        formatted = "\n".join(f"  {_key_to_str(key)}" for key in sorted(unexpected)[:20])
        raise ValueError(
            f"Partial checkpoint contains {len(unexpected)} keys that are not part of the model:\n{formatted}"
        )

    # the VLM may only provide vision / language params
    partial_groups = {
        group.name for key in partial_keys for group in _classify_key(key)
    }
    disallowed_groups = partial_groups - {"vision", "llm"}
    if disallowed_groups:
        raise ValueError(
            "Partial VLM checkpoints may only contain vision/language parameters; "
            f"found groups {sorted(disallowed_groups)}"
        )

    # ... and must provide all of them
    required_keys = {
        key
        for key in expected_keys
        if any(group.name in ("vision", "llm") for group in _classify_key(key))
    }
    missing = required_keys - partial_keys
    if missing:
        formatted = "\n".join(f"  {_key_to_str(key)}" for key in sorted(missing)[:20])
        raise ValueError(
            f"Partial checkpoint is missing {len(missing)} required vision/language keys:\n{formatted}"
        )

    # start from the VLA, overwrite with VLM values
    merged = dict(flat_reference)
    shape_mismatches = []
    for key, value in flat_partial.items():
        reference_value = flat_reference[key]
        value_shape = tuple(jnp.shape(value))
        reference_shape = tuple(jnp.shape(reference_value))
        if value_shape != reference_shape:
            shape_mismatches.append(
                f"  {_key_to_str(key)}: expected {reference_shape}, got {value_shape}"
            )
        merged[key] = value

    if shape_mismatches:
        formatted = "\n".join(shape_mismatches[:20])
        raise ValueError(
            f"Partial checkpoint has {len(shape_mismatches)} shape mismatches:\n{formatted}"
        )

    return traverse_util.unflatten_dict(merged)

# Make every checkpoint a full tree by overlaying partial (VLM) ones onto the single full VLA.
def _normalize_partial_checkpoints(
    params_list: list[at.Params],
    expected_flat: dict[tuple[Any, ...], Any],
) -> list[at.Params]:
    expected_keys = set(expected_flat)
    flat_params_list = [traverse_util.flatten_dict(params) for params in params_list]
    full_indices = [
        index for index, flat_params in enumerate(flat_params_list) if set(flat_params) == expected_keys
    ]
    partial_indices = [
        index for index, flat_params in enumerate(flat_params_list) if set(flat_params) != expected_keys
    ]
    if not partial_indices:
        return params_list
    if len(full_indices) != 1:
        raise ValueError(
            "When merging a partial VLM checkpoint, exactly one full VLA checkpoint is required "
            f"as a reference; found {len(full_indices)} full checkpoints"
        )
    reference = params_list[full_indices[0]]
    for index in partial_indices:
        params_list[index] = _overlay_partial_params(
            params_list[index], reference, expected_flat
        )
    return params_list

# Catch a pi0 config paired with a pi0.5 checkpoint (or vice versa).
def _validate_model_variant(
    train_config: _config.TrainConfig,
    flat_params: dict[tuple[Any, ...], Any],
) -> None:
    if not hasattr(train_config.model, "pi05"):
        return

    is_pi05 = bool(train_config.model.pi05)
    has_time_mlp = any(
        key and key[0] in ("time_mlp_in", "time_mlp_out") for key in flat_params
    )
    has_state_proj = any(key and key[0] == "state_proj" for key in flat_params)

    if is_pi05 and not has_time_mlp:
        raise ValueError("Config is pi0.5 but the checkpoint has no time_mlp_in/time_mlp_out parameters")
    if not is_pi05 and not has_state_proj:
        raise ValueError("Config is pi0 but the checkpoint has no state_proj parameters")

# Weighted sum of one group's params: math in merge_dtype (fp32), result stored in out_dtype.
def _merge_group_params(
    flat_params_list: list[dict[tuple[Any, ...], Any]],
    coefficients: list[float],
    group: MergeGroup,
    merge_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
) -> dict[tuple[Any, ...], Any]:
    filtered_params = [
        _filter_keys_for_group(flat_params, group) for flat_params in flat_params_list
    ]
    all_keys = set()
    for filtered in filtered_params:
        all_keys.update(filtered)

    merged = {}
    for key in all_keys:
        values = []
        weights = []
        missing_weight = 0.0
        for filtered, coefficient in zip(filtered_params, coefficients):
            if key in filtered:
                values.append(filtered[key])
                weights.append(float(coefficient))
            else:
                missing_weight += float(coefficient)

        if missing_weight > 1e-6:
            raise ValueError(
                f"Group {group.name!r} parameter {_key_to_str(key)} is missing from a checkpoint "
                f"with non-zero mixing weight {missing_weight}"
            )
        result = None
        for value, weight in zip(values, weights):
            if weight == 0:
                continue
            term = jnp.asarray(value, dtype=merge_dtype) * weight
            result = term if result is None else result + term

        # cast right away so only one fp32 tensor is alive at a time
        if result is not None:
            merged[key] = result.astype(out_dtype)

    return merged

# Merge every group and make sure no parameter comes out of two groups.
def _merge_params_by_groups(
    flat_params_list: list[dict[tuple[Any, ...], Any]],
    coefficients_by_group: dict[str, list[float]],
    merge_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
) -> dict[tuple[Any, ...], Any]:
    merged = {}
    for group in MERGE_GROUPS:
        group_merged = _merge_group_params(
            flat_params_list,
            coefficients_by_group[group.name],
            group,
            merge_dtype,
            out_dtype,
        )
        overlap = set(merged) & set(group_merged)
        if overlap:
            formatted = "\n".join(f"  {_key_to_str(key)}" for key in sorted(overlap)[:20])
            raise ValueError(
                f"{len(overlap)} parameters were produced by more than one merge group:\n{formatted}"
            )
        merged.update(group_merged)
    return merged

# A leftover ShapeDtypeStruct leaf means a parameter was never filled in.
def _check_no_abstract_leaves(state: nnx.State) -> None:
    flat_state = traverse_util.flatten_dict(state.to_pure_dict())
    abstract = [
        key for key, value in flat_state.items() if isinstance(value, jax.ShapeDtypeStruct)
    ]
    if abstract:
        formatted = "\n".join(f"  {_key_to_str(key)}" for key in abstract[:20])
        raise ValueError(
            f"{len(abstract)} parameters were not replaced by merged weights:\n{formatted}"
        )

def mixing_coefficients(
    alpha_v: float = 1.0,
    alpha_l: float = 1.0,
    alpha_a: float = 1.0,
) -> dict[str, list[float]]:
    """Return per-module coefficients for checkpoint order [VLM, VLA].

    An alpha of 0 uses the VLM value and an alpha of 1 uses the VLA value.
    """
    for name, value in (("alpha_v", alpha_v), ("alpha_l", alpha_l), ("alpha_a", alpha_a)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1], got {value}")

    return {
        "vision_mixing_coeffs": [1.0 - alpha_v, alpha_v],
        "llm_mixing_coeffs": [1.0 - alpha_l, alpha_l],
        "action_expert_mixing_coeffs": [1.0 - alpha_a, alpha_a],
    }


# Checkpoints loaded once, so many alpha settings can be merged without reloading.
@dataclasses.dataclass
class MergeInputs:
    train_config: _config.TrainConfig
    flat_params_list: list[dict[tuple[Any, ...], Any]]  # same order as checkpoint_dirs, e.g. [VLM, VLA]
    expected_flat: dict[tuple[Any, ...], Any]


# Group name -> coefficient list, from a mixing_coefficients() dict.
def _coefficients_by_group(merging_fn_kwargs: dict[str, Any]) -> dict[str, list[float]]:
    return {group.name: merging_fn_kwargs[group.coefficient_key] for group in MERGE_GROUPS}


def load_merge_inputs(
    train_config: _config.TrainConfig,
    checkpoint_dirs: list[pathlib.Path | str],
) -> MergeInputs:
    """Restore and validate the checkpoints once. Order must match the coefficient lists."""
    expected_flat = _expected_flat_params(train_config)
    _validate_group_coverage(expected_flat)

    params_list = [_restore_params(checkpoint, dtype=None) for checkpoint in checkpoint_dirs]
    params_list = _normalize_partial_checkpoints(params_list, expected_flat)
    validate_params_list(train_config, params_list)
    _validate_model_variant(train_config, traverse_util.flatten_dict(params_list[0]))

    return MergeInputs(
        train_config=train_config,
        flat_params_list=[traverse_util.flatten_dict(params) for params in params_list],
        expected_flat=expected_flat,
    )


def merge_loaded(
    inputs: MergeInputs,
    coefficients_by_group: dict[str, list[float]],
    merge_dtype: jnp.dtype = jnp.float32,
) -> nnx.Module:
    """Merge already-loaded checkpoints with one set of per-group coefficients."""
    for coefficients in coefficients_by_group.values():
        validate_merging_coefficients(coefficients, inputs.flat_params_list)

    train_config = inputs.train_config
    expected_flat = inputs.expected_flat
    # fp32 math, stored in the model's inference dtype (bf16)
    inference_dtype = jnp.dtype(getattr(train_config.model, "dtype", jnp.bfloat16) or jnp.bfloat16)
    merged_params = _merge_params_by_groups(
        inputs.flat_params_list, coefficients_by_group, jnp.dtype(merge_dtype), inference_dtype
    )

    # merged key set must equal the model's
    expected_keys = set(expected_flat)
    merged_keys = set(merged_params)
    missing = expected_keys - merged_keys
    unexpected = merged_keys - expected_keys
    if missing or unexpected:
        problems = []
        if missing:
            problems.append(
                f"{len(missing)} parameters are missing:\n"
                + "\n".join(f"  {_key_to_str(key)}" for key in sorted(missing)[:20])
            )
        if unexpected:
            problems.append(
                f"{len(unexpected)} unexpected parameters were produced:\n"
                + "\n".join(f"  {_key_to_str(key)}" for key in sorted(unexpected)[:20])
            )
        raise ValueError("\n".join(problems))

    # fresh skeleton per merge: replace_by_pure_dict mutates the state
    new_partial_params = traverse_util.unflatten_dict(merged_params)
    model = nnx.eval_shape(train_config.model.create, jax.random.key(0))
    graphdef, state = nnx.split(model)
    state.replace_by_pure_dict(new_partial_params)
    _check_no_abstract_leaves(state)
    return nnx.merge(graphdef, state)


def multimodal_linear_interpolation(
    train_config: _config.TrainConfig,
    checkpoint_dirs: list[pathlib.Path | str],
    merging_fn_kwargs: dict[str, Any] | None = None,
) -> nnx.Module:
    """Merge per-module checkpoints using linear interpolation.

    ``checkpoint_dirs`` order must match the coefficient lists. For VLA/VLM
    merging, pass ``[vlm_checkpoint, vla_checkpoint]``.
    """
    merging_fn_kwargs = merging_fn_kwargs or {}
    coefficients_by_group = _coefficients_by_group(merging_fn_kwargs)
    merge_dtype = jnp.dtype(merging_fn_kwargs.get("merge_dtype", jnp.float32))

    # fail fast, before the slow checkpoint loading
    for coefficients in coefficients_by_group.values():
        validate_merging_coefficients(coefficients, checkpoint_dirs)

    inputs = load_merge_inputs(train_config, checkpoint_dirs)
    return merge_loaded(inputs, coefficients_by_group, merge_dtype)

def merge_vla_with_vlm(
    train_config: _config.TrainConfig,
    vla_checkpoint: pathlib.Path | str,
    vlm_checkpoint: pathlib.Path | str,
    *,
    alpha_l: float,
    alpha_v: float = 1.0,
    alpha_a: float = 1.0,
    merge_dtype: jnp.dtype = jnp.float32,
) -> nnx.Module:
    """Merge a VLA with a PaliGemma VLM backbone.

    ``alpha_l`` controls language merging and ``alpha_v`` controls vision
    merging. ``alpha_a`` must be 1 because the VLM has no action expert.
    """
    if abs(alpha_a - 1.0) > 1e-8:
        raise ValueError("The VLM has no action expert, so alpha_a must be 1.0")

    merging_fn_kwargs = mixing_coefficients(
        alpha_v=alpha_v,
        alpha_l=alpha_l,
        alpha_a=alpha_a,
    )
    merging_fn_kwargs["merge_dtype"] = merge_dtype
    return multimodal_linear_interpolation(
        train_config,
        [vlm_checkpoint, vla_checkpoint],
        merging_fn_kwargs,
    )


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_merged_checkpoint(
    model: nnx.Module,
    out_dir: pathlib.Path | str,
    *,
    vla_checkpoint: pathlib.Path | str,
    metadata: dict[str, Any],
    overwrite: bool = False,
) -> pathlib.Path:
    """Save ``model`` so ``openpi.models.model.restore_params(out_dir / "params")`` can load it.

    The VLA's ``assets/`` (norm stats) are copied so the directory can be served
    or evaluated directly, and ``merge_config.json`` records how it was made.
    """
    out_dir = pathlib.Path(out_dir).resolve()  # orbax requires absolute paths
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} already exists; pass overwrite=True / --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    params = nnx.state(model).to_pure_dict()
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(out_dir / "params", {"params": params})

    # norm stats, so the dir can be served directly
    vla_local = _resolve_local_path(vla_checkpoint)  # gs:// -> cached local directory
    if (vla_local / "assets").is_dir():
        shutil.copytree(vla_local / "assets", out_dir / "assets")
    else:
        logging.warning("No assets/ directory in %s; norm stats were not copied", vla_local)

    (out_dir / "merge_config.json").write_text(json.dumps(metadata, indent=2))
    return out_dir


# Record which group every parameter was assigned to.
def write_merge_mapping(expected_flat: dict[tuple[Any, ...], Any], path: pathlib.Path | str) -> None:
    table = {
        _key_to_str(key): {
            "group": _classify_key(key)[0].name,
            "shape": list(value.shape),
        }
        for key, value in sorted(expected_flat.items(), key=lambda item: _key_to_str(item[0]))
    }
    pathlib.Path(path).write_text(json.dumps(table, indent=2))


# Pack a dir into one uncompressed .tar (bf16 weights barely compress).
def tar_dir(directory: pathlib.Path) -> pathlib.Path:
    tar_path = directory.parent / f"{directory.name}.tar"  # not with_suffix: the name contains dots
    with tarfile.open(tar_path, "w") as tar:
        tar.add(directory, arcname=directory.name)
    return tar_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    import argparse
    import itertools
    import resource
    import sys

    parser = argparse.ArgumentParser(
        description="Merge a pi0/pi0.5 VLA with a PaliGemma VLM and save each result "
        "as an openpi checkpoint. Checkpoints are loaded once; every (alpha_l, alpha_v) "
        "combination is merged and saved."
    )
    parser.add_argument("--config-name", required=True, help="openpi config, e.g. pi05_libero")
    parser.add_argument("--vla-checkpoint", required=True, help="openpi checkpoint dir (local or gs://)")
    parser.add_argument("--vlm-checkpoint", required=True, help="PaliGemma .npz (local or gs://)")
    parser.add_argument("--alpha-l", type=float, nargs="+", required=True,
                        help="language-backbone alphas (1 = VLA, 0 = VLM)")
    parser.add_argument("--alpha-v", type=float, nargs="+", default=[1.0],
                        help="vision alphas (default: 1.0 = keep VLA vision)")
    parser.add_argument("--out-root", required=True, help="directory that receives one subdir per merge")
    parser.add_argument("--tar", action="store_true", help="also pack each merged model into a .tar")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output dirs")
    parser.add_argument("--copy-to", default=None,
                        help="after each merge, copy the .tar here (e.g. a mounted Google Drive folder) and "
                        "delete the local folder + tar; merges whose .tar is already here are skipped "
                        "(so a rerun resumes). Requires --tar")
    args = parser.parse_args(argv)
    if args.copy_to and not args.tar:
        parser.error("--copy-to requires --tar")

    # force=True: openpi/jax already installed a root handler that would hide INFO lines
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    def peak_rss_gb() -> float:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / 1e9 if sys.platform == "darwin" else rss / 1e6  # macOS: bytes, Linux: KB

    train_config = _config.get_config(args.config_name)
    out_root = pathlib.Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(args.alpha_l, args.alpha_v))
    # fail on bad alphas before loading
    for alpha_l, alpha_v in combos:
        mixing_coefficients(alpha_v=alpha_v, alpha_l=alpha_l, alpha_a=1.0)

    def merge_name(alpha_l: float, alpha_v: float) -> str:
        return f"{args.config_name}_al{alpha_l:.2f}_av{alpha_v:.2f}"

    copy_to = pathlib.Path(args.copy_to) if args.copy_to else None
    if copy_to:
        copy_to.mkdir(parents=True, exist_ok=True)
        if not args.overwrite:
            done = [c for c in combos if (copy_to / f"{merge_name(*c)}.tar").exists()]
            combos = [c for c in combos if c not in done]
            for alpha_l, alpha_v in done:
                logging.info("Skipping %s: already in %s", merge_name(alpha_l, alpha_v), copy_to)
            if not combos:
                logging.info("Nothing to do: every merge is already in %s", copy_to)
                return

    logging.info("Loading checkpoints (once) ...")
    inputs = load_merge_inputs(train_config, [args.vlm_checkpoint, args.vla_checkpoint])
    write_merge_mapping(inputs.expected_flat, out_root / "merge_mapping.json")
    if copy_to:
        shutil.copy2(out_root / "merge_mapping.json", copy_to / f"{args.config_name}_merge_mapping.json")
    logging.info("Loaded. Peak RSS so far: %.1f GB", peak_rss_gb())

    for index, (alpha_l, alpha_v) in enumerate(combos, start=1):
        logging.info("[%d/%d] merging alpha_l=%.2f alpha_v=%.2f", index, len(combos), alpha_l, alpha_v)
        coefficients = mixing_coefficients(alpha_v=alpha_v, alpha_l=alpha_l, alpha_a=1.0)
        model = merge_loaded(inputs, _coefficients_by_group(coefficients))
        out_dir = save_merged_checkpoint(
            model,
            out_root / merge_name(alpha_l, alpha_v),
            vla_checkpoint=args.vla_checkpoint,
            overwrite=args.overwrite,
            metadata={
                "config_name": args.config_name,
                "vla_checkpoint": str(args.vla_checkpoint),
                "vlm_checkpoint": str(args.vlm_checkpoint),
                "checkpoint_order": ["vlm", "vla"],
                "alpha_l": alpha_l,
                "alpha_v": alpha_v,
                "alpha_a": 1.0,
                "merge_dtype": "float32",
                "stored_dtype": str(getattr(train_config.model, "dtype", "bfloat16")),
            },
        )
        del model
        if args.tar:
            tar_path = tar_dir(out_dir)
            logging.info("Packed %s", tar_path)
        logging.info("Saved %s | peak RSS %.1f GB", out_dir, peak_rss_gb())

        if copy_to:
            # copy then rename, so a half-copied file never looks finished
            partial = copy_to / f"{tar_path.name}.partial"
            shutil.copy2(tar_path, partial)
            partial.rename(copy_to / tar_path.name)
            tar_path.unlink()
            shutil.rmtree(out_dir)
            logging.info("Moved %s to %s (local copy deleted)", tar_path.name, copy_to)

    logging.info("Done: %d merge(s) finished", len(combos))


if __name__ == "__main__":
    main()
