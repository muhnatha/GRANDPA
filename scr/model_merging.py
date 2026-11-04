import dataclasses
import logging
import pathlib
import re
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
from openpi.training import config as _config


@dataclasses.dataclass(frozen=True)
class MergeGroup:
    name: str
    include_patterns: tuple[str, ...]
    coefficient_key: str
    exclude_patterns: tuple[str, ...] = ()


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


def _key_to_str(key: tuple[Any, ...]) -> str:
    return "/".join(str(part) for part in key)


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


def _expected_flat_params(train_config: _config.TrainConfig) -> dict[tuple[Any, ...], Any]:
    model = nnx.eval_shape(train_config.model.create, jax.random.key(0))
    return traverse_util.flatten_dict(nnx.state(model).to_pure_dict())


def _resolve_local_path(checkpoint: pathlib.Path | str) -> pathlib.Path:
    checkpoint_str = str(checkpoint)
    if checkpoint_str.startswith("gs://"):
        from openpi.shared import download

        download_kwargs = (
            {"gs": {"token": "anon"}}
            if "vertex-model-garden-paligemma-us" in checkpoint_str
            else {}
        )
        return pathlib.Path(download.maybe_download(checkpoint_str, **download_kwargs))
    return pathlib.Path(checkpoint)


def load_paligemma_params(
    checkpoint: pathlib.Path | str,
    *,
    dtype: jnp.dtype = jnp.float32,
) -> at.Params:
    """Load an official PaliGemma JAX .npz checkpoint as an openpi-style params tree."""
    path = _resolve_local_path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"PaliGemma npz checkpoint not found: {path}")

    with path.open("rb") as f:
        flat_params = dict(np.load(f, allow_pickle=False))

    params = traverse_util.unflatten_dict(flat_params, sep="/")
    if "params" in params:
        params = params["params"]
    paligemma = params["PaliGemma"] if "PaliGemma" in params else params
    return {"PaliGemma": jax.tree.map(lambda x: jnp.asarray(x, dtype=dtype), paligemma)}


def _restore_params(checkpoint: pathlib.Path | str, *, dtype: jnp.dtype) -> at.Params:
    checkpoint_str = str(checkpoint)
    if checkpoint_str.startswith("gs://"):
        if checkpoint_str.endswith(".npz"):
            return load_paligemma_params(checkpoint_str, dtype=dtype)
        return _model.restore_params(f"{checkpoint_str.rstrip('/')}/params", dtype=dtype)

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


def _overlay_partial_params(
    partial_params: at.Params,
    reference_params: at.Params,
    expected_flat: dict[tuple[Any, ...], Any],
    merge_dtype: jnp.dtype,
) -> at.Params:
    flat_reference = traverse_util.flatten_dict(reference_params)
    flat_partial = traverse_util.flatten_dict(partial_params)
    expected_keys = set(expected_flat)
    partial_keys = set(flat_partial)

    unexpected = partial_keys - expected_keys
    if unexpected:
        formatted = "\n".join(f"  {_key_to_str(key)}" for key in sorted(unexpected)[:20])
        raise ValueError(
            f"Partial checkpoint contains {len(unexpected)} keys that are not part of the model:\n{formatted}"
        )

    partial_groups = {
        group.name for key in partial_keys for group in _classify_key(key)
    }
    disallowed_groups = partial_groups - {"vision", "llm"}
    if disallowed_groups:
        raise ValueError(
            "Partial VLM checkpoints may only contain vision/language parameters; "
            f"found groups {sorted(disallowed_groups)}"
        )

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
        merged[key] = jnp.asarray(value, dtype=merge_dtype)

    if shape_mismatches:
        formatted = "\n".join(shape_mismatches[:20])
        raise ValueError(
            f"Partial checkpoint has {len(shape_mismatches)} shape mismatches:\n{formatted}"
        )

    return traverse_util.unflatten_dict(merged)


def _normalize_partial_checkpoints(
    params_list: list[at.Params],
    expected_flat: dict[tuple[Any, ...], Any],
    merge_dtype: jnp.dtype,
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
            params_list[index], reference, expected_flat, merge_dtype
        )
    return params_list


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


def _merge_group_params(
    flat_params_list: list[dict[tuple[Any, ...], Any]],
    coefficients: list[float],
    group: MergeGroup,
    merge_dtype: jnp.dtype,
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

        if result is not None:
            merged[key] = result

    return merged


def _merge_params_by_groups(
    flat_params_list: list[dict[tuple[Any, ...], Any]],
    coefficients_by_group: dict[str, list[float]],
    merge_dtype: jnp.dtype,
) -> dict[tuple[Any, ...], Any]:
    merged = {}
    for group in MERGE_GROUPS:
        group_merged = _merge_group_params(
            flat_params_list,
            coefficients_by_group[group.name],
            group,
            merge_dtype,
        )
        overlap = set(merged) & set(group_merged)
        if overlap:
            formatted = "\n".join(f"  {_key_to_str(key)}" for key in sorted(overlap)[:20])
            raise ValueError(
                f"{len(overlap)} parameters were produced by more than one merge group:\n{formatted}"
            )
        merged.update(group_merged)
    return merged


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


def multimodal_linear_interpolation(
    train_config: _config.TrainConfig,
    checkpoint_dirs: list[pathlib.Path | str],
    merging_fn_kwargs: dict[str, Any] | None = None,
) -> at.Params:
    """Merge per-module checkpoints using linear interpolation.

    ``checkpoint_dirs`` order must match the coefficient lists. For VLA/VLM
    merging, pass ``[vlm_checkpoint, vla_checkpoint]``.
    """
    merging_fn_kwargs = merging_fn_kwargs or {}
    coefficients_by_group = {
        group.name: merging_fn_kwargs[group.coefficient_key] for group in MERGE_GROUPS
    }
    merge_dtype = jnp.dtype(merging_fn_kwargs.get("merge_dtype", jnp.float32))

    for coefficients in coefficients_by_group.values():
        validate_merging_coefficients(coefficients, checkpoint_dirs)

    expected_flat = _expected_flat_params(train_config)
    _validate_group_coverage(expected_flat)

    params_list = [
        _restore_params(checkpoint, dtype=merge_dtype) for checkpoint in checkpoint_dirs
    ]
    params_list = _normalize_partial_checkpoints(params_list, expected_flat, merge_dtype)
    validate_params_list(train_config, params_list)
    _validate_model_variant(train_config, traverse_util.flatten_dict(params_list[0]))

    flat_params_list = [traverse_util.flatten_dict(params) for params in params_list]
    merged_params = _merge_params_by_groups(
        flat_params_list, coefficients_by_group, merge_dtype
    )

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

    inference_dtype = jnp.dtype(getattr(train_config.model, "dtype", jnp.bfloat16) or jnp.bfloat16)
    merged_params = {
        key: jnp.asarray(value, dtype=inference_dtype) for key, value in merged_params.items()
    }
    new_partial_params = traverse_util.unflatten_dict(merged_params)

    model = nnx.eval_shape(train_config.model.create, jax.random.key(0))
    graphdef, state = nnx.split(model)
    state.replace_by_pure_dict(new_partial_params)
    _check_no_abstract_leaves(state)
    return nnx.merge(graphdef, state)


def merge_vla_with_vlm(
    train_config: _config.TrainConfig,
    vla_checkpoint: pathlib.Path | str,
    vlm_checkpoint: pathlib.Path | str,
    *,
    alpha_l: float,
    alpha_v: float = 1.0,
    alpha_a: float = 1.0,
    merge_dtype: jnp.dtype = jnp.float32,
) -> at.Params:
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
