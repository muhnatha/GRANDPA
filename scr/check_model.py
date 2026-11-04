"""Validate Pi0/Pi05 configurations and checkpoints before parameter merging.

The merge groups below mirror the filters in
``model_merging.multimodal_linear_interpolation`` so this module can predict
which parameters that merger would leave unmerged. It can be imported as a
library or run as a CLI:

    python scr/check_model.py \
        --config-name pi05_libero \
        --checkpoint-dir /path/to/ckpt1 \
        --checkpoint-dir /path/to/ckpt2 \
        --vlm-checkpoint /path/to/pt_224.npz

The important check is coverage: every parameter expected by the model must be
matched by exactly one merge group. A missing match would leave an abstract
``jax.ShapeDtypeStruct`` in the merged state; an overlapping match would be
silently overwritten when the group dictionaries are combined.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import pathlib
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
from openpi.training import config as _config

LOGGER = logging.getLogger(__name__)

# These mirror the auxiliary patterns used by model_merging.py.
AUX_NAMES: tuple[str, ...] = (
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp_in",
    "action_time_mlp_out",
    "state_proj",
    "time_mlp_in",
    "time_mlp_out",
)
AUX_PATTERNS: dict[str, str] = {
    name: rf"^{name}(?:/|$)" for name in AUX_NAMES
}


class ModelCheckError(ValueError):
    """Raised when a config or checkpoint is not safe to merge."""


@dataclasses.dataclass(frozen=True)
class MergeGroup:
    """A regex-defined subset of parameters that shares one mixing coefficient."""

    name: str
    include_patterns: tuple[str, ...]
    exclude_patterns: tuple[str, ...]
    coefficient_key: str


MERGE_GROUPS: tuple[MergeGroup, ...] = (
    MergeGroup(
        "vision",
        (r"^PaliGemma/img(?:/|$)",),
        (),
        "vision_mixing_coeffs",
    ),
    MergeGroup(
        "llm",
        (r"^PaliGemma/llm(?:/|$)",),
        (r"_1(?:/|$)",),
        "llm_mixing_coeffs",
    ),
    MergeGroup(
        "action_expert",
        (r"^PaliGemma/llm(?:/|$)", r"_1(?:/|$)"),
        (),
        "action_expert_mixing_coeffs",
    ),
    *(
        MergeGroup(f"aux:{name}", (pattern,), (), "action_expert_mixing_coeffs")
        for name, pattern in AUX_PATTERNS.items()
    ),
)


def key_to_str(key: tuple[Any, ...]) -> str:
    """Convert a flattened pytree key into the '/' separated form used by regexes."""
    return "/".join(str(part) for part in key)


def key_matches(
    key: tuple[Any, ...],
    include_patterns: Sequence[str],
    exclude_patterns: Sequence[str],
) -> bool:
    """Return whether ``key`` is included and not excluded by the patterns."""
    key_str = key_to_str(key)
    return all(re.search(pattern, key_str) for pattern in include_patterns) and not any(
        re.search(pattern, key_str) for pattern in exclude_patterns
    )


def classify_key(key: tuple[Any, ...]) -> tuple[str, ...]:
    """Return the names of every merge group that matches ``key``.

    A safe key belongs to exactly one group. Zero matches means the parameter
    would remain abstract; more than one means it would be overwritten.
    """
    return tuple(
        group.name
        for group in MERGE_GROUPS
        if key_matches(key, group.include_patterns, group.exclude_patterns)
    )


def split_merge_groups(
    flat_params: Mapping[tuple[Any, ...], Any],
) -> dict[str, dict[tuple[Any, ...], Any]]:
    """Split flattened parameters into the merge groups used by the merger."""
    grouped: dict[str, dict[tuple[Any, ...], Any]] = {
        group.name: {} for group in MERGE_GROUPS
    }
    for key, value in flat_params.items():
        for group_name in classify_key(key):
            grouped[group_name][key] = value
    return grouped


def _format_items(items: Iterable[Any], limit: int = 20) -> str:
    items = list(items)
    shown = items[:limit]
    text = "\n".join(f"  {item}" for item in shown)
    if len(items) > limit:
        text += f"\n  ... ({len(items) - limit} more)"
    return text


def check_key_set(
    expected_keys: Iterable[tuple[Any, ...]],
    actual_keys: Iterable[tuple[Any, ...]],
    *,
    name: str = "parameters",
    expected_label: str = "model",
    actual_label: str = "checkpoint",
) -> None:
    """Fail if ``actual_keys`` is not exactly ``expected_keys``."""
    expected = set(expected_keys)
    actual = set(actual_keys)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    problems = []
    if missing:
        problems.append(
            f"{name}: keys present in the {expected_label} but missing from the "
            f"{actual_label} ({len(missing)}):\n{_format_items(key_to_str(k) for k in missing)}"
        )
    if unexpected:
        problems.append(
            f"{name}: keys present in the {actual_label} but not in the "
            f"{expected_label} ({len(unexpected)}):\n{_format_items(key_to_str(k) for k in unexpected)}"
        )
    if problems:
        raise ModelCheckError("\n\n".join(problems))


def check_group_coverage(
    expected_keys: Iterable[tuple[Any, ...]],
    *,
    name: str = "model",
) -> None:
    """Fail unless every expected key belongs to exactly one merge group."""
    keys = list(expected_keys)
    unassigned = []
    overlaps: dict[tuple[Any, ...], tuple[str, ...]] = {}

    for key in keys:
        groups = classify_key(key)
        if not groups:
            unassigned.append(key)
        elif len(groups) > 1:
            overlaps[key] = groups

    problems = []
    if unassigned:
        problems.append(
            f"{name}: parameters matched by no merge group ({len(unassigned)}). "
            "These would remain abstract jax.ShapeDtypeStruct values:\n"
            f"{_format_items(key_to_str(k) for k in unassigned)}"
        )
    if overlaps:
        overlap_lines = [
            f"  {key_to_str(key)} -> {list(groups)}"
            for key, groups in sorted(overlaps.items())
        ]
        problems.append(
            f"{name}: parameters matched by more than one merge group "
            f"({len(overlaps)}). The later group would silently overwrite the "
            "earlier one:\n" + "\n".join(overlap_lines[:20])
            + (
                f"\n  ... ({len(overlap_lines) - 20} more)"
                if len(overlap_lines) > 20
                else ""
            )
        )
    if problems:
        raise ModelCheckError("\n\n".join(problems))

    for group in MERGE_GROUPS:
        count = sum(1 for key in keys if group.name in classify_key(key))
        if count == 0:
            # Aux groups are model-variant specific: Pi0 has state_proj and
            # action_time_mlp_*, while Pi05 has time_mlp_*.
            if group.name.startswith("aux:"):
                LOGGER.debug(
                    "Optional merge group %r matched no parameters for %s.",
                    group.name,
                    name,
                )
            else:
                LOGGER.warning(
                    "Merge group %r matched no parameters for %s; verify the "
                    "model naming before merging.",
                    group.name,
                    name,
                )
        else:
            LOGGER.debug("Merge group %r covers %d parameters.", group.name, count)


def check_no_abstract_leaves(state: nnx.State, *, label: str = "merged state") -> None:
    """Fail if any state leaf is still an abstract ``ShapeDtypeStruct``."""
    flat = traverse_util.flatten_dict(state.to_pure_dict())
    abstract = sorted(
        key for key, value in flat.items() if isinstance(value, jax.ShapeDtypeStruct)
    )
    if abstract:
        raise ModelCheckError(
            f"{label}: {len(abstract)} parameters are still abstract "
            "jax.ShapeDtypeStruct values. They were never replaced by real "
            f"weights:\n{_format_items(key_to_str(k) for k in abstract)}"
        )


def check_model_family(
    train_config: _config.TrainConfig,
    *,
    allow_unknown: bool = False,
) -> None:
    """Reject model families that this merger does not support."""
    descriptor = " ".join(
        str(value).lower()
        for value in (
            getattr(train_config, "name", ""),
            getattr(train_config.model, "model_type", ""),
            type(train_config).__name__,
            type(train_config.model).__name__,
            getattr(train_config.model, "paligemma_variant", ""),
            getattr(train_config.model, "action_expert_variant", ""),
        )
    )

    if "lora" in descriptor:
        raise ModelCheckError(
            f"Config {descriptor!r} appears to use LoRA. This merger only "
            "supports full Pi0/Pi05 checkpoints; LoRA keys (lora_a/lora_b) "
            "would be left unmerged."
        )
    if "fast" in descriptor:
        raise ModelCheckError(
            f"Config {descriptor!r} appears to be a Pi0-FAST model. This merger "
            "only supports Pi0/Pi05 models; Pi0-FAST has a different parameter "
            "layout and cannot be merged with these module groups."
        )

    for attribute in ("lora", "lora_config", "lora_rank", "use_lora"):
        if getattr(train_config.model, attribute, None):
            raise ModelCheckError(
                f"Config {descriptor!r} enables LoRA via {attribute!r}. This "
                "merger only supports full Pi0/Pi05 checkpoints."
            )

    if not any(token in descriptor for token in ("pi0", "pi05", "pi0.5")):
        message = (
            f"Config {descriptor!r} does not look like a Pi0/Pi05 model. This "
            "merger only supports Pi0/Pi05."
        )
        if allow_unknown:
            LOGGER.warning("%s Continuing because allow_unknown=True.", message)
        else:
            raise ModelCheckError(message)


def expected_state(
    train_config: _config.TrainConfig,
) -> tuple[dict[str, Any], dict[tuple[Any, ...], Any]]:
    """Return the model's expected pure dict and flattened parameter state."""
    model = nnx.eval_shape(train_config.model.create, jax.random.key(0))
    pure_dict = nnx.state(model).to_pure_dict()
    return pure_dict, traverse_util.flatten_dict(pure_dict)


def check_param_keys(
    flat_params: Mapping[tuple[Any, ...], Any],
    expected_flat: Mapping[tuple[Any, ...], Any],
    *,
    name: str = "checkpoint",
    check_dtypes: bool = False,
    check_values: bool = False,
) -> None:
    """Validate keys, shapes, optional dtypes, and optional finite values."""
    check_key_set(expected_flat.keys(), flat_params.keys(), name=name)

    mismatched_shapes = []
    mismatched_dtypes = []
    non_finite = []

    for key in sorted(set(expected_flat) & set(flat_params)):
        expected = expected_flat[key]
        actual = flat_params[key]

        expected_shape = getattr(expected, "shape", None)
        actual_shape = getattr(actual, "shape", None)
        if (
            expected_shape is not None
            and actual_shape is not None
            and tuple(expected_shape) != tuple(actual_shape)
        ):
            mismatched_shapes.append(
                f"  {key_to_str(key)}: expected {tuple(expected_shape)}, "
                f"got {tuple(actual_shape)}"
            )

        if check_dtypes:
            expected_dtype = getattr(expected, "dtype", None)
            actual_dtype = getattr(actual, "dtype", None)
            if (
                expected_dtype is not None
                and actual_dtype is not None
                and jnp.dtype(expected_dtype) != jnp.dtype(actual_dtype)
            ):
                mismatched_dtypes.append(
                    f"  {key_to_str(key)}: expected {expected_dtype}, "
                    f"got {actual_dtype}"
                )

        if check_values and not bool(jnp.all(jnp.isfinite(actual))):
            non_finite.append(f"  {key_to_str(key)}")

    problems = []
    if mismatched_shapes:
        problems.append(
            f"{name}: shape mismatches ({len(mismatched_shapes)}):\n"
            + "\n".join(mismatched_shapes[:20])
        )
    if mismatched_dtypes:
        problems.append(
            f"{name}: dtype mismatches ({len(mismatched_dtypes)}):\n"
            + "\n".join(mismatched_dtypes[:20])
        )
    if non_finite:
        problems.append(
            f"{name}: non-finite values ({len(non_finite)}):\n"
            + "\n".join(non_finite[:20])
        )
    if problems:
        raise ModelCheckError("\n\n".join(problems))


def load_checkpoint_params(
    checkpoint_dir: pathlib.Path | str,
    *,
    dtype: Any = jnp.bfloat16,
) -> Any:
    """Restore the ``params`` directory of a checkpoint."""
    params_path = pathlib.Path(checkpoint_dir) / "params"
    if not params_path.exists():
        raise ModelCheckError(f"Checkpoint params directory not found: {params_path}")
    return _model.restore_params(params_path, dtype=dtype)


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


def load_paligemma_params(checkpoint: pathlib.Path | str) -> Any:
    """Load an official PaliGemma JAX .npz checkpoint as an openpi-style tree."""
    checkpoint = _resolve_local_path(checkpoint)
    if not checkpoint.is_file():
        raise ModelCheckError(f"PaliGemma npz checkpoint not found: {checkpoint}")

    with checkpoint.open("rb") as f:
        flat_params = dict(np.load(f, allow_pickle=False))

    params = traverse_util.unflatten_dict(flat_params, sep="/")
    if "params" in params:
        params = params["params"]
    paligemma = params["PaliGemma"] if "PaliGemma" in params else params
    return {"PaliGemma": paligemma}


def check_vlm_checkpoint(
    train_config: _config.TrainConfig,
    vlm_checkpoint: pathlib.Path | str,
    *,
    expected_flat: Mapping[tuple[Any, ...], Any] | None = None,
) -> Any:
    """Validate a PaliGemma VLM checkpoint against the expected VLA model."""
    if expected_flat is None:
        _, expected_flat = expected_state(train_config)

    vlm_checkpoint = _resolve_local_path(vlm_checkpoint)
    params = load_paligemma_params(vlm_checkpoint)
    flat_params = traverse_util.flatten_dict(params)
    expected_keys = set(expected_flat)
    actual_keys = set(flat_params)

    unexpected = actual_keys - expected_keys
    if unexpected:
        raise ModelCheckError(
            f"{vlm_checkpoint}: keys not present in the model ({len(unexpected)}):\n"
            f"{_format_items(key_to_str(key) for key in sorted(unexpected))}"
        )

    required_keys = {
        key
        for key in expected_keys
        if set(classify_key(key)) & {"vision", "llm"}
    }
    missing = required_keys - actual_keys
    if missing:
        raise ModelCheckError(
            f"{vlm_checkpoint}: missing required vision/language keys "
            f"({len(missing)}):\n"
            f"{_format_items(key_to_str(key) for key in sorted(missing))}"
        )

    expected_subset = {key: expected_flat[key] for key in actual_keys}
    check_param_keys(
        flat_params,
        expected_subset,
        name=str(vlm_checkpoint),
    )
    LOGGER.info(
        "VLM checkpoint %s passed: %d vision/language parameters.",
        vlm_checkpoint,
        len(flat_params),
    )
    return params


def check_checkpoint(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    expected_flat: Mapping[tuple[Any, ...], Any] | None = None,
    dtype: Any = jnp.bfloat16,
    check_dtypes: bool = False,
    check_values: bool = False,
) -> Any:
    """Validate a single checkpoint and return its restored parameters."""
    if expected_flat is None:
        _, expected_flat = expected_state(train_config)

    checkpoint_dir = pathlib.Path(checkpoint_dir)
    params = load_checkpoint_params(checkpoint_dir, dtype=dtype)
    flat_params = traverse_util.flatten_dict(params)
    check_param_keys(
        flat_params,
        expected_flat,
        name=str(checkpoint_dir),
        check_dtypes=check_dtypes,
        check_values=check_values,
    )
    LOGGER.info(
        "Checkpoint %s passed: %d parameters.",
        checkpoint_dir,
        len(flat_params),
    )
    return params


def _find_norm_stats(checkpoint_dir: pathlib.Path) -> list[pathlib.Path]:
    candidates = sorted(checkpoint_dir.glob("assets/*/norm_stats.json"))
    if not candidates:
        candidates = sorted(checkpoint_dir.rglob("norm_stats.json"))
    return candidates


def _diff_json(
    reference: Any,
    candidate: Any,
    *,
    path: str = "$",
    atol: float = 1e-8,
    rtol: float = 1e-6,
) -> list[str]:
    if isinstance(reference, dict) and isinstance(candidate, dict):
        diffs = []
        for key in sorted(set(reference) | set(candidate)):
            child_path = f"{path}.{key}"
            if key not in reference:
                diffs.append(f"{child_path}: missing from reference")
            elif key not in candidate:
                diffs.append(f"{child_path}: missing from candidate")
            else:
                diffs.extend(
                    _diff_json(
                        reference[key],
                        candidate[key],
                        path=child_path,
                        atol=atol,
                        rtol=rtol,
                    )
                )
        return diffs

    if isinstance(reference, list) and isinstance(candidate, list):
        if len(reference) != len(candidate):
            return [f"{path}: length {len(reference)} != {len(candidate)}"]
        diffs = []
        for index, (ref_item, cand_item) in enumerate(zip(reference, candidate)):
            diffs.extend(
                _diff_json(
                    ref_item,
                    cand_item,
                    path=f"{path}[{index}]",
                    atol=atol,
                    rtol=rtol,
                )
            )
        return diffs

    if (
        isinstance(reference, (int, float))
        and isinstance(candidate, (int, float))
        and not isinstance(reference, bool)
        and not isinstance(candidate, bool)
    ):
        if not math.isclose(
            float(reference), float(candidate), rel_tol=rtol, abs_tol=atol
        ):
            return [f"{path}: {reference!r} != {candidate!r}"]
        return []

    if reference != candidate:
        return [f"{path}: {reference!r} != {candidate!r}"]
    return []


def check_norm_stats_files(
    checkpoint_dirs: Sequence[pathlib.Path | str],
    norm_stats_paths: Sequence[pathlib.Path | str] | None = None,
    *,
    atol: float = 1e-8,
    rtol: float = 1e-6,
) -> None:
    """Fail unless every checkpoint uses identical normalization statistics."""
    checkpoint_dirs = [pathlib.Path(directory) for directory in checkpoint_dirs]

    if norm_stats_paths is not None:
        paths = [pathlib.Path(path) for path in norm_stats_paths]
        if len(paths) != len(checkpoint_dirs):
            raise ModelCheckError(
                f"Expected one --norm-stats path per checkpoint "
                f"({len(checkpoint_dirs)}), got {len(paths)}."
            )
    else:
        paths = []
        problems = []
        for checkpoint_dir in checkpoint_dirs:
            found = _find_norm_stats(checkpoint_dir)
            if not found:
                problems.append(f"  {checkpoint_dir}: no norm_stats.json found")
            elif len(found) > 1:
                paths_text = "\n".join(f"    {path}" for path in found)
                problems.append(
                    f"  {checkpoint_dir}: multiple norm_stats.json files found; "
                    f"pass --norm-stats explicitly:\n{paths_text}"
                )
            else:
                paths.append(found[0])
        if problems:
            raise ModelCheckError(
                "Could not identify one norm_stats.json per checkpoint:\n"
                + "\n".join(problems)
            )

    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise ModelCheckError(
            "norm_stats.json not found:\n" + "\n".join(f"  {path}" for path in missing)
        )

    reference_path = paths[0]
    reference = json.loads(reference_path.read_text())
    for path in paths[1:]:
        candidate = json.loads(path.read_text())
        diffs = _diff_json(reference, candidate, atol=atol, rtol=rtol)
        if diffs:
            raise ModelCheckError(
                f"Normalization statistics differ between {reference_path} and "
                f"{path}. Merged weights would be inconsistent with a single "
                f"norm_stats.json:\n{_format_items(diffs)}"
            )

    LOGGER.info("Normalization statistics match across all checkpoints.")


def check_all_checkpoints(
    train_config: _config.TrainConfig,
    checkpoint_dirs: Sequence[pathlib.Path | str],
    params_list: Sequence[Any] | None = None,
    *,
    dtype: Any = jnp.bfloat16,
    check_dtypes: bool = False,
    check_values: bool = False,
    check_norm_stats: bool = False,
    norm_stats_paths: Sequence[pathlib.Path | str] | None = None,
    allow_unknown_family: bool = False,
) -> tuple[dict[str, Any], dict[tuple[Any, ...], Any]]:
    """Validate the config and every checkpoint, returning the expected state."""
    checkpoint_dirs = [pathlib.Path(directory) for directory in checkpoint_dirs]
    if not checkpoint_dirs:
        raise ModelCheckError("At least one checkpoint directory is required.")

    check_model_family(train_config, allow_unknown=allow_unknown_family)
    expected_pure, expected_flat = expected_state(train_config)
    check_group_coverage(expected_flat.keys(), name="model")

    if params_list is None:
        params_list = [
            load_checkpoint_params(directory, dtype=dtype)
            for directory in checkpoint_dirs
        ]
    elif len(params_list) != len(checkpoint_dirs):
        raise ModelCheckError(
            f"Expected one params pytree per checkpoint "
            f"({len(checkpoint_dirs)}), got {len(params_list)}."
        )

    for checkpoint_dir, params in zip(checkpoint_dirs, params_list):
        check_param_keys(
            traverse_util.flatten_dict(params),
            expected_flat,
            name=str(checkpoint_dir),
            check_dtypes=check_dtypes,
            check_values=check_values,
        )
        LOGGER.info(
            "Checkpoint %s passed: %d parameters.",
            checkpoint_dir,
            len(traverse_util.flatten_dict(params)),
        )

    if check_norm_stats:
        check_norm_stats_files(checkpoint_dirs, norm_stats_paths)

    LOGGER.info(
        "All model checks passed for %d checkpoint(s).", len(checkpoint_dirs)
    )
    return expected_pure, expected_flat


def get_config(name: str) -> _config.TrainConfig:
    """Resolve an openpi training config by name."""
    getter = getattr(_config, "get_config", None)
    if callable(getter):
        return getter(name)

    for attribute in ("_CONFIGS", "CONFIGS"):
        registry = getattr(_config, attribute, None)
        if isinstance(registry, Mapping) and name in registry:
            return registry[name]

    raise ModelCheckError(
        f"Could not resolve config {name!r}. This openpi version does not expose "
        "openpi.training.config.get_config; pass a TrainConfig object to the "
        "library functions instead."
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate Pi0/Pi05 configs and checkpoints before merging."
    )
    parser.add_argument("--config-name", required=True)
    parser.add_argument(
        "--checkpoint-dir",
        action="append",
        default=None,
        help="Checkpoint directory containing a params/ subdirectory. Repeatable.",
    )
    parser.add_argument(
        "--vlm-checkpoint",
        default=None,
        help="Official PaliGemma JAX .npz checkpoint to validate against the model.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="Dtype passed to openpi.models.model.restore_params (default: bfloat16).",
    )
    parser.add_argument("--check-dtypes", action="store_true")
    parser.add_argument(
        "--check-values",
        action="store_true",
        help="Scan every parameter for NaN/Inf (slower).",
    )
    parser.add_argument("--check-norm-stats", action="store_true")
    parser.add_argument(
        "--norm-stats",
        action="append",
        default=None,
        help="Explicit norm_stats.json path per checkpoint. Repeatable.",
    )
    parser.add_argument(
        "--allow-unknown-family",
        action="store_true",
        help="Warn instead of failing when the config name is not Pi0/Pi05.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(levelname)s: %(message)s",
    )

    checkpoint_dirs = [pathlib.Path(path) for path in (args.checkpoint_dir or [])]
    if not checkpoint_dirs and args.vlm_checkpoint is None:
        parser.error("At least one --checkpoint-dir or --vlm-checkpoint is required.")

    try:
        train_config = get_config(args.config_name)
        if checkpoint_dirs:
            check_all_checkpoints(
                train_config,
                checkpoint_dirs,
                dtype=jnp.dtype(args.dtype),
                check_dtypes=args.check_dtypes,
                check_values=args.check_values,
                check_norm_stats=args.check_norm_stats,
                norm_stats_paths=args.norm_stats,
                allow_unknown_family=args.allow_unknown_family,
            )
        else:
            check_model_family(train_config, allow_unknown=args.allow_unknown_family)
        if args.vlm_checkpoint is not None:
            check_vlm_checkpoint(train_config, args.vlm_checkpoint)
    except ModelCheckError as error:
        LOGGER.error("Model check failed:\n%s", error)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
