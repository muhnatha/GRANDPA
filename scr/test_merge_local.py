"""End-to-end test of model_merging.py on a tiny model with fake weights.

Uses openpi's "dummy" Gemma variant (SigLIP stays full size, ~1.6 GB), so it runs on a
16 GB laptop or a Colab CPU runtime. It builds a fake VLA checkpoint and a fake PaliGemma
.npz, runs the real CLI (``model_merging.main``), then recomputes every merged weight in
float64 numpy from the raw inputs and compares.

Run from the repo root:  python scr/test_merge_local.py
"""

import dataclasses
import json
import pathlib
import tarfile
import tempfile

import flax.nnx as nnx
import flax.traverse_util as tu
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

import openpi.models.model as _model

try:  # newer openpi
    from openpi.models.pi0_config import Pi0Config
except ImportError:  # older openpi
    from openpi.models.pi0 import Pi0Config

import model_merging as mm

ALPHA_L = (1.0, 0.0, 0.3)
ALPHA_V = (1.0, 0.5)
BF16 = jnp.bfloat16


def make_config(pi05: bool):
    base = mm._config.get_config("pi05_libero" if pi05 else "pi0_libero")
    return dataclasses.replace(
        base,
        model=Pi0Config(pi05=pi05, paligemma_variant="dummy", action_expert_variant="dummy"),
    )


def init_flat(cfg, seed: int) -> dict:
    model = cfg.model.create(jax.random.key(seed))
    return tu.flatten_dict(nnx.state(model).to_pure_dict())


def run(pi05: bool, root: pathlib.Path) -> None:
    name = "pi05" if pi05 else "pi0"
    cfg = make_config(pi05)

    # fake VLA: openpi checkpoint layout (params/ + assets/), stored in bf16
    vla = {k: np.asarray(v, dtype=BF16) for k, v in init_flat(cfg, 1).items()}
    vla_dir = (root / "vla").resolve()
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(vla_dir / "params", {"params": tu.unflatten_dict(vla)})
    (vla_dir / "assets" / "x").mkdir(parents=True)
    (vla_dir / "assets" / "x" / "norm_stats.json").write_text("{}")

    # fake PaliGemma npz: vision + language keys only, fp32, "params/img/..." layout
    vlm = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in init_flat(cfg, 2).items()
        if {g.name for g in mm._classify_key(k)} & {"vision", "llm"}
    }
    vlm_path = root / "vlm.npz"
    np.savez(vlm_path, **{"params/" + "/".join(k[1:]): v for k, v in vlm.items()})

    # run the real CLI with get_config patched to return the dummy config
    original_get_config = mm._config.get_config
    mm._config.get_config = lambda _name: cfg
    out = (root / "out").resolve()
    try:
        mm.main([
            "--config-name", "t",
            "--vla-checkpoint", str(vla_dir),
            "--vlm-checkpoint", str(vlm_path),
            "--alpha-l", *map(str, ALPHA_L),
            "--alpha-v", *map(str, ALPHA_V),
            "--out-root", str(out),
            "--tar",
        ])
    finally:
        mm._config.get_config = original_get_config

    assert (out / "merge_mapping.json").exists(), "merge_mapping.json missing"

    for al in ALPHA_L:
        for av in ALPHA_V:
            d = out / f"t_al{al:.2f}_av{av:.2f}"
            got = tu.flatten_dict(_model.restore_params(d / "params", restore_type=np.ndarray))
            assert set(got) == set(vla), f"{d.name}: key set differs from the VLA"

            stats: dict[str, list[int]] = {}
            for k, g in got.items():
                group = mm._classify_key(k)[0].name
                a = {"vision": av, "llm": al}.get(group, 1.0)
                expected = a * vla[k].astype(np.float64)
                if a < 1:
                    expected = expected + (1 - a) * vlm[k].astype(np.float64)
                g64 = np.asarray(g).astype(np.float64)
                if a in (0.0, 1.0):  # endpoints: must equal the source rounded to bf16, exactly
                    ok = np.array_equal(g64, expected.astype(BF16).astype(np.float64))
                else:  # in between: within bf16 rounding
                    ok = bool(np.all(np.abs(g64 - expected) <= 2**-8 * np.abs(expected) + 1e-6))
                assert ok, f"{d.name}: {mm._key_to_str(k)} (group {group}, alpha {a}) mismatch"
                s = stats.setdefault(group, [0, 0])
                s[0] += 1
                s[1] += g.dtype == BF16

            assert (d / "assets" / "x" / "norm_stats.json").exists(), f"{d.name}: assets not copied"
            meta = json.loads((d / "merge_config.json").read_text())
            assert meta["alpha_l"] == al and meta["alpha_v"] == av, f"{d.name}: bad merge_config.json"
            assert tarfile.is_tarfile(out / f"{d.name}.tar"), f"{d.name}: tar missing"
            summary = ", ".join(f"{g} {n} ({b} bf16)" for g, (n, b) in sorted(stats.items()))
            print(f"[{name}] {d.name}: OK  {summary}")

    # --copy-to: tars land in the "Drive" folder, local copies are deleted, a rerun skips them
    drive = (root / "drive").resolve()
    out2 = (root / "out2").resolve()
    mm._config.get_config = lambda _name: cfg
    try:
        cli = [
            "--config-name", "t",
            "--vla-checkpoint", str(vla_dir),
            "--vlm-checkpoint", str(vlm_path),
            "--alpha-l", "1.0", "0.3",
            "--out-root", str(out2),
            "--tar",
            "--copy-to", str(drive),
        ]
        mm.main(cli)
        tars = sorted(p.name for p in drive.glob("*.tar"))
        assert tars == ["t_al0.30_av1.00.tar", "t_al1.00_av1.00.tar"], f"--copy-to tars: {tars}"
        assert (drive / "t_merge_mapping.json").exists(), "--copy-to: merge mapping not copied"
        assert not list(drive.glob("*.partial")), "--copy-to: leftover .partial file"
        leftovers = sorted(p.name for p in out2.iterdir() if p.name != "merge_mapping.json")
        assert not leftovers, f"--copy-to: local copies not deleted: {leftovers}"
        mtimes = {p.name: p.stat().st_mtime_ns for p in drive.glob("*.tar")}
        mm.main(cli)  # rerun: everything is already there, so nothing is rewritten
        assert mtimes == {p.name: p.stat().st_mtime_ns for p in drive.glob("*.tar")}, "rerun rewrote tars"
    finally:
        mm._config.get_config = original_get_config
    print(f"[{name}] --copy-to and resume: OK")

    print(f"[{name}] all checks passed")


def main() -> None:
    for pi05 in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            run(pi05, pathlib.Path(tmp))
    print("ALL OK")


if __name__ == "__main__":
    main()
