"""Write the LangGap task list for closed_loop_eval.py --benchmark manifest.

LangGap (github.com/YC11Hou/langgap) keeps LIBERO's scenes and changes only the instruction:
40 original tasks + 59 extended ones. Follows LangGap's discover_tasks(), except that max_steps
uses openpi's per-suite limit (220/280/300/520) and task keys are stable path-like strings.
Tasks without an init file get init_file = null (random reset, as in LangGap).

  python scr/langgap_manifest.py --langgap /path/to/langgap --out langgap_tasks.json [--type all|original|extended]
Python 3.8 compatible, standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def bddl_language(path: pathlib.Path) -> str:
    m = re.search(r"\(:language ([^)]+)\)", path.read_text())
    if not m:
        raise SystemExit("%s: no (:language ...) line" % path)
    return m.group(1).strip()


def libero_order(suite: str) -> dict:
    """LIBERO benchmark index of every original task name, so original task_id matches the LIBERO run."""
    try:
        from libero.libero import benchmark
        ts = benchmark.get_benchmark_dict()[suite]()
        return {t.name: i for i, t in enumerate(ts.tasks)}
    except Exception:                     # noqa: BLE001 - LIBERO not importable: fall back to file order
        return {}


def registry_ids(langgap: pathlib.Path) -> dict:
    """(suite, dim, bddl name) -> LangGap task id 40-98, read from task_registry.py without importing it."""
    src = (langgap / "task_registry.py").read_text()
    ids = {}
    for m in re.finditer(r'(\d+):\s*\{"suite":\s*"(\w+)",\s*"dim":\s*"(\w+)",\s*"bddl":\s*"([^"]+)"\}', src):
        ids[(m.group(2), m.group(3), m.group(4))] = int(m.group(1))
    return ids


def build(langgap: pathlib.Path, kind: str, suites) -> list:
    data = langgap / "data"
    bddl_root, init_root = data / "bddl_files", data / "init_files"
    if not bddl_root.is_dir():
        raise SystemExit("%s has no data/bddl_files: is --langgap the LangGap repo root?" % langgap)
    reg = registry_ids(langgap)
    tasks = []
    for suite in suites:
        if kind in ("original", "all"):
            order = libero_order(suite)
            files = sorted((bddl_root / suite / "original").glob("*.bddl"))
            files.sort(key=lambda f: order.get(f.stem, 999))
            for i, f in enumerate(files):
                tasks.append(task(suite, "original", f, init_root / suite / "original" / (f.stem + ".pruned_init"),
                                  order.get(f.stem, i), "%s/orig/%s" % (suite, f.stem)))
        if kind in ("extended", "all"):
            ext = bddl_root / suite / "extended"
            for dim in sorted(d for d in ext.iterdir() if d.is_dir()) if ext.is_dir() else []:
                for f in sorted(dim.glob("*.bddl")):
                    init = init_root / suite / "extended" / dim.name / (f.stem + ".pruned_init")
                    tasks.append(task(suite, "extended/" + dim.name, f, init,
                                      reg.get((suite, dim.name, f.stem), -1),
                                      "%s/ext/%s/%s" % (suite, dim.name, f.stem)))
    return tasks


def task(suite, variant, bddl, init, task_id, key) -> dict:
    return {
        "benchmark": "langgap",
        "suite": suite,
        "variant": variant,
        "task_id": task_id,
        "task_key": key,
        "task_name": bddl.stem,
        "prompt": bddl_language(bddl),
        "bddl_file": str(bddl.resolve()),
        "init_file": str(init.resolve()) if init.is_file() else None,
        "max_steps": MAX_STEPS[suite],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--langgap", required=True, help="LangGap repo root (has data/ and task_registry.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--type", choices=("all", "original", "extended"), default="all")
    p.add_argument("--suites", nargs="+", default=list(SUITES))
    args = p.parse_args()

    tasks = build(pathlib.Path(args.langgap), args.type, args.suites)
    out = pathlib.Path(args.out)               # write + rename: a concurrent reader never sees half a file
    tmp = out.with_name(out.name + ".tmp%d" % os.getpid())
    tmp.write_text(json.dumps(tasks, indent=1) + "\n")
    os.replace(str(tmp), str(out))
    no_init = [t["task_key"] for t in tasks if t["init_file"] is None]
    by = {}
    for t in tasks:
        k = "%s %s" % (t["suite"], t["variant"].split("/")[0])
        by[k] = by.get(k, 0) + 1
    for k in sorted(by):
        print("  %-26s %3d tasks" % (k, by[k]))
    print("%d tasks -> %s" % (len(tasks), args.out))
    if no_init:
        print("%d without an init file (random reset, as in LangGap):" % len(no_init), file=sys.stderr)
        for k in no_init:
            print("  " + k, file=sys.stderr)


if __name__ == "__main__":
    main()
