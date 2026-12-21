#!/usr/bin/env python3
"""Write a model's benchmark results as per-table files for compare_bench.py.

Usage: export_bench.py MODEL BENCH_JSON OUT_DIR [--artifacts-dir DIR --log-dir DIR] [TABLE ...]

model-bench keeps results in benchmarks.json: the model's own (committed) one,
or with --artifacts-dir and --log-dir the night's copy, whose raw evidence
(completion hashes, C1 matches) model-bench keeps under the log directory.
This rebuilds each table's per-target artifact with model-bench's own
`legacy_artifact` and writes it to OUT_DIR as one file per table, workload and
mode, the layout compare_bench.py reads:

    <table>-gufo.json            single-user, memory and loading tables
    <table>-gufo-<mode>.json     multi-user tables, one per mode (ar, dflash2, mtp)

<table> is a workload's table id (`single-drafter-repetition-q4`,
`multi-mixed-mtp-q4`), BENCH_JSON is the config the night measured with, and
TABLE (a table id of BENCH_JSON, as `run --table` takes it) limits the export
to the tables a run just measured. Only Gufo's results are written, and a
table with only TODO results writes no file.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo.model_bench import store  # noqa: E402
from gufo.model_bench.cli import _evidence_dir  # noqa: E402
from gufo.model_bench.config import load_config  # noqa: E402

TARGET = "gufo"


def measured(config, table, mode):
    """Whether a table has a result past TODO: a value, or a row model-bench could not measure."""
    document = store.load(config)
    if document is None:
        return False
    slot = store.slot(config, table, TARGET, mode)
    return any(result["status"] != "todo" and not result.get("declared")
               for result in store.slot_results(document, slot, store.platform(config, document)))


def leaves(table):
    """The tables a marked table stores its results under: its workloads, or itself."""
    return table.workload_tables() or [table]


def export(config, out, wanted):
    written = []
    for table in config.tables():
        if wanted and table.id not in wanted:
            continue
        measured_config = config.for_table(table)
        if table.kind == "multi":
            modes = list(table.spec.get("modes", ["ar"]))
            if "ar" not in modes:
                # The isolated C1 AR control the speculative cohorts are checked against.
                modes = ["ar", *modes]
        else:
            modes = [None]
        for leaf in leaves(table):
            for mode in modes:
                if not measured(measured_config, leaf, mode):
                    continue
                artifact = store.legacy_artifact(measured_config, leaf, TARGET, mode)
                name = f"{leaf.id}-{TARGET}" + (f"-{mode}" if mode else "") + ".json"
                (out / name).write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n")
                written.append(name)
    return written


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("tables", nargs="*")
    args = parser.parse_intermixed_args(args)
    if (args.artifacts_dir is None) != (args.log_dir is None):
        parser.error("--artifacts-dir and --log-dir go together")
    config = load_config(ROOT, args.model, args.config.resolve())
    if args.artifacts_dir is not None:
        config.artifacts_override = args.artifacts_dir.resolve()
        config.evidence_dir = _evidence_dir(argparse.Namespace(
            log_dir=args.log_dir.resolve(), model=args.model, artifacts_dir=args.artifacts_dir))
    known = {table.id for table in config.tables()}
    unknown = sorted(set(args.tables) - known)
    if unknown:
        parser.error(f"unknown table(s) for {args.model}: {', '.join(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    export(config, args.out, set(args.tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())
