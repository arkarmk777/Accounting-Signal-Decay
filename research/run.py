"""Reproduce the study from local archives, keeping every intermediate private."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import json
from tempfile import TemporaryDirectory

if __package__:
    from .config import DRAWS
    from .inputs import extract, fingerprint, record, verify
else:
    from config import DRAWS
    from inputs import extract, fingerprint, record, verify

SCRIPTS = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work",
        type=Path,
        default=Path("private"),
        help="Folder containing licensed archives and receiving all output",
    )
    parser.add_argument(
        "--stage",
        choices=["history", "signals", "macro", "regimes", "costs", "validation", "all"],
        default="all",
        help="regimes needs signals, validation needs signals and costs",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Also fit the slower S1–S4 and Markov-switching macro designs",
    )
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=work, prefix="unpack-") as folder:
        execute(args, work, Path(folder))


def execute(args, work, folder):
    def selected(stage):
        return args.stage in ("all", stage)

    def run(name, *flags):
        cmd = [sys.executable, "-u", str(SCRIPTS / (name + ".py")), *flags]
        print("Running", name, *flags, flush=True)
        subprocess.run(cmd, cwd=work, check=True, env={**os.environ, "MPLBACKEND": "Agg"})

    def unpack(stem):
        archive = work / (stem + ".zip")
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing {archive}. See docs/replication.md for input requirements."
            )
        return extract(archive, folder / stem)

    def mark(stage):
        (work / f"{stage}.json").write_text(json.dumps(record(work, stage, digest), indent=2))

    for stage in ["history", "signals", "costs", "regimes", "validation", "macro"]:
        if selected(stage):
            (work / f"{stage}.json").unlink(missing_ok=True)
    if selected("history"):
        path = unpack("yz_data_paper")
        digest = fingerprint(work / "yz_data_paper.zip")
        run("yz_analysis", path, "history")
        mark("history")
    if args.stage in ("all", "signals", "regimes", "costs", "validation"):
        digest = fingerprint(work / "r2000_data.zip")
        data = unpack("r2000_data")
    if selected("signals"):
        run("r2000_yz", data, "--out", "signals", "--boot", str(DRAWS))
        run("r2000_robustness", data, "--results", "signals", "--out", "robustness")
        mark("signals")
    if selected("costs"):
        run("tcost_report", "--full", data, "--inputs", "inputs", "--out", "costs")
        mark("costs")
    if selected("regimes") or selected("validation"):
        verify(work, "signals", digest)
    if selected("validation"):
        verify(work, "costs", digest)
        run("validation", data)
        mark("validation")
    if selected("regimes"):
        for suffix, flags in [("", []), ("_no_covid", ["--drop-covid"])]:
            run(
                "signal_macro_link",
                data,
                "--returns-from",
                "signals",
                "--out",
                "link" + suffix,
                *flags,
            )
            run("signal_regime_scan", data, "--returns", "link", "--out", "scan" + suffix, *flags)
        run("inventory_regime_check", data, "--returns", "link", "--out", "inventory")
        run(
            "report_figures",
            "--link",
            "link",
            "--scan",
            "scan",
            "--scan-nocovid",
            "scan_no_covid",
            "--out",
            "figures",
        )
        mark("regimes")
    if selected("macro"):
        macro = unpack("project_data")
        digest = fingerprint(work / "project_data.zip")
        split = ["--train-end", "2022-12", "--test-start", "2023-01"]
        if not args.extended:
            run("macro_model", macro, "--out", "S3", *split, "--no-markov")
            mark("macro")
            return
        run("macro_model", macro, "--out", "S1")
        run("covid_check", macro, "--out", "S2")
        run("macro_model", macro, "--out", "S3", *split)
        run("macro_model", macro, "--out", "S4", *split, "--drop-covid")
        for first, second in [("S1", "S3"), ("S3", "S4")]:
            run(
                "compare_runs",
                first,
                second,
                "--out",
                f"{first}_vs_{second}",
                "--old-label",
                first,
                "--new-label",
                second,
            )
        run("econ_value", macro, "--out", "economic_value")
        mark("macro")


if __name__ == "__main__":
    main()
