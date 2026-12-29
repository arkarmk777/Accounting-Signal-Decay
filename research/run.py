"""Reproduce the study from local archives, keeping every intermediate private."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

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
        choices=["history", "signals", "macro", "regimes", "costs", "all"],
        default="all",
        help="regimes requires completed signals",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Also fit the slower S1–S4 and Markov-switching macro designs",
    )
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)

    def selected(stage):
        return args.stage in ("all", stage)

    def run(name, *flags):
        cmd = [sys.executable, "-u", str(SCRIPTS / (name + ".py")), *flags]
        print("Running", name, *flags, flush=True)
        subprocess.run(cmd, cwd=work, check=True, env={**os.environ, "MPLBACKEND": "Agg"})

    def unpack(stem):
        archive = work / (stem + ".zip")
        if not archive.is_file():
            parser.error(f"Missing {archive}. See docs/replication.md for input requirements.")
        with ZipFile(archive) as data:
            for member in data.infolist():
                if "/" not in member.filename and member.filename.endswith(".csv"):
                    data.extract(member, work / stem)
        return stem

    if selected("history"):
        run("yz_analysis", unpack("yz_data_paper"), "history")
    if args.stage in ("all", "signals", "regimes", "costs"):
        data = unpack("r2000_data")
    if selected("signals"):
        run("r2000_yz", data, "--out", "signals", "--boot", "10000")
        run("r2000_robustness", data, "--results", "signals", "--out", "robustness")
    if selected("costs"):
        run("tcost_report", "--full", data, "--inputs", "inputs", "--out", "costs")
    if selected("regimes"):
        if not (work / "signals/longshort_ew_r2000.csv").exists():
            parser.error("Run --stage signals before --stage regimes.")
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
    if selected("macro"):
        macro = unpack("project_data")
        split = ["--train-end", "2022-12", "--test-start", "2023-01"]
        if not args.extended:
            run("macro_model", macro, "--out", "S3", *split, "--no-markov")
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


if __name__ == "__main__":
    main()
