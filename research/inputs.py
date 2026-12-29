"""Local input checks for the licensed-data pipeline. Keep manifests under --work."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

MARKET = {"crsp_monthly.csv"}
SIGNALS = {"signals_annual.csv", "french_carhart_monthly.csv", "french_ff5_monthly.csv"}
MACRO = {f"fred_{k}.csv" for k in ("AAA", "BAA", "GDPC1", "PNFIC1", "TB3MS", "VIXCLS")}
REQUIRED = {
    "yz_data_paper": MARKET | SIGNALS | {"size_groups.csv"},
    "r2000_data": MARKET
    | SIGNALS
    | MACRO
    | {"etf_benchmarks_monthly.csv", "r2000_proxy_index_monthly.csv"},
    "project_data": MARKET | MACRO | {"ff_factors_monthly.csv"},
}


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(archive, dest):
    """Require a fresh target and check the archive itself before reading files."""
    with ZipFile(archive) as data:
        names = [
            m.filename
            for m in data.infolist()
            if m.filename.endswith(".csv")
            and Path(m.filename).name == m.filename
            and "\\" not in m.filename
        ]
        missing = REQUIRED[archive.stem] - set(names)
        if missing or len(set(names)) != len(names):
            raise ValueError(f"{archive.name}: duplicate CSV or missing inputs {sorted(missing)}")
        dest.mkdir()
        for name in names:
            data.extract(name, dest)
    return str(dest)


def stage_files(work, stage):
    if stage == "signals":
        return [
            work / f"signals/longshort_{w}_{u}.csv"
            for w in ("ew", "vw")
            for u in ("r2000", "r1000", "all", "micro")
        ]
    if stage == "costs":
        return [work / "costs/7_monthly_series.csv", work / "inputs/factors_monthly_pct.csv"]
    return []


def record(work, stage, digest):
    files = stage_files(work, stage)
    for path in files:
        months = pd.read_csv(path, usecols=["month"])["month"]
        expected = pd.period_range("2014-01", "2025-12", freq="M").astype(str)
        if not pd.Index(months).equals(expected):
            raise ValueError(f"{path.name}: expected 144 unique ordered months")
    files += release_files(work, stage)
    if stage in ("regimes", "validation"):
        files.append(work / "signals.json")
    if stage == "validation":
        files.append(work / "costs.json")
    return {
        "archive_sha256": digest,
        "outputs": {str(p.relative_to(work)): fingerprint(p) for p in files},
    }


def verify(work, stage, digest):
    manifest = work / f"{stage}.json"
    if not manifest.exists() or json.loads(manifest.read_text()) != record(work, stage, digest):
        raise ValueError(f"Missing or mismatched {stage} outputs. Repeat --stage {stage}.")


def release_files(work, stage):
    patterns = {
        "signals": [
            "signals/signals_*.csv",
            "signals/bootstrap_*.csv",
            "signals/composite_summary.csv",
            "robustness/*.csv",
        ],
        "costs": [
            "costs/*.csv",
            "inputs/leg_holdings.csv",
            "inputs/leg_stock_returns_monthly.csv",
            "inputs/iwm_monthly_pct.csv",
        ],
        "regimes": ["scan/scan_all_signals.csv", "scan_no_covid/scan_all_signals.csv"],
        "validation": ["validation/*.csv"],
        "history": ["history/alphas_full.csv"],
        "macro": ["S3/tables/05_contemp_fit.csv", "S3/tables/07_predictive_fit.csv"],
    }
    return [path for pattern in patterns[stage] for path in work.glob(pattern)]
