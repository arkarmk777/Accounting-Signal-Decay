"""CRSP returns in decimal units. CIZ total returns already incorporate delistings."""

import pandas as pd


def total_returns(frame):
    """Use ret_raw, when present, to make reloading normalized legacy files idempotent."""
    raw = pd.to_numeric(frame.get("ret_raw", frame["ret"]), errors="coerce")
    if "dlret" not in frame:
        return raw
    dl = pd.to_numeric(frame["dlret"], errors="coerce")
    return raw.where(dl.isna(), (1 + raw.fillna(0)) * (1 + dl) - 1)


def normalize_legacy(frame):
    if "ret_raw" not in frame:
        frame["ret_raw"] = frame["ret"]
    frame["ret"] = total_returns(frame)
