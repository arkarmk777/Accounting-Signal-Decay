"""
pull_tcost_data.py  -  Transaction-cost inputs for the Russell 2000 signal backtest
-------------------------------------------------------------------------------------
Universe: stocks in the Russell 2000 proxy (from r2000_data.zip), July 2012 -
Dec 2025 (12 months of look-back before the first June-2013 formation).
Use --universe all to cover every eligible stock (micro-caps too; much bigger).

Pulls and builds, per stock-month:
  1. CRSP daily -> monthly liquidity (always; this is the core)
       quoted_spread   closing (ask - bid) / midpoint, monthly mean
       cs_spread       Corwin & Schultz (2012) high-low estimator, overnight-adjusted
       ar_spread       Abdi & Ranaldo (2017) close-high-low estimator
       spread_best     quoted spread if >= 10 quote days, else mean of CS and AR
       adv_dollar      average daily dollar volume ($), median_dollar_vol
       share_turnover  monthly volume / shares outstanding
       amihud          mean |ret| / dollar volume x 1e6 (price impact per $1m)
       ret_vol_daily   std. dev. of daily returns (for square-root impact models)
       zero_ret_frac   share of zero-return days (Lesmond et al. 1999)
       prc_end, shrout_end, me_end ($m)
  2. WRDS Intraday Indicators (TAQ): monthly effective, quoted, realized spreads
     and price impact, linked to PERMNO   [if your WRDS subscription has TAQ]
  3. Markit / IHS securities lending: borrow-fee score (DCBS), indicative fee,
     utilisation, linked to PERMNO by CUSIP   [if subscribed]
  4. Compustat short interest (comp.sec_shortint), linked to PERMNO   [if available]
Items 2-4 are optional: the script probes for them, skips what is not
accessible and says so in pull_log.txt.

Setup (once):   pip install wrds pandas numpy
Run:            python pull_tcost_data.py r2000_data.zip
Options:        --universe all   --skip-taq   --skip-lending   --keep-daily
Output:         ./tcost_data/  and  tcost_data.zip
"""

import argparse
import os
import re
import zipfile

import numpy as np
import pandas as pd

OUT = "tcost_data"
ZIP_NAME = "tcost_data.zip"
CHUNK = 800  # permnos per SQL query
NUMERIC = ("double", "numeric", "integer", "bigint", "real", "smallint", "float")
LOG = []

# CRSP daily column names: CIZ (dsf_v2) first, legacy (dsf) second
DAILY_COLS = {
    "date": ["dlycaldt", "date"],
    "prc": ["dlyprc", "prc"],
    "ret": ["dlyret", "ret"],
    "vol": ["dlyvol", "vol"],
    "bid": ["dlybid", "bid"],
    "ask": ["dlyask", "ask"],
    "high": ["dlyhigh", "askhi"],
    "low": ["dlylow", "bidlo"],
    "open": ["dlyopen", "openprc"],
    "numtrd": ["dlynumtrd", "numtrd"],
    "shrout": ["shrout"],
}


def log(msg):
    print(msg, flush=True)
    LOG.append(str(msg))


def sql_list(values):
    return ",".join(f"'{v}'" if isinstance(v, str) else str(int(v)) for v in values)


def chunks(seq, n=CHUNK):
    seq = list(seq)
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def columns(db, lib, table):
    d = db.describe_table(lib, table)
    d["name"] = d["name"].str.lower()
    return d


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
def read_zip_csv(path, name, **kw):
    if os.path.isdir(path):
        return pd.read_csv(os.path.join(path, name), **kw)
    with zipfile.ZipFile(path) as z:
        match = [n for n in z.namelist() if n.split("/")[-1] == name]
        if not match:
            raise FileNotFoundError(f"{name} not in {path}")
        with z.open(match[0]) as fh:
            return pd.read_csv(fh, **kw)


def load_universe(path, which):
    links = read_zip_csv(path, "ccm_links.csv", dtype={"gvkey": str})
    if which == "proxy":
        mem = read_zip_csv(path, "r2000_proxy_membership.csv")
        permnos = sorted(mem["permno"].astype(int).unique())
        log(
            f"Universe: Russell 2000 proxy members, {len(permnos):,} permnos "
            f"(formation years {mem['rank_year'].min()}-{mem['rank_year'].max()})"
        )
    else:
        c = read_zip_csv(path, "crsp_monthly.csv", usecols=["permno", "eligible"])
        permnos = sorted(
            c.loc[c["eligible"].astype(str).str.lower() == "true", "permno"].astype(int).unique()
        )
        log(f"Universe: all eligible CRSP stocks, {len(permnos):,} permnos")
    return permnos, links


# ---------------------------------------------------------------------------
# 1. CRSP daily -> monthly liquidity
# ---------------------------------------------------------------------------
def corwin_schultz(g):
    """Two-day Corwin-Schultz spread on consecutive trading days, with the
    overnight adjustment of Corwin & Schultz (2012, sec. 2.3). Negative
    two-day estimates are set to zero before averaging."""
    h0, l0, c0 = g["high"].values, g["low"].values, g["prc"].values
    h1, l1 = np.roll(h0, -1), np.roll(l0, -1)
    # gap up (next low above today's close): shift next day's range down;
    # gap down (next high below today's close): shift it up
    adj = np.where(l1 > c0, c0 - l1, np.where(h1 < c0, c0 - h1, 0.0))
    h1, l1 = h1 + adj, l1 + adj
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.log(h0 / l0) ** 2 + np.log(h1 / l1) ** 2
        gamma = np.log(np.maximum(h0, h1) / np.minimum(l0, l1)) ** 2
        k = 3 - 2 * np.sqrt(2)
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    s = np.maximum(s, 0)
    s[-1] = np.nan  # no next day
    s[~g["next_ok"].values] = np.nan
    return s


def abdi_ranaldo_terms(g):
    """(c_t - eta_t)(c_t - eta_{t+1}); monthly spread = sqrt(max(4 * mean, 0))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = (np.log(g["high"].values) + np.log(g["low"].values)) / 2
        c = np.log(g["prc"].values)
    term = (c - eta) * (c - np.roll(eta, -1))
    term[-1] = np.nan
    term[~g["next_ok"].values] = np.nan
    return term


def daily_to_monthly(d, legacy):
    d = d.sort_values(["permno", "date"]).copy()
    for c in ["prc", "ret", "vol", "bid", "ask", "high", "low", "shrout"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    raw_prc = d["prc"]
    d["prc"] = d["prc"].abs()
    d["month"] = d["date"].dt.to_period("M")

    # closing quoted spread
    q_ok = (d["bid"] > 0) & (d["ask"] > d["bid"])
    mid = (d["bid"] + d["ask"]) / 2
    d["qs"] = ((d["ask"] - d["bid"]) / mid).where(q_ok)
    d.loc[d["qs"] > 0.5, "qs"] = np.nan

    # volume measures
    d["dv"] = d["prc"] * d["vol"]
    d["amihud"] = (d["ret"].abs() / d["dv"]).where(d["dv"] > 0) * 1e6

    # high-low estimators on actual trading days only
    trade = (d["vol"] > 0) & (d["high"] > 0) & (d["low"] > 0) & (d["high"] >= d["low"])
    if legacy:
        trade &= raw_prc > 0  # negative price = bid/ask midpoint, no trade
    t = d[trade].copy()
    gap = t.groupby("permno")["date"].shift(-1) - t["date"]
    t["next_ok"] = gap.le(pd.Timedelta(days=5)).values  # consecutive sessions
    t["cs"] = np.nan
    t["ar_term"] = np.nan
    for _, idx in t.groupby("permno").indices.items():
        g = t.iloc[idx]
        t.iloc[idx, t.columns.get_loc("cs")] = corwin_schultz(g)
        t.iloc[idx, t.columns.get_loc("ar_term")] = abdi_ranaldo_terms(g)

    d["is_trade"] = (d["vol"] > 0).astype(int)
    d["is_zero_ret"] = (d["ret"] == 0).astype(float).where(d["ret"].notna())
    gm = d.groupby(["permno", "month"])
    m = pd.DataFrame(
        {
            "n_days": gm.size(),
            "n_trade_days": gm["is_trade"].sum(),
            "n_quote_days": gm["qs"].count(),
            "quoted_spread": gm["qs"].mean(),
            "adv_dollar": gm["dv"].mean(),
            "median_dollar_vol": gm["dv"].median(),
            "volume_shares": gm["vol"].sum(),
            "amihud": gm["amihud"].mean(),
            "ret_vol_daily": gm["ret"].std(),
            "zero_ret_frac": gm["is_zero_ret"].mean(),
            "prc_end": gm["prc"].last(),
            "shrout_end": gm["shrout"].last(),
        }
    )
    tm = t.groupby(["permno", "month"])
    m["cs_spread"] = tm["cs"].mean()
    ar_mean = tm["ar_term"].mean()
    m["ar_spread"] = np.sqrt(np.maximum(4 * ar_mean, 0))
    m["share_turnover"] = m["volume_shares"] / (m["shrout_end"] * 1000)
    m["me_end"] = m["prc_end"] * m["shrout_end"] / 1000  # $m
    hl = m[["cs_spread", "ar_spread"]].mean(axis=1)
    m["spread_best"] = m["quoted_spread"].where(m["n_quote_days"] >= 10, hl)
    m["spread_source"] = np.where(m["n_quote_days"] >= 10, "quoted", "high_low")
    return m.reset_index()


def pull_crsp_daily(db, permnos, start, end, keep_daily):
    tables = db.list_tables(library="crsp")
    table = "dsf_v2" if "dsf_v2" in tables else "dsf"
    legacy = table == "dsf"
    avail = set(columns(db, "crsp", table)["name"])
    sel = {}
    for alias, cands in DAILY_COLS.items():
        src = next((c for c in cands if c in avail), None)
        if src:
            sel[alias] = src
    missing = [
        a
        for a in ["date", "prc", "ret", "vol", "bid", "ask", "high", "low", "shrout"]
        if a not in sel
    ]
    if missing:
        raise RuntimeError(f"crsp.{table} lacks columns for {missing}; found {sorted(avail)}")
    log(f"CRSP daily: crsp.{table}, columns {sel}")
    collist = ", ".join(f"{src} as {alias}" for alias, src in sel.items())
    datecol = sel["date"]

    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    monthly = []
    if keep_daily:
        os.makedirs(os.path.join(OUT, "daily"), exist_ok=True)
    for y in years:
        lo = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01")).date()
        hi = min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31")).date()
        parts = []
        for ch in chunks(permnos):
            q = f"""select permno, {collist} from crsp.{table}
                    where {datecol} between '{lo}' and '{hi}'
                      and permno in ({sql_list(ch)})"""
            parts.append(db.raw_sql(q, date_cols=["date"]))
        d = pd.concat(parts, ignore_index=True)
        if keep_daily:
            d.to_csv(os.path.join(OUT, "daily", f"crsp_daily_{y}.csv.gz"), index=False)
        m = daily_to_monthly(d, legacy)
        monthly.append(m)
        log(
            f"  {y}: {len(d):,} daily rows -> {len(m):,} stock-months; median "
            f"quoted spread {m['quoted_spread'].median() * 100:.2f}%, CS "
            f"{m['cs_spread'].median() * 100:.2f}%, AR {m['ar_spread'].median() * 100:.2f}%"
        )
    out = pd.concat(monthly, ignore_index=True)
    out["month"] = out["month"].astype(str)
    return out


# ---------------------------------------------------------------------------
# 2. WRDS Intraday Indicators (TAQ)
# ---------------------------------------------------------------------------
def pull_taq_iid(db, permnos, start, end):
    libs = set(db.list_libraries())
    if "taqmsec" not in libs:
        log("TAQ: library taqmsec not accessible - skipped")
        return None
    iid = sorted(t for t in db.list_tables("taqmsec") if re.fullmatch(r"wrds_iid_\d{4}", t))
    years = [
        y
        for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
        if f"wrds_iid_{y}" in iid
    ]
    if not years:
        log("TAQ: no WRDS Intraday Indicator tables (taqmsec.wrds_iid_YYYY) - skipped")
        return None

    # CRSP-TAQ link table
    link_tab = None
    for lib in sorted(library for library in libs if library.startswith("wrdsapps")):
        try:
            for t in db.list_tables(lib):
                if "taqm" in t and "link" in t:
                    cols = set(columns(db, lib, t)["name"])
                    if {"permno", "sym_root", "date"} <= cols:
                        link_tab = (lib, t, "sym_suffix" in cols)
                        break
        except Exception:
            continue
        if link_tab:
            break
    if link_tab is None:
        log("TAQ: no CRSP-TAQ link table found in wrdsapps* libraries - skipped")
        return None
    lib, t, has_suf = link_tab
    suf = "coalesce(sym_suffix, '')" if has_suf else "''"
    log(f"TAQ: link table {lib}.{t}; indicator tables {years[0]}-{years[-1]}")
    lk = []
    for ch in chunks(permnos):
        lk.append(
            db.raw_sql(f"""
            select permno, sym_root, {suf} as sym_suffix,
                   date_trunc('month', date) as month, count(*) as n
            from {lib}.{t}
            where permno in ({sql_list(ch)})
              and date between '{start}' and '{end}'
            group by permno, sym_root, {suf}, date_trunc('month', date)""")
        )
    lk = pd.concat(lk, ignore_index=True)
    lk = lk.sort_values("n").drop_duplicates(["sym_root", "sym_suffix", "month"], keep="last")
    roots = sorted(lk["sym_root"].dropna().unique())

    cols = columns(db, "taqmsec", f"wrds_iid_{years[-1]}")
    pat = re.compile(r"(effectivespread|quotedspread|realizedspread|priceimpact).*percent")
    num = cols[cols["type"].str.lower().str.startswith(NUMERIC)]
    measures = [c for c in num["name"] if pat.search(c)]
    if not measures:
        log(
            f"TAQ: no spread columns recognised in wrds_iid tables ({list(cols['name'])[:30]}...) - skipped"
        )
        return None
    iid_suf = "coalesce(sym_suffix, '')" if "sym_suffix" in set(cols["name"]) else "''"
    log(f"TAQ: monthly averages of {measures}")
    avg = ", ".join(f"avg({c}) as {c}" for c in measures)
    out = []
    for y in years:
        for ch in chunks(roots, 1500):
            out.append(
                db.raw_sql(f"""
                select sym_root, {iid_suf} as sym_suffix,
                       date_trunc('month', date) as month, count(*) as taq_days, {avg}
                from taqmsec.wrds_iid_{y}
                where sym_root in ({sql_list(ch)})
                  and date between '{start}' and '{end}'
                group by sym_root, {iid_suf}, date_trunc('month', date)""")
            )
        log(f"  TAQ {y} done")
    taq = pd.concat(out, ignore_index=True)
    taq = taq.merge(
        lk[["permno", "sym_root", "sym_suffix", "month"]], on=["sym_root", "sym_suffix", "month"]
    )
    taq["month"] = pd.to_datetime(taq["month"]).dt.to_period("M").astype(str)
    log(f"TAQ: {len(taq):,} stock-months, {taq['permno'].nunique():,} permnos")
    return taq


# ---------------------------------------------------------------------------
# 3. Securities lending (Markit / IHS)
# ---------------------------------------------------------------------------
def pull_lending(db, permnos, start, end):
    libs = sorted(
        library for library in db.list_libraries() if re.search(r"markit|ihs|msf", library)
    )
    found = None
    for lib in libs:
        try:
            tabs = db.list_tables(lib)
        except Exception:
            continue
        for t in tabs:
            try:
                cols = columns(db, lib, t)
            except Exception:
                continue
            names = set(cols["name"])
            cus = next((c for c in cols["name"] if "cusip" in c), None)
            dat = next((c for c in ["datadate", "date"] if c in names), None)
            num = cols[cols["type"].str.lower().str.startswith(NUMERIC)]
            meas = [
                c
                for c in num["name"]
                if re.search(r"dcbs|fee|rebate|util|lendable|onloan|shortloan|daystocover", c)
            ]
            if cus and dat and any(re.search(r"dcbs|fee", m) for m in meas):
                found = (lib, t, cus, dat, meas)
                break
        if found:
            break
    if not found:
        log(
            "Securities lending: no Markit/IHS table with CUSIP and fee data accessible - "
            "skipped (use an assumed borrow cost in the backtest)"
        )
        return None
    lib, t, cus, dat, meas = found
    log(f"Securities lending: {lib}.{t}, measures {meas}")

    names = db.raw_sql(
        f"""select permno, ncusip, namedt, nameenddt from crsp.stocknames
                           where permno in ({sql_list(permnos)}) and ncusip is not null""",
        date_cols=["namedt", "nameenddt"],
    )
    cusips = sorted(names["ncusip"].str[:8].unique())
    avg = ", ".join(f"avg({c}) as {c}" for c in meas)
    out = []
    for ch in chunks(cusips, 1500):
        out.append(
            db.raw_sql(
                f"""
            select substr({cus}, 1, 8) as ncusip, date_trunc('month', {dat}) as month,
                   count(*) as lend_days, {avg}
            from {lib}.{t}
            where {dat} between '{start}' and '{end}'
              and substr({cus}, 1, 8) in ({sql_list(ch)})
            group by substr({cus}, 1, 8), date_trunc('month', {dat})""",
                date_cols=["month"],
            )
        )
    lend = pd.concat(out, ignore_index=True)
    lend = lend.merge(names, on="ncusip")
    lend = lend[(lend["month"] >= lend["namedt"]) & (lend["month"] <= lend["nameenddt"])]
    lend = lend.drop(columns=["namedt", "nameenddt"]).drop_duplicates(["permno", "month"])
    lend["month"] = lend["month"].dt.to_period("M").astype(str)
    log(f"Securities lending: {len(lend):,} stock-months, {lend['permno'].nunique():,} permnos")
    return lend


# ---------------------------------------------------------------------------
# 4. Compustat short interest
# ---------------------------------------------------------------------------
def pull_short_interest(db, permnos, links, start, end):
    try:
        cols = set(columns(db, "comp", "sec_shortint")["name"])
    except Exception:
        log("Short interest: comp.sec_shortint not accessible - skipped")
        return None
    keep = [c for c in ["gvkey", "iid", "datadate", "shortint", "shortintadj"] if c in cols]
    lk = links[links["permno"].isin(permnos)].copy()
    lk["linkdt"] = pd.to_datetime(lk["linkdt"])
    lk["linkenddt"] = pd.to_datetime(lk["linkenddt"])
    out = []
    for ch in chunks(sorted(lk["gvkey"].unique()), 1500):
        out.append(
            db.raw_sql(
                f"""
            select {", ".join(keep)} from comp.sec_shortint
            where datadate between '{start}' and '{end}'
              and gvkey in ({sql_list(ch)})""",
                date_cols=["datadate"],
            )
        )
    si = pd.concat(out, ignore_index=True)
    si = si.merge(lk[["gvkey", "permno", "linkdt", "linkenddt"]], on="gvkey")
    si = si[(si["datadate"] >= si["linkdt"]) & (si["datadate"] <= si["linkenddt"])]
    si = si.drop(columns=["linkdt", "linkenddt"])
    si["month"] = si["datadate"].dt.to_period("M").astype(str)
    log(f"Short interest: {len(si):,} reports, {si['permno'].nunique():,} permnos")
    return si


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "data",
        nargs="?",
        default="r2000_data.zip",
        help="r2000_data.zip from pull_r2000_data.py (or its folder)",
    )
    ap.add_argument("--universe", choices=["proxy", "all"], default="proxy")
    ap.add_argument("--start", default="2012-07-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--skip-taq", action="store_true")
    ap.add_argument("--skip-lending", action="store_true")
    ap.add_argument(
        "--keep-daily", action="store_true", help="also save the raw CRSP daily rows (large)"
    )
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    permnos, links = load_universe(a.data, a.universe)
    import wrds

    db = wrds.Connection()

    liq = pull_crsp_daily(db, permnos, a.start, a.end, a.keep_daily)
    liq.to_csv(os.path.join(OUT, "crsp_monthly_liquidity.csv"), index=False)
    files = ["crsp_monthly_liquidity.csv"]

    optional = []
    if not a.skip_taq:
        optional.append(
            ("taq_monthly_spreads.csv", lambda: pull_taq_iid(db, permnos, a.start, a.end))
        )
    if not a.skip_lending:
        optional.append(("lending_monthly.csv", lambda: pull_lending(db, permnos, a.start, a.end)))
    optional.append(
        ("short_interest.csv", lambda: pull_short_interest(db, permnos, links, a.start, a.end))
    )
    for fname, fn in optional:
        try:
            df = fn()
        except Exception as e:  # never lose the core pull
            log(f"{fname}: failed ({type(e).__name__}: {e}) - skipped")
            df = None
        if df is not None and len(df):
            df.to_csv(os.path.join(OUT, fname), index=False)
            files.append(fname)
    db.close()

    # summary by year: cross-sectional medians, averaged over months
    s = (
        liq.assign(year=liq["month"].str[:4])
        .groupby(["year", "month"])[
            ["quoted_spread", "cs_spread", "ar_spread", "spread_best", "adv_dollar", "amihud"]
        ]
        .median()
        .groupby(level=0)
        .mean()
    )
    s[["quoted_spread", "cs_spread", "ar_spread", "spread_best"]] *= 100
    s["adv_dollar"] /= 1e6
    s = s.round(3).rename(
        columns={
            "quoted_spread": "quoted_%",
            "cs_spread": "cs_%",
            "ar_spread": "ar_%",
            "spread_best": "best_%",
            "adv_dollar": "adv_$m",
        }
    )
    s.to_csv(os.path.join(OUT, "summary_by_year.csv"))
    log("\nMedian stock, by year (spreads are full round-trip, % of price):")
    log(s.to_string())

    manifest = f"""tcost_data - contents (universe: {a.universe}, {a.start} to {a.end})
crsp_monthly_liquidity.csv  per permno-month: quoted_spread, cs_spread, ar_spread,
                            spread_best (+ spread_source), adv_dollar ($), median_dollar_vol,
                            share_turnover, amihud (|ret| per $1m traded), ret_vol_daily,
                            zero_ret_frac, prc_end, shrout_end (000s), me_end ($m)
taq_monthly_spreads.csv     WRDS Intraday Indicators monthly averages (% spreads), if accessible
lending_monthly.csv         Markit/IHS borrow-fee score, fees, utilisation, if accessible
short_interest.csv          Compustat short interest (shares), if accessible
summary_by_year.csv         cross-sectional medians by year
pull_log.txt                what was pulled, what was skipped and why
Spreads are full (round-trip) proportional spreads; one-way cost = half the spread.
"""
    with open(os.path.join(OUT, "MANIFEST.txt"), "w") as fh:
        fh.write(manifest)
    with open(os.path.join(OUT, "pull_log.txt"), "w") as fh:
        fh.write("\n".join(LOG))
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(OUT):
            for f in fs:
                p = os.path.join(root, f)
                z.write(p, arcname=os.path.relpath(p, OUT))
    print(f"\nWrote {ZIP_NAME} ({os.path.getsize(ZIP_NAME) / 1e6:.1f} MB). Files: {files}")


if __name__ == "__main__":
    main()
