"""
pull_r2000_data.py  -  Data pull for testing our 20 signals in a Russell 2000 proxy
-------------------------------------------------------------------------------------
Test window: Jan 2014 - Dec 2025 (portfolios formed each June, 2013-2025).

Downloads
  1. CRSP monthly stock file, Jan 2012 - Dec 2025 (all securities; the extra
     year before 2013 gives the May-2013 ranking and lagged market caps)
  2. CRSP names + ETF benchmarks (IWM = iShares Russell 2000, IWB, SPY) to
     validate the proxy
  3. CCM link table (permno <-> gvkey)
  4. Compustat annual fundamentals, FY2009 - FY2025: every item for the 20
     signals + 2 substitutes, plus book-equity items for HML checks
  5. Fama-French factors from Ken French's website (FF3, momentum, FF5),
     monthly, raw zips + parsed CSVs; WRDS ff.factors_monthly as a backup
  6. FRED macro series used by the macro-factor model

Builds
  7. Russell 2000 proxy membership (see build_r2000_proxy for the rules)
  8. The 20 signals (+2 substitutes) at firm-fiscal-year level, with the date
     from which each can be used (June of fiscal year + 1)

Setup (once):   pip install wrds pandas numpy requests
Run:            python pull_r2000_data.py
Output:         ./r2000_data/  and  r2000_data.zip
"""

import io
import os
import zipfile

import numpy as np
import pandas as pd

if __package__:
    from .market import normalize_legacy
else:
    from market import normalize_legacy


CRSP_START, CRSP_END = "2012-01-01", "2025-12-31"
FYEAR_START, FYEAR_END = 2009, 2025  # FY2012 signals need FY2011 lags + 2-yr history
RANK_YEARS = range(2013, 2026)  # June formation years covering 2014-2025 returns
OUT = "r2000_data"
ZIP_NAME = "r2000_data.zip"


# ---------------------------------------------------------------------------
# The 20 selected signals (numbering from Yan & Zheng's 40-signal list)
#   ("ratio", num, den) = NUM / DEN
#   ("chg", var, den)   = (VAR_t - VAR_{t-1}) / DEN_{t-1}
#   ("pct", var)        = VAR_t / VAR_{t-1} - 1
# ---------------------------------------------------------------------------
SIGNALS = {
    1: ("chg", "lt", "at"),  # dLT / LAG AT
    2: ("chg", "lt", "icapt"),  # dLT / LAG ICAPT
    3: ("chg", "lct", "at"),  # dLCT / LAG AT
    5: ("ratio", "dlc", "sale"),  # DLC / SALE
    6: ("chg", "xint", "at"),  # dXINT / LAG AT
    7: ("ratio", "ceqt", "mktcap"),  # CEQT / MKTCAP
    8: ("ratio", "dpact", "ppent"),  # DPACT / PPENT
    10: ("pct", "ppent"),  # %d PPENT
    13: ("chg", "invt", "sale"),  # dINVT / LAG SALE
    17: ("chg", "xint", "lt"),  # dXINT / LAG LT
    20: ("pct", "lt"),  # %d LT
    21: ("ratio", "dltis", "ppent"),  # DLTIS / PPENT
    22: ("chg", "cstk", "xsga"),  # dCSTK / LAG XSGA
    24: ("chg", "lct", "act"),  # dLCT / LAG ACT
    25: ("ratio", "np", "sale"),  # NP / SALE
    26: ("ratio", "ceq", "mktcap"),  # CEQ / MKTCAP
    30: ("ratio", "aqs", "sale"),  # AQS / SALE
    31: ("pct", "xint"),  # %d XINT
    33: ("chg", "dltt", "at"),  # dDLTT / LAG AT
    39: ("chg", "ppent", "lt"),  # dPPENT / LAG LT
}
SUBSTITUTES = {
    23: ("chg", "lt", "ppent"),  # dLT / LAG PPENT
    34: ("chg", "invt", "cogs"),  # dINVT / LAG COGS
}
SIGNAL_ITEMS = [
    "lt",
    "at",
    "icapt",
    "lct",
    "act",
    "dlc",
    "np",
    "sale",
    "cogs",
    "dltis",
    "dltt",
    "ppent",
    "xint",
    "dpact",
    "ceq",
    "ceqt",
    "cstk",
    "xsga",
    "invt",
    "aqs",
    "prcc_f",
    "csho",
]
BOOK_ITEMS = ["seq", "txditc", "pstk", "pstkrv", "pstkl"]  # Fama-French book equity
ID_COLS = ["gvkey", "datadate", "fyear", "fyr", "conm", "sich", "curcd"]

# Ken French data library (monthly files; each zip holds one CSV)
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
}

FRED = {
    "TB3MS": "3-month T-bill rate, monthly",
    "FEDFUNDS": "Effective fed funds rate, monthly",
    "VIXCLS": "VIX close, daily",
    "BAA": "Moody's Baa corporate yield, monthly",
    "AAA": "Moody's Aaa corporate yield, monthly",
    "BAA10Y": "Baa minus 10y Treasury, daily",
    "GDPC1": "Real GDP, quarterly",
    "PNFIC1": "Real private nonres. fixed investment, quarterly",
}

ETF_TICKERS = ["IWM", "IWB", "SPY"]  # Russell 2000, Russell 1000, S&P 500


def sql_list(values):
    return ",".join(f"'{v}'" if isinstance(v, str) else str(int(v)) for v in values)


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)
    return df


# ---------------------------------------------------------------------------
# Ken French website
# ---------------------------------------------------------------------------
def parse_french_monthly(raw_csv_text):
    """Monthly block of a Ken French CSV: rows whose first field is YYYYMM.
    Stops at the first blank/annual section after the monthly rows."""
    header, rows, started = None, [], False
    for line in raw_csv_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not started:
            if len(parts) > 1 and parts[0] == "" and any(parts[1:]):
                header = parts  # e.g. ",Mkt-RF,SMB,HML,RF"
            elif header and len(parts[0]) == 6 and parts[0].isdigit():
                started = True
        if started:
            if len(parts[0]) == 6 and parts[0].isdigit():
                rows.append(parts[: len(header)])
            else:
                break  # end of monthly section
    if header is None or not rows:
        raise ValueError("could not find the monthly table")
    cols = ["yyyymm"] + [h.lower().replace("-", "") for h in header[1:]]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["yyyymm"], format="%Y%m") + pd.offsets.MonthEnd(0)
    return df[["date"] + cols[1:]]  # percent per month, as published


def download_french():
    import requests

    raw_dir = os.path.join(OUT, "french_raw")
    os.makedirs(raw_dir, exist_ok=True)
    parsed = {}
    for key, fname in FRENCH_FILES.items():
        try:
            r = requests.get(
                FRENCH + fname,
                timeout=60,
                headers={"User-Agent": "Mozilla/5.0 (research data pull)"},
            )
            r.raise_for_status()
            with open(os.path.join(raw_dir, fname), "wb") as fh:
                fh.write(r.content)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                inner = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
                text = z.read(inner).decode("latin-1")
            df = parse_french_monthly(text)
            parsed[key] = df
            print(
                f"Ken French {key:4s} ok  {df['date'].min().date()} .. "
                f"{df['date'].max().date()}  columns: {list(df.columns[1:])}"
            )
        except Exception as e:
            print(
                f"Ken French {key:4s} FAILED ({e}) - download manually from "
                f"{FRENCH}{fname} and put it in {raw_dir}"
            )
    if "ff3" in parsed:
        f = parsed["ff3"]
        if "mom" in parsed:
            f = f.merge(
                parsed["mom"].rename(columns={parsed["mom"].columns[1]: "umd"}),
                on="date",
                how="left",
            )
        save(f, "french_carhart_monthly.csv")  # mktrf, smb, hml, rf, umd (%)
    if "ff5" in parsed:
        save(parsed["ff5"], "french_ff5_monthly.csv")
    return parsed


# ---------------------------------------------------------------------------
# Russell 2000 proxy
# ---------------------------------------------------------------------------
def build_r2000_proxy(crsp):
    """Russell-style reconstitution, approximated with CRSP:
      - universe: US-incorporated common stocks on NYSE/AMEX/NASDAQ (REITs and
        financials included in the ranking, as in the Russell indexes)
      - rank day: last trading day of May of year t; price >= $1 that day
      - size: total company market cap (all share classes, summed by PERMCO)
      - members: company ranks 1001-3000; all of a member company's eligible
        share classes are included
      - effective July of year t through June of year t+1
    Differences from the real index: Russell uses its own share counts and
    float adjustment, a banding rule around the 1000/3000 cut-offs (from 2007),
    and IPO additions each quarter. Validate against IWM (see summary)."""
    d = crsp[crsp["eligible"]].copy()
    d = d[d["month"].dt.month == 5]
    d = d[d["prc"] >= 1]
    rows = []
    for t in RANK_YEARS:
        g = d[d["month"].dt.year == t]
        if g.empty:
            continue
        co = g.groupby("permco", as_index=False)["me"].sum()
        co = co[co["me"] > 0].sort_values("me", ascending=False)
        co["rank"] = np.arange(1, len(co) + 1)
        mem = co[(co["rank"] > 1000) & (co["rank"] <= 3000)]
        m = g.merge(mem[["permco", "rank", "me"]].rename(columns={"me": "company_me"}), on="permco")
        m["rank_year"] = t
        m["start"] = pd.Timestamp(f"{t}-07-01")
        m["end"] = pd.Timestamp(f"{t + 1}-06-30")
        rows.append(m[["permno", "permco", "rank_year", "rank", "company_me", "start", "end"]])
        print(
            f"  R2000 proxy {t}: {len(co):,} companies ranked; members "
            f"{len(mem):,} companies / {len(m):,} securities; size range "
            f"${mem['me'].min():,.0f}m - ${mem['me'].max():,.0f}m"
        )
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def compute_signals(comp, links):
    comp = comp.sort_values(["gvkey", "fyear"]).reset_index(drop=True)
    prev_ok = comp.groupby("gvkey")["fyear"].diff().eq(1)

    def lag(col):
        return comp.groupby("gvkey")[col].shift(1).where(prev_ok)

    def safe_div(num, den):
        den = den.where(den > 0)
        return (num / den).replace([np.inf, -np.inf], np.nan)

    def make(spec):
        if spec[0] == "ratio":
            return safe_div(comp[spec[1]], comp[spec[2]])
        if spec[0] == "chg":
            return safe_div(comp[spec[1]] - lag(spec[1]), lag(spec[2]))
        return safe_div(comp[spec[1]], lag(spec[1])) - 1

    sig = comp[["gvkey", "datadate", "fyear", "conm", "sich"]].copy()
    for k in sorted(SIGNALS):
        sig[f"s{k:02d}"] = make(SIGNALS[k])
    for k in sorted(SUBSTITUTES):
        sig[f"sub_s{k:02d}"] = make(SUBSTITUTES[k])
    # years of Compustat history up to this record (paper's 2-year screen)
    sig["comp_years"] = comp.groupby("gvkey").cumcount() + 1

    sig = sig.merge(links[["gvkey", "permno", "linkdt", "linkenddt"]], on="gvkey")
    sig = sig[(sig["datadate"] >= sig["linkdt"]) & (sig["datadate"] <= sig["linkenddt"])]
    sig = (
        sig.drop(columns=["linkdt", "linkenddt"])
        .sort_values(["permno", "datadate"])
        .drop_duplicates(["permno", "datadate"], keep="last")
    )
    # usable from the end of June after the calendar year in which the FY ends
    sig["formation_year"] = sig["datadate"].dt.year + 1
    sig["available_from"] = pd.to_datetime(sig["formation_year"].astype(str) + "-06-30")
    lead = [
        "permno",
        "gvkey",
        "datadate",
        "fyear",
        "formation_year",
        "available_from",
        "comp_years",
        "conm",
        "sich",
    ]
    return sig[lead + [c for c in sig.columns if c.startswith(("s0", "s1", "s2", "s3", "sub_"))]]


# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=False)
    import wrds

    db = wrds.Connection()
    crsp_tables = db.list_tables(library="crsp")

    # ---- 1. CRSP monthly ---------------------------------------------------
    if "msf_v2" in crsp_tables:
        print("Using CRSP CIZ format (crsp.msf_v2)")
        crsp = db.raw_sql(
            f"""
            select permno, permco, mthcaldt as date, mthret as ret, mthretx as retx,
                   mthprc as prc, shrout, siccd, primaryexch, sharetype,
                   securitytype, securitysubtype, usincflg, issuertype,
                   conditionaltype, tradingstatusflg
            from crsp.msf_v2
            where mthcaldt between '{CRSP_START}' and '{CRSP_END}'
        """,
            date_cols=["date"],
        )
        s = lambda c: crsp[c].astype("string").str.strip()  # noqa: E731
        crsp["eligible"] = (
            s("sharetype").eq("NS")
            & s("securitytype").eq("EQTY")
            & s("securitysubtype").eq("COM")
            & s("usincflg").eq("Y")
            & s("issuertype").isin(["ACOR", "CORP", "REIT"])
            & s("primaryexch").isin(["N", "A", "Q"])
        ).fillna(False)
        crsp["common"] = crsp["eligible"] & s("issuertype").isin(["ACOR", "CORP"]).fillna(False)
    else:
        print("Using CRSP legacy format (crsp.msf)")
        crsp = db.raw_sql(
            f"""
            select a.permno, a.permco, a.date, a.ret, a.retx, a.prc, a.shrout,
                   b.shrcd, b.exchcd, b.siccd, c.dlret, c.dlstcd
            from crsp.msf as a
            left join crsp.msenames as b
                   on a.permno = b.permno and b.namedt <= a.date and a.date <= b.nameendt
            left join crsp.msedelist as c
                   on a.permno = c.permno
                  and date_trunc('month', a.date) = date_trunc('month', c.dlstdt)
            where a.date between '{CRSP_START}' and '{CRSP_END}'
        """,
            date_cols=["date"],
        )
        crsp["eligible"] = crsp["shrcd"].isin([10, 11]) & crsp["exchcd"].isin([1, 2, 3])
        crsp["common"] = crsp["eligible"]
        normalize_legacy(crsp)
    crsp["month"] = crsp["date"].dt.to_period("M")
    crsp["prc"] = pd.to_numeric(crsp["prc"], errors="coerce").abs()
    crsp["me"] = crsp["prc"] * pd.to_numeric(crsp["shrout"], errors="coerce") / 1000  # $m
    save(crsp.drop(columns=["month"]), "crsp_monthly.csv")
    print(f"CRSP rows: {len(crsp):,}  {crsp['date'].min().date()} .. {crsp['date'].max().date()}")

    # ---- 2. Names and ETF benchmarks ----------------------------------------
    permnos = sorted(crsp.loc[crsp["eligible"], "permno"].dropna().astype(int).unique())
    try:
        names = db.raw_sql(
            f"""
            select permno, ticker, comnam, namedt, nameenddt
            from crsp.stocknames
            where nameenddt >= '{CRSP_START}'
        """,
            date_cols=["namedt", "nameenddt"],
        )
        save(names[names["permno"].isin(permnos)], "crsp_names.csv")
        etf = names[names["ticker"].isin(ETF_TICKERS)][["permno", "ticker"]].drop_duplicates()
        etf_ret = crsp[crsp["permno"].isin(etf["permno"])][["permno", "date", "ret"]].merge(
            etf, on="permno"
        )
        save(etf_ret, "etf_benchmarks_monthly.csv")
        print(f"ETF benchmarks: {sorted(etf_ret['ticker'].unique())}")
    except Exception as e:
        print("CRSP names / ETF lookup failed (proxy validation will be skipped):", e)

    # ---- 3. CCM links ---------------------------------------------------------
    link_table = "ccmxpf_lnkhist" if "ccmxpf_lnkhist" in crsp_tables else "ccmxpf_linktable"
    links = db.raw_sql(
        f"""
        select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt
        from crsp.{link_table}
        where linktype in ('LU', 'LC') and linkprim in ('P', 'C')
          and lpermno in ({sql_list(permnos)})
          and (linkenddt is null or linkenddt >= '{FYEAR_START}-01-01')
    """,
        date_cols=["linkdt", "linkenddt"],
    )
    links["permno"] = links["permno"].astype(int)
    links["linkenddt"] = links["linkenddt"].fillna(pd.Timestamp("2099-12-31"))
    save(links, "ccm_links.csv")
    gvkeys = sorted(links["gvkey"].unique())
    print(f"CCM links: {links['permno'].nunique():,} permnos -> {len(gvkeys):,} gvkeys")

    # ---- 4. Compustat ---------------------------------------------------------
    available = set(db.describe_table("comp", "funda")["name"].str.lower())
    want = SIGNAL_ITEMS + BOOK_ITEMS
    items = [c for c in want if c in available]
    missing = [c for c in want if c not in available]
    if missing:
        print("WARNING: not in comp.funda:", missing)
    comp = db.raw_sql(
        f"""
        select {", ".join(ID_COLS + items)}
        from comp.funda
        where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
          and fyear between {FYEAR_START} and {FYEAR_END}
          and gvkey in ({sql_list(gvkeys)})
    """,
        date_cols=["datadate"],
    )
    for c in missing:
        comp[c] = np.nan
    comp = comp.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(
        ["gvkey", "fyear"], keep="last"
    )
    comp["mktcap"] = comp["prcc_f"] * comp["csho"]
    # Fama-French book equity: SEQ + TXDITC - preferred (redemption, liquidation, par)
    ps = comp["pstkrv"].fillna(comp["pstkl"]).fillna(comp["pstk"]).fillna(0)
    comp["be_ff"] = comp["seq"] + comp["txditc"].fillna(0) - ps
    save(comp, "compustat_annual_raw.csv")
    print(f"Compustat: {len(comp):,} firm-years, {comp['gvkey'].nunique():,} firms")

    # ---- 5. Factors: WRDS backup ------------------------------------------------
    try:
        ffw = db.raw_sql(
            f"select date, mktrf, smb, hml, rf, umd from ff.factors_monthly "
            f"where date >= '{CRSP_START}'",
            date_cols=["date"],
        )
        save(ffw, "wrds_ff_factors_monthly.csv")
        print(
            f"WRDS ff.factors_monthly: {ffw['date'].min().date()} .. "
            f"{ffw['date'].max().date()} (decimal units)"
        )
    except Exception as e:
        print("WRDS Fama-French pull failed (website files are the main source):", e)
    db.close()

    # ---- 5b. Factors: Ken French website ---------------------------------------
    download_french()

    # ---- 6. FRED ------------------------------------------------------------------
    for sid, desc in FRED.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2010-01-01"
        try:
            save(pd.read_csv(url), f"fred_{sid}.csv")
            print(f"FRED {sid:9s} ok  {desc}")
        except Exception as e:
            print(f"FRED {sid:9s} FAILED - https://fred.stlouisfed.org/series/{sid} ({e})")

    # ---- 7. Russell 2000 proxy --------------------------------------------------
    print("\nBuilding the Russell 2000 proxy")
    mem = save(build_r2000_proxy(crsp), "r2000_proxy_membership.csv")
    c = crsp.dropna(subset=["ret"]).sort_values(["permno", "date"]).copy()
    c["ret"] = pd.to_numeric(c["ret"], errors="coerce")
    c["me_lag"] = c.groupby("permno")["me"].shift(1)
    c = c.merge(mem[["permno", "start", "end"]], on="permno")
    c = c[(c["date"] >= c["start"]) & (c["date"] <= c["end"])]
    c = c[c["me_lag"] > 0].assign(rw=lambda x: x["ret"] * x["me_lag"])
    g = c.groupby("date")
    idx = pd.DataFrame(
        {
            "proxy_vw": g["rw"].sum() / g["me_lag"].sum(),
            "proxy_ew": g["ret"].mean(),
            "n_stocks": g.size(),
        }
    ).reset_index()
    if os.path.exists(os.path.join(OUT, "etf_benchmarks_monthly.csv")):
        e = pd.read_csv(os.path.join(OUT, "etf_benchmarks_monthly.csv"), parse_dates=["date"])
        iwm = e[e["ticker"] == "IWM"].groupby("date")["ret"].first().rename("iwm")
        idx = idx.merge(iwm, left_on="date", right_index=True, how="left")
        ok = idx.dropna(subset=["iwm"])
        if len(ok) > 12:
            te = (ok["proxy_vw"] - ok["iwm"]).std() * np.sqrt(12) * 100
            print(
                f"Proxy vs IWM: correlation {ok['proxy_vw'].corr(ok['iwm']):.3f}, "
                f"tracking error {te:.1f}% a year, {len(ok)} months"
            )
    save(idx, "r2000_proxy_index_monthly.csv")

    # ---- 8. Signals -----------------------------------------------------------
    sig = compute_signals(comp, links)
    sig["in_r2000_proxy"] = sig.set_index(["permno", "formation_year"]).index.isin(
        mem.set_index(["permno", "rank_year"]).index
    )
    save(sig, "signals_annual.csv")
    inr = sig[sig["in_r2000_proxy"]]
    scols = [f"s{k:02d}" for k in sorted(SIGNALS)]
    cov = inr.groupby("formation_year")[scols].apply(lambda d: d.notna().mean()).T
    cov.round(3).to_csv(os.path.join(OUT, "signal_coverage_r2000.csv"))
    print(f"\nSignals: {len(sig):,} permno-years; {len(inr):,} inside the proxy")
    print("Coverage inside the proxy (mean over formation years):")
    print(cov.mean(axis=1).round(2).to_string())

    # ---- 9. Manifest and zip --------------------------------------------------
    manifest = """r2000_data - contents
crsp_monthly.csv                 CRSP monthly, all securities, 2012-2025 (eligible/common flags, me in $m)
crsp_names.csv                   tickers and company names
etf_benchmarks_monthly.csv       IWM, IWB, SPY monthly returns (proxy validation)
ccm_links.csv                    CRSP-Compustat links (LU/LC, P/C)
compustat_annual_raw.csv         Compustat items FY2009-2025, mktcap, FF book equity (be_ff)
signals_annual.csv               20 signals + 2 substitutes, formation_year, in_r2000_proxy flag
signal_coverage_r2000.csv        share of proxy members with each signal, by formation year
r2000_proxy_membership.csv       proxy members: company ranks 1001-3000 at end of May, held Jul-Jun
r2000_proxy_index_monthly.csv    proxy VW/EW returns and stock counts, with IWM for comparison
french_carhart_monthly.csv       Ken French Mkt-RF, SMB, HML, RF, UMD (percent)
french_ff5_monthly.csv           Ken French five factors (percent)
french_raw/                      the original Ken French zip files
wrds_ff_factors_monthly.csv      WRDS copy of Mkt-RF, SMB, HML, RF, UMD (decimal) - backup
fred_*.csv                       macro series for the macro-factor model
"""
    with open(os.path.join(OUT, "MANIFEST.txt"), "w") as fh:
        fh.write(manifest)
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, arcname=os.path.relpath(p, OUT))
    print(f"\nWrote {ZIP_NAME} ({os.path.getsize(ZIP_NAME) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
