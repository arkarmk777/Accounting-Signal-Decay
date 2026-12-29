"""
pull_yz_data.py  -  Data pull for replicating Yan & Zheng (2017) on our 20 signals,
                    across all stocks and by size group (Russell 1000 / Russell 2000
                    band / micro-caps)
-------------------------------------------------------------------------------------
Periods (choose with --period):
  paper  Jul 1963 - Dec 2013   the paper's own sample (default)
  post   Jan 2014 - Dec 2025   the earlier Russell 2000 test window (same as the
                               old pull_r2000_data.py)
  full   Jul 1963 - Dec 2025   both, for one pre/post comparison

Downloads
  1. CRSP monthly stock file for the period (all securities; one extra year before
     the first formation gives the first May ranking and lagged market caps)
  2. CRSP names + ETF benchmarks (IWM, IWB, SPY; these start in 2000, so before
     2000 the size groups cannot be checked against an index)
  3. CCM link table (permno <-> gvkey)
  4. Compustat annual fundamentals: every item for the 20 signals + 2 substitutes,
     book-equity items, and each firm's first year on Compustat (for the paper's
     two-year screen)
  5. Fama-French factors from Ken French's website (FF3, momentum, FF5),
     monthly; WRDS ff.factors_monthly as a backup
  6. FRED series, including the NBER recession indicator (paper's Table 5)

Builds
  7. Size groups each year: company rank by total market cap at the end of May
       ranks 1-1000      -> R1000
       ranks 1001-3000   -> R2000   (the Russell 2000 band)
       ranks above 3000  -> micro
     plus rank_pct (rank / number ranked) for a percentile-based check.
     NASDAQ enters CRSP in Dec 1972, so before the 1973 ranking fewer than 3,000
     companies are ranked and the bands are not comparable (flag: nasdaq_covered).
  8. The 20 signals (+2 substitutes) at firm-fiscal-year level, with the date from
     which each can be used (end of June of fiscal year-end calendar year + 1),
     each firm-year's size group, and years on Compustat

Not downloadable here: the Baker-Wurgler sentiment index (paper's Table 5). Get it
from Jeffrey Wurgler's website and put it in the output folder by hand.

Setup (once):   pip install wrds pandas numpy requests
Run:            python pull_yz_data.py                  (paper period)
                python pull_yz_data.py --period full
Output:         ./yz_data_<period>/  and  yz_data_<period>.zip
"""

import argparse
import io
import os
import zipfile

import numpy as np
import pandas as pd
import requests
import wrds

# first June formation year, last calendar year of returns
PERIODS = {
    "paper": (1963, 2013),
    "post": (2013, 2025),
    "full": (1963, 2025),
}
NASDAQ_FIRST_RANK_YEAR = 1973  # first May ranking with NASDAQ in CRSP

# Set by configure()
PERIOD = CRSP_START = CRSP_END = OUT = ZIP_NAME = None
FYEAR_START = FYEAR_END = None
RANK_YEARS = range(0)


def configure(period):
    global PERIOD, CRSP_START, CRSP_END, FYEAR_START, FYEAR_END, RANK_YEARS, OUT, ZIP_NAME
    first, last = PERIODS[period]
    PERIOD = period
    CRSP_START = f"{first - 1}-01-01"  # May ranking and lagged market caps
    CRSP_END = f"{last}-12-31"
    FYEAR_START = first - 4  # lagged items for the first formation
    FYEAR_END = last
    RANK_YEARS = range(first, last + 1)
    OUT = f"yz_data_{period}"
    ZIP_NAME = f"{OUT}.zip"
    os.makedirs(OUT, exist_ok=True)
    print(
        f"Period '{period}': CRSP {CRSP_START} .. {CRSP_END}; "
        f"Compustat FY{FYEAR_START}-FY{FYEAR_END}; formations {first}-{last}"
    )


# ---------------------------------------------------------------------------
# The 20 selected signals (numbering = rank in Yan & Zheng's Table 6)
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
COMP_FILTER = "indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'"

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
}

FRED = {
    "USREC": "NBER recession indicator, monthly (paper Table 5)",
    "TB3MS": "3-month T-bill rate, monthly",
    "FEDFUNDS": "Effective fed funds rate, monthly",
    "VIXCLS": "VIX close, daily (from 1990)",
    "BAA": "Moody's Baa corporate yield, monthly",
    "AAA": "Moody's Aaa corporate yield, monthly",
    "BAA10Y": "Baa minus 10y Treasury, daily",
    "GDPC1": "Real GDP, quarterly",
    "PNFIC1": "Real private nonres. fixed investment, quarterly",
}

ETF_TICKERS = ["IWM", "IWB", "SPY"]  # Russell 2000, Russell 1000, S&P 500
GROUP_BENCHMARK = {"R2000": "IWM", "R1000": "IWB"}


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
# Size groups (Russell-style ranking)
# ---------------------------------------------------------------------------
def build_size_groups(crsp):
    """Russell-style annual ranking, approximated with CRSP:
      - universe: US-incorporated common stocks on NYSE/AMEX/NASDAQ (REITs and
        financials included in the ranking, as in the Russell indexes)
      - rank day: last trading day of May of year t; price >= $1 that day
      - size: total company market cap (all share classes, summed by PERMCO)
      - groups: ranks 1-1000 R1000, 1001-3000 R2000, above 3000 micro
      - effective July of year t through June of year t+1
    Differences from the real indexes: Russell's own share counts and float
    adjustment, banding around the cut-offs (from 2007), quarterly IPO additions
    (from 2004). Before the 1973 ranking CRSP has no NASDAQ stocks."""
    d = crsp[crsp["eligible"] & (crsp["month"].dt.month == 5) & (crsp["prc"] >= 1)]
    rows, warned = [], False
    for t in RANK_YEARS:
        g = d[d["month"].dt.year == t]
        if g.empty:
            continue
        co = g.groupby("permco", as_index=False)["me"].sum()
        co = co[co["me"] > 0].sort_values("me", ascending=False).reset_index(drop=True)
        co["rank"] = np.arange(1, len(co) + 1)
        co["n_ranked"] = len(co)
        co["rank_pct"] = co["rank"] / len(co)
        co["size_group"] = np.select(
            [co["rank"] <= 1000, co["rank"] <= 3000], ["R1000", "R2000"], "micro"
        )
        m = g[["permno", "permco"]].merge(co.rename(columns={"me": "company_me"}), on="permco")
        m["rank_year"] = t
        m["nasdaq_covered"] = t >= NASDAQ_FIRST_RANK_YEAR
        m["start"] = pd.Timestamp(f"{t}-07-01")
        m["end"] = pd.Timestamp(f"{t + 1}-06-30")
        rows.append(m)
        n = co["size_group"].value_counts()
        r2 = co[co["size_group"] == "R2000"]
        size_range = f"; R2000 ${r2['me'].min():,.0f}m - ${r2['me'].max():,.0f}m" if len(r2) else ""
        print(
            f"  {t}: {len(co):,} companies ranked; R1000 {n.get('R1000', 0):,}, "
            f"R2000 {n.get('R2000', 0):,}, micro {n.get('micro', 0):,}{size_range}"
        )
        if t < NASDAQ_FIRST_RANK_YEAR and not warned:
            print(
                "  NOTE: no NASDAQ stocks in CRSP before Dec 1972, so the size "
                "bands before 1973 are not comparable"
            )
            warned = True
    cols = [
        "permno",
        "permco",
        "rank_year",
        "rank",
        "n_ranked",
        "rank_pct",
        "size_group",
        "company_me",
        "nasdaq_covered",
        "start",
        "end",
    ]
    return pd.concat(rows, ignore_index=True)[cols]


def size_group_returns(crsp, groups):
    """Monthly VW and EW returns of each size group, for checking against ETFs."""
    c = crsp[["permno", "date", "ret", "me"]].sort_values(["permno", "date"]).copy()
    c["ret"] = pd.to_numeric(c["ret"], errors="coerce")
    c["me_lag"] = c.groupby("permno")["me"].shift(1)
    c = c.dropna(subset=["ret"])
    c["rank_year"] = np.where(c["date"].dt.month >= 7, c["date"].dt.year, c["date"].dt.year - 1)
    c = c.merge(groups[["permno", "rank_year", "size_group"]], on=["permno", "rank_year"])
    c = c[c["me_lag"] > 0].assign(rw=lambda x: x["ret"] * x["me_lag"])
    g = c.groupby(["size_group", "date"])
    return pd.DataFrame(
        {"vw": g["rw"].sum() / g["me_lag"].sum(), "ew": g["ret"].mean(), "n_stocks": g.size()}
    ).reset_index()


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
    # years on Compustat up to this record, counted from the firm's first year in
    # the whole database (paper's two-year screen: keep comp_years >= 2)
    sig["comp_years"] = (comp["fyear"] - comp["first_fyear"] + 1).fillna(
        comp.groupby("gvkey").cumcount() + 1
    )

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
def main(period):
    configure(period)
    db = wrds.Connection()
    crsp_tables = db.list_tables(library="crsp")

    # ---- 1. CRSP monthly ---------------------------------------------------
    if "msf_v2" in crsp_tables:
        print("Using CRSP CIZ format (crsp.msf_v2); mthret includes delisting returns")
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
        print("Using CRSP legacy format (crsp.msf); ret is adjusted for delisting")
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
        # share codes 10/11 = US-incorporated ordinary common stock (the paper's screen)
        crsp["eligible"] = crsp["shrcd"].isin([10, 11]) & crsp["exchcd"].isin([1, 2, 3])
        crsp["common"] = crsp["eligible"]
        r = pd.to_numeric(crsp["ret"], errors="coerce")
        dl = pd.to_numeric(crsp["dlret"], errors="coerce")
        crsp["ret_raw"] = r
        crsp["ret"] = np.where(dl.notna(), (1 + r.fillna(0)) * (1 + dl) - 1, r)
    crsp["month"] = crsp["date"].dt.to_period("M")
    crsp["prc"] = pd.to_numeric(crsp["prc"], errors="coerce").abs()
    crsp["me"] = crsp["prc"] * pd.to_numeric(crsp["shrout"], errors="coerce") / 1000  # $m
    # paper's financials screen: one-digit SIC of 6
    crsp["financial"] = (pd.to_numeric(crsp["siccd"], errors="coerce") // 1000).eq(6)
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
        print("CRSP names / ETF lookup failed (size-group validation skipped):", e)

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
        where {COMP_FILTER}
          and fyear between {FYEAR_START} and {FYEAR_END}
          and gvkey in ({sql_list(gvkeys)})
    """,
        date_cols=["datadate"],
    )
    first = db.raw_sql(f"""
        select gvkey, min(fyear) as first_fyear
        from comp.funda
        where {COMP_FILTER} and gvkey in ({sql_list(gvkeys)})
        group by gvkey
    """)
    for c in missing:
        comp[c] = np.nan
    comp = (
        comp.sort_values(["gvkey", "fyear", "datadate"])
        .drop_duplicates(["gvkey", "fyear"], keep="last")
        .merge(first, on="gvkey", how="left")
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
            f"where date between '{CRSP_START}' and '{CRSP_END}'",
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
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={CRSP_START}"
        try:
            save(pd.read_csv(url), f"fred_{sid}.csv")
            print(f"FRED {sid:9s} ok  {desc}")
        except Exception as e:
            print(f"FRED {sid:9s} FAILED - https://fred.stlouisfed.org/series/{sid} ({e})")

    # ---- 7. Size groups --------------------------------------------------------
    print("\nBuilding size groups (company rank at the end of May)")
    groups = save(build_size_groups(crsp), "size_groups.csv")
    save(
        groups[groups["size_group"] == "R2000"][
            ["permno", "permco", "rank_year", "rank", "company_me", "start", "end"]
        ],
        "r2000_proxy_membership.csv",
    )

    idx = size_group_returns(crsp, groups)
    etf_path = os.path.join(OUT, "etf_benchmarks_monthly.csv")
    if os.path.exists(etf_path):
        e = pd.read_csv(etf_path, parse_dates=["date"])
        for grp, tic in GROUP_BENCHMARK.items():
            b = e[e["ticker"] == tic].groupby("date")["ret"].first()
            ok = (
                idx[idx["size_group"] == grp]
                .set_index("date")["vw"]
                .to_frame()
                .join(b.rename("etf"), how="inner")
                .dropna()
            )
            if len(ok) > 12:
                te = (ok["vw"] - ok["etf"]).std() * np.sqrt(12) * 100
                print(
                    f"{grp} vs {tic}: correlation {ok['vw'].corr(ok['etf']):.3f}, "
                    f"tracking error {te:.1f}% a year, {len(ok)} months "
                    f"({ok.index.min():%Y-%m} .. {ok.index.max():%Y-%m})"
                )
    save(idx, "size_group_index_monthly.csv")

    # ---- 8. Signals -----------------------------------------------------------
    sig = compute_signals(comp, links)
    sig = sig.merge(
        groups[["permno", "rank_year", "size_group", "rank_pct"]].rename(
            columns={"rank_year": "formation_year"}
        ),
        on=["permno", "formation_year"],
        how="left",
    )
    sig["in_r2000_proxy"] = sig["size_group"].eq("R2000")
    save(sig, "signals_annual.csv")
    scols = [f"s{k:02d}" for k in sorted(SIGNALS)]
    cov = (
        sig.dropna(subset=["size_group"])
        .groupby("size_group")[scols]
        .apply(lambda d: d.notna().mean())
        .T
    )
    cov.round(3).to_csv(os.path.join(OUT, "signal_coverage_by_group.csv"))
    print(
        f"\nSignals: {len(sig):,} permno-years; "
        f"{sig['size_group'].notna().sum():,} with a size group"
    )
    print("Share of firm-years with each signal, by size group:")
    print(cov.round(2).to_string())

    # ---- 9. Manifest and zip --------------------------------------------------
    manifest = f"""{OUT} - contents (period '{PERIOD}': returns {CRSP_START[:4]}-{CRSP_END[:4]})
crsp_monthly.csv                 CRSP monthly, all securities (eligible/common/financial flags, me in $m)
crsp_names.csv                   tickers and company names
etf_benchmarks_monthly.csv       IWM, IWB, SPY monthly returns (from 2000)
ccm_links.csv                    CRSP-Compustat links (LU/LC, P/C)
compustat_annual_raw.csv         Compustat items, first_fyear, mktcap, FF book equity (be_ff)
signals_annual.csv               20 signals + 2 substitutes, formation_year, comp_years,
                                 size_group, rank_pct, in_r2000_proxy
signal_coverage_by_group.csv     share of firm-years with each signal, by size group
size_groups.csv                  every ranked company each May: rank, rank_pct, size_group
                                 (R1000 / R2000 / micro), nasdaq_covered; held Jul-Jun
r2000_proxy_membership.csv       the R2000 band only (same layout as before)
size_group_index_monthly.csv     VW/EW returns and stock counts for each size group
french_carhart_monthly.csv       Ken French Mkt-RF, SMB, HML, RF, UMD (percent)
french_ff5_monthly.csv           Ken French five factors (percent, from Jul 1963)
french_raw/                      the original Ken French zip files
wrds_ff_factors_monthly.csv      WRDS copy of Mkt-RF, SMB, HML, RF, UMD (decimal) - backup
fred_*.csv                       USREC (NBER recessions) and macro series

Paper screens to apply in the analysis: common shares (common flag), no financials
(financial flag), price >= $1 at the end of June, comp_years >= 2.
Size bands before the 1973 ranking exclude NASDAQ (nasdaq_covered = False).
Not included: Baker-Wurgler sentiment index (download from Jeffrey Wurgler's website).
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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument(
        "--period",
        choices=sorted(PERIODS),
        default="paper",
        help="paper = 1963-2013 (default), post = 2014-2025, full = both",
    )
    main(ap.parse_args().period)
