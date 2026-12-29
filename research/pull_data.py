"""
pull_data.py  -  Data pull for the QF600 macro-factor project
---------------------------------------------------------------
Pulls:
  1. CRSP monthly stock file (all US common stocks), Jan 2013 - Dec 2025
  2. Fama-French monthly factors (market excess return + risk-free rate)
  3. Eight FRED macro series

Setup (once):   pip install wrds pandas
Run:            python pull_data.py
                (asks for your WRDS username/password the first time)

Output: a folder ./project_data/ and a zip project_data.zip.
"""

import os
import zipfile

import pandas as pd

START = "2013-01-01"  # one year before training starts: needed for lags/changes
END = "2025-12-31"  # fixed sample end, so a later CRSP release cannot lengthen the test period
OUT = "project_data"


def main():
    os.makedirs(OUT, exist_ok=False)

    # ---------------------------------------------------------------------------
    # 1. CRSP monthly stock file
    # ---------------------------------------------------------------------------
    import wrds

    db = wrds.Connection()
    crsp_tables = db.list_tables(library="crsp")

    if "msf_v2" in crsp_tables:
        # New CIZ format (delisting returns are already folded into mthret)
        print("Using CRSP CIZ format (crsp.msf_v2)")
        sql = f"""
            select permno, mthcaldt, mthret, mthretx, mthprc, shrout, siccd,
                   primaryexch, sharetype, securitytype, securitysubtype,
                   usincflg, issuertype, conditionaltype, tradingstatusflg
            from crsp.msf_v2
            where mthcaldt between '{START}' and '{END}'
        """
        crsp = db.raw_sql(sql, date_cols=["mthcaldt"])
        date_col = "mthcaldt"
    else:
        # Legacy SIZ format: join names (share/exchange codes, SIC) and delistings
        print("Using CRSP legacy format (crsp.msf)")
        sql = f"""
            select a.permno, a.date, a.ret, a.retx, a.prc, a.shrout,
                   b.shrcd, b.exchcd, b.siccd,
                   c.dlret, c.dlstcd
            from crsp.msf as a
            left join crsp.msenames as b
                   on a.permno = b.permno
                  and b.namedt <= a.date and a.date <= b.nameendt
            left join crsp.msedelist as c
                   on a.permno = c.permno
                  and date_trunc('month', a.date) = date_trunc('month', c.dlstdt)
            where a.date between '{START}' and '{END}'
        """
        crsp = db.raw_sql(sql, date_cols=["date"])
        date_col = "date"

    crsp.to_csv(f"{OUT}/crsp_monthly.csv", index=False)
    print(f"CRSP rows: {len(crsp):,}   latest month: {crsp[date_col].max().date()}")

    # ---------------------------------------------------------------------------
    # 2. Fama-French monthly factors (for excess returns and a sanity check)
    # ---------------------------------------------------------------------------
    try:
        ff = db.raw_sql(
            f"select date, mktrf, rf from ff.factors_monthly where date >= '{START}'",
            date_cols=["date"],
        )
        ff.to_csv(f"{OUT}/ff_factors_monthly.csv", index=False)
        print(f"FF factors latest month: {ff['date'].max().date()}")
    except Exception as e:
        print("Fama-French pull failed (not critical, TB3MS is the fallback):", e)

    db.close()

    # ---------------------------------------------------------------------------
    # 3. FRED macro series (public CSV links, no API key needed)
    # ---------------------------------------------------------------------------
    FRED = {
        "TB3MS": "3-month T-bill rate, monthly          -> rate direction",
        "FEDFUNDS": "Effective fed funds rate, monthly     -> rate robustness",
        "VIXCLS": "VIX close, daily                      -> market volatility",
        "BAA": "Moody's Baa corporate yield, monthly  -> credit spread",
        "AAA": "Moody's Aaa corporate yield, monthly  -> credit spread",
        "BAA10Y": "Baa minus 10y Treasury, daily         -> credit spread backup",
        "GDPC1": "Real GDP, quarterly                   -> GDP growth",
        "PNFIC1": "Real private nonres. fixed investment -> aggregate investment",
    }
    for sid, desc in FRED.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2010-01-01&coed=2026-09-01"
        try:
            df = pd.read_csv(url)
            df.to_csv(f"{OUT}/fred_{sid}.csv", index=False)
            print(f"FRED {sid:9s} ok  ({len(df)} rows)  {desc}")
        except Exception as e:
            print(
                f"FRED {sid:9s} FAILED - download manually from "
                f"https://fred.stlouisfed.org/series/{sid}  ({e})"
            )

    # ---------------------------------------------------------------------------
    # 4. Archive the local inputs
    # ---------------------------------------------------------------------------
    with zipfile.ZipFile("project_data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in os.listdir(OUT):
            z.write(os.path.join(OUT, f), arcname=f)
    print("\nWrote project_data.zip")


if __name__ == "__main__":
    main()
