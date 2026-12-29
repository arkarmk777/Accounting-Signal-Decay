"""A seeded stock-to-statistics example with no downloads or private files."""

import numpy as np
import pandas as pd

from .config import MAIN, MODELS, SGN
from .inference import bootstrap, nw
from .portfolios import legs, port_returns


def simulate(seed=571, draws=250):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2014-07", periods=48, freq="M")
    crsp = pd.DataFrame(
        {
            "month": months.repeat(100),
            "permno": np.tile(np.arange(100), 48),
            "ret": rng.normal(0, 0.01, 4800),
            "me_lag": 100,
        }
    )
    panel = pd.DataFrame(
        {"permno": np.tile(np.arange(100), 4), "t": np.repeat(np.arange(2014, 2018), 100)}
    )
    spreads = {}
    for signal in MAIN:
        panel[signal] = rng.normal(size=len(panel))
        ew, _ = port_returns(crsp, legs(panel, signal))
        spreads[signal] = (ew[10] - ew[1]) * SGN[signal]
    r = pd.DataFrame(spreads)
    cols = MODELS["c4"]
    f = pd.DataFrame(rng.normal(size=(len(months), len(cols))), index=months, columns=cols)
    obs, maxima, _ = bootstrap(r, f, cols, draws, seed=seed)
    return pd.DataFrame(
        {
            "signal": r.columns,
            "alpha": [nw(r[c], f)[0] for c in r],
            "adjusted_p": [np.mean(maxima >= abs(t)) for t in obs],
        }
    )


if __name__ == "__main__":
    print("Synthetic example only | 100 stocks | 48 months | 250 joint draws")
    print(simulate().sort_values("alpha", ascending=False).round(4).to_string(index=False))
