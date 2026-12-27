"""Offline research slice of IndianMarketScanner. No broker or database required."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

FEATURES = ["spread20_50", "spread50_200", "spread20_200", "dist20", "dist50",
            "dist200", "rsi", "adx", "macd", "signal", "histogram", "atr_pct", "volume_ratio"]


def demo():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2021-01-01", periods=800)
    for i in range(8):
        close = 100 * np.exp(rng.normal(0, .015, len(dates)).cumsum())
        yield pd.DataFrame(dict(symbol=f"S{i}", date=dates, close=close,
                                high=close * (1 + rng.uniform(0, .012, len(close))),
                                low=close * (1 - rng.uniform(0, .012, len(close))),
                                volume=rng.integers(100, 10000, len(close))))


def features(g):
    """Daily close-of-bar features. All rolling windows are backward looking."""
    c, h, l = g.close, g.high, g.low
    def ema(x, n):
        return x.ewm(span=n, adjust=False, min_periods=n).mean()

    def smooth(x):
        return x.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = smooth(tr)
    up, down = h.diff(), -l.diff()
    pos = smooth(up.where((up > down) & (up > 0), 0))
    neg = smooth(down.where((down > up) & (down > 0), 0))
    diff = c.diff()
    fast, mid, slow = (ema(c, n) for n in (20, 50, 200))
    macd = ema(c, 12) - ema(c, 26)
    signal = ema(macd, 9)
    return g.assign(
        atr=atr, atr_pct=atr/c,
        spread20_50=fast/mid-1, spread50_200=mid/slow-1, spread20_200=fast/slow-1,
        dist20=c/fast-1, dist50=c/mid-1, dist200=c/slow-1,
        rsi=100*smooth(diff.clip(lower=0))/smooth(diff.abs()),
        adx=100*smooth((pos-neg).abs()/(pos+neg)),
        macd=macd/c, signal=signal/c, histogram=(macd-signal)/c,
        volume_ratio=(g.volume/g.volume.rolling(20).mean()).clip(0, 10))


def label(g, horizon=10):
    """0 = lower first, 1 = expiry, 2 = upper first. Omit ambiguous bars."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    upper = g.close + 2*g.atr
    lower = g.close - g.atr
    target = pd.Series(np.nan, index=g.index)
    pending = (g.atr > 0) & g.date.shift(-horizon).notna()
    for step in range(1, horizon+1):
        win = g.high.shift(-step) >= upper
        loss = g.low.shift(-step) <= lower
        target.loc[pending & win & ~loss] = 2
        target.loc[pending & loss & ~win] = 0
        pending &= ~(win | loss)
    target.loc[pending] = 1
    return g.assign(target=target, end=g.date.shift(-horizon))


def prepare(raw):
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw.date, errors="raise", utc=True).dt.normalize()
    values = raw[["close", "low", "high", "volume"]].astype(float)
    raw[values.columns] = values
    if (raw[["symbol", "date"]].isna().any().any() or raw.duplicated(["symbol", "date"]).any()
            or not np.isfinite(values).all().all() or (raw.low <= 0).any()
            or (raw.volume < 0).any() or not raw.close.between(raw.low, raw.high).all()):
        raise ValueError("Expected unique symbol-days with valid prices and volume")
    blocks = [label(features(g.reset_index(drop=True)))
              for _, g in raw.sort_values("date").groupby("symbol")]
    panel = pd.concat(blocks, ignore_index=True).dropna(subset=FEATURES+["target"])
    if panel.date.nunique() < 60:
        raise ValueError("Need at least 60 usable dates after warmup and labeling")
    return panel.sort_values("date").reset_index(drop=True)


def splits(panel, folds=5):
    dates = np.sort(panel.date.unique())
    for _, test in TimeSeriesSplit(n_splits=folds).split(dates):
        start = dates[test[0]]
        train = panel[panel.end < start]
        valid = panel[panel.date.isin(dates[test])]
        yield train, valid


def evaluate(panel):
    for train, valid in splits(panel):
        if set(train.target) != {0, 1, 2}:
            raise ValueError("All three classes must occur in each training window")
        model = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=.05,
                              subsample=.8, colsample_bytree=.8, min_child_weight=50,
                              random_state=42, n_jobs=2, objective="multi:softprob")
        model.fit(train[FEATURES], train.target.astype(int))
        pred = model.predict(valid[FEATURES])
        baseline = np.full(len(valid), train.target.mode().iloc[0])
        def scores(y):
            return dict(accuracy=round(accuracy_score(valid.target, y), 4),
                        macro_f1=round(f1_score(valid.target, y, labels=[0, 1, 2],
                                                average="macro", zero_division=0), 4))
        yield dict(last_train_horizon=str(train.end.max().date()),
                   first_test=str(valid.date.min().date()), train=len(train), test=len(valid),
                   xgboost=scores(pred), majority=scores(baseline))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Daily bars. Omit for seeded synthetic data.")
    args = parser.parse_args()
    bars = pd.read_csv(args.csv) if args.csv else pd.concat(demo())
    print(json.dumps({"source": "csv" if args.csv else "synthetic",
                      "folds": list(evaluate(prepare(bars)))}, indent=2))
