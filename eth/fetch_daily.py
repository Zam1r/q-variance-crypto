import io
import time
import zipfile
import requests
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}


def yahoo(ticker):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    r = requests.get(url, params=dict(period1=0, period2=int(time.time()), interval="1d", events="history"), headers=UA, timeout=60)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame(dict(date=pd.to_datetime(res["timestamp"], unit="s").normalize(), open=q["open"], high=q["high"], low=q["low"], close=q["close"], volume=q["volume"]))
    df["adj_close"] = res["indicators"]["adjclose"][0]["adjclose"] if "adjclose" in res["indicators"] else df["close"]
    return df.drop_duplicates("date", keep="last")


def binance_daily(sym):
    parts = []
    for m in pd.period_range("2017-08", pd.Timestamp.today().to_period("M") - 1, freq="M"):
        r = requests.get(f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1d/{sym}-1d-{m.strftime("%Y-%m")}.zip", timeout=120)
        if r.status_code != 200:
            continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        parts.append(pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 2, 3, 4, 5, 7, 8]))
    df = pd.concat(parts)
    df.columns = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "n_trades"]
    t = df["open_time"].astype("int64")
    df["date"] = pd.to_datetime(t.where(t < 1e14, t // 1000), unit="ms").dt.normalize()
    return df.drop(columns="open_time").drop_duplicates("date").sort_values("date")[["date", "open", "high", "low", "close", "volume", "quote_volume", "n_trades"]]


y = yahoo("ETH-USD")
y = y[y["date"] < pd.Timestamp.today().normalize()]
y.to_csv("data/eth_usd_yahoo_daily.csv", index=False)
print("yahoo", len(y), y.date.min().date(), y.date.max().date(), int(y.adj_close.isna().sum()))
b = binance_daily("ETHUSDT")
b.to_csv("data/ethusdt_binance_daily.csv", index=False)
print("binance", len(b), b.date.min().date(), b.date.max().date())
