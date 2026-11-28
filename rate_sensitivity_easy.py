# Interest Rate Sensitivity of Growth Stocks - EASY version (pandas + numpy + yfinance only)
# Install once:  pip install yfinance pandas numpy
import os
import numpy as np, pandas as pd, yfinance as yf

# ---------- 1. Your tickers (add/remove freely; Yahoo uses dashes: BRK-B) ----------
stocks = [
    "AAPL","MSFT","AMZN","GOOGL","META","NVDA","TSLA","AVGO","ORCL","CRM","ADBE","AMD","INTC","CSCO","QCOM",
    "TXN","IBM","NOW","INTU","AMAT","MU","LRCX","KLAC","PANW","SNPS","CDNS","ADSK","FTNT","ANET","NFLX",
    "JPM","BAC","WFC","GS","MS","C","AXP","BLK","SCHW","SPGI","MCO","CME","ICE","USB","PNC",
    "V","MA","PYPL","COF","TFC","MMC","AON","CB","PGR","MET",
    "UNH","JNJ","LLY","ABBV","MRK","PFE","TMO","ABT","DHR","BMY","AMGN","GILD","ISRG","VRTX","REGN",
    "MDT","SYK","BSX","ZTS","CI","ELV","HCA","BDX","EW",
    "HD","LOW","MCD","SBUX","NKE","TJX","BKNG","MAR","CMG","ORLY","AZO","ROST","YUM","DHI","LEN",
    "WMT","COST","PG","KO","PEP","PM","MO","MDLZ","CL","KMB","GIS","KR","TGT","EL","MNST",
    "XOM","CVX","COP","SLB","EOG","PSX","MPC","VLO","OXY","WMB","KMI",
    "CAT","DE","HON","UNP","UPS","RTX","LMT","GE","BA","MMM","ETN","EMR","ITW","FDX","CSX","NSC","WM",
    "LIN","APD","SHW","ECL","NEM","FCX","DOW","NUE",
    "NEE","DUK","SO","D","AEP","EXC","SRE","XEL",
    "AMT","PLD","CCI","EQIX","PSA","O","SPG","WELL",
    "DIS","CMCSA","T","VZ","TMUS","CHTR","EA","TTWO",
    "ABNB","UBER","ADP","PAYX","FISV","FIS","CTAS","VRSK","IDXX","ROK","A","ALGN","MTD","WAT","DXCM",
]
stocks = list(dict.fromkeys(stocks))

# ---------- 2. Download monthly prices: stocks + 10-yr yield (^TNX) + market (SPY) ----------
px = yf.download(stocks + ["^TNX", "SPY"], start="2015-12-01", end="2025-12-31",
                 interval="1mo", auto_adjust=True)["Close"]
ret = px[stocks].pct_change().mul(100).iloc[1:]                 # monthly stock returns, in %
ret = ret.dropna(axis=1, thresh=int(0.95 * len(ret)))           # keep stocks with full history
dy = px["^TNX"].diff().iloc[1:]                                 # monthly change in yield (1.0 = 100bp)
mkt = px["SPY"].pct_change().mul(100).iloc[1:]                  # market return, in %
print("Stocks kept:", ret.shape[1], "| Months:", ret.shape[0])
print("Yield level check (should be ~1 to 5):", round(px["^TNX"].mean(), 2))

# ---------- 3. Stock characteristics from Yahoo (saved to chars.csv) ----------
if os.path.exists("chars.csv"):
    chars = pd.read_csv("chars.csv")
else:
    rows = []
    for t in ret.columns:
        try:
            i = yf.Ticker(t).info
            rows.append({"ticker": t, "pb": i.get("priceToBook"), "mktcap": i.get("marketCap"),
                         "roe": i.get("returnOnEquity"), "rev_growth": i.get("revenueGrowth")})
        except Exception:
            pass
    chars = pd.DataFrame(rows)
    chars.to_csv("chars.csv", index=False)
chars = chars[chars["ticker"].isin(ret.columns)].dropna().set_index("ticker")
chars = chars[chars["pb"] > 0]

# ---------- 4. A tiny regression function (plain OLS with numpy) ----------
def ols(y, X):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ b
    se = np.sqrt(np.diag(resid @ resid / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return b, b / se                                            # coefficients, t-stats

# ---------- 5. Rate sensitivity of a group of stocks ----------
# Idea: average the group's returns each month into one portfolio, then regress that
# portfolio's return on the change in yield, controlling for the market.
def rate_effect(tickers, keep=None):
    port = ret[tickers].mean(axis=1)
    X = pd.DataFrame({"dy": dy, "mkt": mkt})
    if keep is not None:
        port, X = port[keep], X[keep]
    b, t = ols(port.values, X.values)
    return round(b[1], 2), round(t[1], 2)                       # dy coefficient, t-stat

def top_third(col):    return chars.index[chars[col] >= chars[col].quantile(2 / 3)]
def bottom_third(col): return chars.index[chars[col] <= chars[col].quantile(1 / 3)]

growth, value = top_third("pb"), bottom_third("pb")             # growth = highest price-to-book

print("\n=== MAIN RESULT: growth stocks (top third by P/B) ===")
b, t = rate_effect(growth)
print(f"100bp rise in 10-yr yield -> {b} percentage-point change in monthly return (t = {t})")
print("Growth stocks in sample:", len(growth))

print("\n=== Growth vs value ===")
print("growth:", rate_effect(growth), "| value:", rate_effect(value), " (coef, t)")

print("\n=== Does sensitivity differ by characteristic? (top third vs bottom third) ===")
rows = []
for col in ["mktcap", "roe", "rev_growth", "pb"]:
    rows.append({"characteristic": col,
                 "top third (coef, t)": rate_effect(top_third(col)),
                 "bottom third (coef, t)": rate_effect(bottom_third(col))})
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Robustness (growth stocks) ===")
print("excluding 2020 and 2022:", rate_effect(growth, keep=~ret.index.year.isin([2020, 2022])))
print("2016-2020 only:         ", rate_effect(growth, keep=ret.index.year <= 2020))
print("2021-2025 only:         ", rate_effect(growth, keep=ret.index.year >= 2021))
