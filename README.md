# Interest Rate Sensitivity of U.S. Growth Stocks

**Question:** When long-term interest rates rise, do growth stocks perform worse than the market would predict?

**Short answer:** In this sample, yes. A 100bp rise in the 10-year Treasury yield was associated with **about 2.0 percentage points lower monthly returns** for growth stocks (t = -4.2), after controlling for the market. Value stocks showed no statistically significant response.

Built with Python, pandas, NumPy, and yfinance. Monthly data, 2016-2025, 179 large-cap U.S. stocks.

---

## Key results

| Group | Effect of a 100bp rise in the 10-yr yield (monthly return) | t-stat |
|---|---|---|
| **Growth stocks** (top third by P/B, 54 stocks) | **-1.99 pp** | **-4.20** |
| Value stocks (bottom third by P/B) | +1.08 pp | 1.23 (not significant) |

**Robustness (growth stocks):**

| Check | Effect | t-stat |
|---|---|---|
| Excluding 2020 and 2022 | -1.93 pp | -3.66 |
| 2016-2020 only | -3.17 pp | -4.17 |
| 2021-2025 only | -1.52 pp | -2.03 |

The effect keeps the same sign in every check. It is weaker in the second half of the sample (2021-2025).

**Does sensitivity differ by firm characteristics?** I split stocks into top and bottom thirds by market cap, ROE, and revenue growth and ran the same regression on each. None of those splits showed a statistically significant effect (all |t| < 2). The only significant split is price-to-book, which is how growth is defined, so it repeats the main result.

> Numbers above come from one run (November 2026). Yahoo Finance data can change, so a rerun may differ slightly.

---

## Method

For each group of stocks, the script:

1. Averages the stocks' returns each month into one equal-weighted portfolio return (`y`).
2. Regresses that return on two variables with ordinary least squares:

```
portfolio return = a + b1 * (change in 10-yr yield) + b2 * (SPY return) + error
```

- `b1` is the result of interest: how much the portfolio's monthly return (in percentage points) changes when the 10-year yield rises 1 point (100bp), holding the market return fixed.
- `b2` is the portfolio's market beta.

**Growth vs. value** is defined by price-to-book (P/B): the top third is "growth" and the bottom third is "value." Stocks with negative P/B are excluded.

**Data (all from Yahoo Finance via `yfinance`):**
- Monthly adjusted prices (splits and dividends adjusted)
- 10-year Treasury yield (`^TNX`), used as monthly changes
- SPY monthly returns, used as the market return
- Firm characteristics: P/B, market cap, ROE, revenue growth

Stocks must have at least 95% of the 120 months of history to be kept.

---

## How to run

```bash
pip install -r requirements.txt
python rate_sensitivity.py
```

The first run takes about 5-10 minutes, mostly downloading firm characteristics. These are cached in `chars.csv`, so reruns are fast. Delete `chars.csv` to refresh them.

To save the output:

```bash
python rate_sensitivity.py > results/output.txt
```

You can edit the `stocks` list at the top of `rate_sensitivity.py` to use your own tickers.

---

## Limitations

- **Association, not causation.** Yields and stock prices can both respond to the same news (for example, inflation reports).
- **Look-ahead bias.** Growth and value labels use today's P/B but are applied to returns from 2016-2025. A stock that is "growth" today may not have been in 2016.
- **Survivorship bias.** The sample uses current large-cap stocks, so companies that failed or were removed are missing. Two tickers (MMC, EA) also failed to download and dropped out.
- **Arbitrary cutoffs.** Growth is the top third by P/B and value is the bottom third. The middle third is not analyzed, and other definitions of growth were not tested.
- **Basic standard errors.** The t-stats use plain OLS standard errors, which can overstate significance when return volatility changes over time (as in 2020 and 2022).
- **No direct growth-minus-value test.** Growth is significant and value is not, but I did not test whether the two differ from each other.
- **Equal-weighted portfolios and a short sample.** About 120 monthly observations, and one or two years can influence the result.
- **Yahoo Finance data quality.** Fundamentals fields can be missing or inconsistent, and a stock missing any field is dropped.

## Possible extensions

- Newey-West (robust) standard errors
- Regress the growth-minus-value return spread on yield changes
- Add the middle third and alternative growth definitions (P/E, revenue growth)
- Add Fama-French factors as controls
- Use point-in-time fundamentals instead of a current snapshot

---

## Files

| File | Purpose |
|---|---|
| `rate_sensitivity.py` | Full pipeline: download data, build groups, run regressions, print results |
| `chars.csv` | Cached firm characteristics used for the run (created by the script) |
| `results/output.txt` | Saved console output |
| `requirements.txt` | Python dependencies |

## Author

Eshaan Singapuri, B.S. Finance (Minor in Computer Science), San José State University
