# Fixed-Income Risk Engine: Duration-Convexity Hedging & Stress Testing

A Python project that prices bonds, measures interest-rate risk (duration and convexity), splits bond ETF returns into rate and credit components, and compares three hedging portfolios with a Monte Carlo simulation, real crisis backtests and a historical VaR check.

## Data
- US Treasury yields (2y, 5y, 10y): FRED series DGS2, DGS5, DGS10, 2019-2023 (included in `data/`)
- Bond ETF daily closes: SHY, IEF, TLT, LQD, HYG from Stooq, 2019-2023 (not included, see "Run it")
- Crisis windows tested: COVID crash (2020-02-19 to 2020-03-23) and Fed hiking cycle (2022-01-01 to 2022-10-31)

## Method
1. Bond pricing, Macaulay and modified duration, and convexity engine (NumPy)
2. Return decomposition: rate-explained return = -duration x yield change; the residual is what duration cannot explain; credit component = HYG residual minus LQD residual
3. Monte Carlo: 10,000 simulated 60-day yield paths, bootstrapped from real daily 10-year yield changes with drift removed
4. Three portfolios:
   - A: 100% 10-year bond (unhedged)
   - B: 100% 5-year bond (duration-matched bullet)
   - C: 2-year and 10-year barbell with the same duration as B but higher convexity
5. Backtests on the real crisis windows, using each bond's own-maturity yield change

## Results

**Monte Carlo (60-day horizon, 10,000 paths)**

| Portfolio | Duration | Convexity | VaR 95% | CVaR 95% | Worst case |
|---|---|---|---|---|---|
| A naive | 8.18 | 78.9 | 6.15% | 7.66% | 13.24% |
| B bullet | 4.49 | 23.5 | 3.44% | 4.31% | 7.59% |
| C barbell | 4.49 | 35.3 | 3.40% | 4.25% | 7.40% |

**Backtest on real yield changes (stylized par bonds)**

| Window | A naive | B bullet | C barbell |
|---|---|---|---|
| COVID crash 2020 | +6.79% | +4.75% | +4.10% |
| Fed hiking 2022 | -17.79% | -12.04% | -11.32% |

Compared with the unhedged position, the barbell cut 2022 losses by 36%.

**Credit risk (COVID crash):** HYG underperformed LQD by about 9.25% after removing rate effects (-7.45% to -11.05% across duration assumptions). The 2022 credit figure changed sign across assumptions, so no credit effect is claimed for 2022.

## Validation on real data

Backtest using real ETF returns, where A is TLT, B is IEF and C is a SHY/TLT barbell matched to IEF's duration:

| Window | A: TLT | B: IEF | C: SHY+TLT |
|---|---|---|---|
| COVID crash 2020 | +14.2% | +6.4% | +6.6% |
| Fed hiking 2022 | -32.3% | -16.9% | -15.1% |

Rolling historical 60-day VaR (95%) fell by 37% (bullet) and 42% (barbell) against the 10-year position, compared with 44% in the Monte Carlo. Real yield moves were not parallel and slightly more volatile (0.507 pp against 0.474 pp), so the simulation modestly understates risk.

## Key findings
- Cutting duration from about 8.2 to 4.5 reduced 95% VaR by 44%. Most of this is the duration ratio itself.
- At equal duration, extra convexity improved simulated VaR by only about 1%.
- In the 2022 stylized backtest, the barbell beat the bullet by 0.72 pp: about 0.52 pp from curve shape and 0.20 pp from convexity.
- Hedging gave up upside: the unhedged position did best in the 2020 rally.
- The duration formula overstated 2022 losses on real ETFs (TLT: about -42% predicted against -32% realized), consistent with convexity, coupon income and shrinking duration.

## Limitations
- Stylized par bonds (4% coupon and yield) rather than actual bond holdings
- The simulation uses parallel yield shifts and resamples days independently (no volatility clustering)
- No term premium, transaction costs or credit modelling of the bonds themselves
- ETF durations are approximate (SHY 1.9, IEF 7.5, TLT 17.0, LQD 8.5, HYG 4.0)

## Run it
1. ETF price files are not included. Download daily history for SHY, IEF, TLT, LQD and HYG from stooq.com and save them in `data/` as `SHY.csv`, `IEF.csv`, `TLT.csv`, `LQD.csv` and `HYG.csv`.
2. Run `bond_risk_project.ipynb` from top to bottom. Results are saved to `output/`.
3. Run `python upgrade_analysis.py` for the real-ETF backtest and the historical VaR comparison.
