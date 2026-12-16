"""
Upgrades for the fixed-income risk project (no change to the locked structure):
  Item 1 (Phase 4): backtest the three portfolios on REAL ETF returns
  Item 3 (Phase 3): historical rolling 60-day VaR, compared with the Monte Carlo VaR
Uses the same data and the same strategy definitions as the notebook.
"""
import numpy as np, pandas as pd, os

D = "data/"
def fred(f, c):
    d = pd.read_csv(D + f); d.columns = ["date", c]
    d["date"] = pd.to_datetime(d["date"]); d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna().set_index("date")
def etf(f, t):
    d = pd.read_csv(D + f); d["Date"] = pd.to_datetime(d["Date"])
    return d[["Date", "Close"]].rename(columns={"Date": "date", "Close": t}).set_index("date")

m = fred("DGS2.csv", "y2").join([fred("DGS5.csv", "y5"), fred("DGS10.csv", "y10"),
        etf("SHY.csv", "SHY"), etf("IEF.csv", "IEF"), etf("TLT.csv", "TLT")], how="inner").sort_index()
for c in ["y2", "y5", "y10"]:
    m[c] = m[c] / 100

# ---- bond engine (same formulas as the notebook) ----
def price_parts(face, cpn, y, yrs, freq=2):
    n = int(yrs * freq); c = face * cpn / freq; r = y / freq
    cf = np.full(n, c, float); cf[-1] += face
    t = np.arange(1, n + 1); pv = cf / (1 + r) ** t; p = pv.sum()
    return n, t, pv, p, r, freq
def mod_dur(yrs, cpn=0.04, y=0.04, freq=2):
    n, t, pv, p, r, f = price_parts(100, cpn, y, yrs, freq)
    return ((t / f) * pv).sum() / p / (1 + r)
def convex(yrs, cpn=0.04, y=0.04, freq=2):
    n, t, pv, p, r, f = price_parts(100, cpn, y, yrs, freq)
    return (pv * t * (t + 1)).sum() / (p * (1 + r) ** 2 * f ** 2)

d2, d5, d10 = mod_dur(2), mod_dur(5), mod_dur(10)
c2, c5, c10 = convex(2), convex(5), convex(10)
w10 = (d5 - d2) / (d10 - d2); w2 = 1 - w10
ret = lambda d, c, dy: -d * dy + 0.5 * c * dy ** 2

windows = [("2020-02-19", "2020-03-23", "COVID crash 2020"),
           ("2022-01-01", "2022-10-31", "Fed hiking 2022")]

# ================= ITEM 1: real-ETF backtest =================
# ETF durations: approximate published values, same assumptions as Step 4
ETF_D = {"SHY": 1.9, "IEF": 7.5, "TLT": 17.0}
wT = (ETF_D["IEF"] - ETF_D["SHY"]) / (ETF_D["TLT"] - ETF_D["SHY"])   # TLT weight in barbell
wS = 1 - wT
print(f"ETF barbell weights -> SHY {wS:.3f} | TLT {wT:.3f}  (duration {wS*ETF_D['SHY']+wT*ETF_D['TLT']:.2f} vs IEF {ETF_D['IEF']})")

rows = []
for s, e, lab in windows:
    w = m.loc[s:e]
    # compounded buy-and-hold returns over the window (Stooq closes are dividend-adjusted)
    r = {k: w[k].iloc[-1] / w[k].iloc[0] - 1 for k in ["SHY", "IEF", "TLT"]}
    A, B = r["TLT"], r["IEF"]
    C = wS * r["SHY"] + wT * r["TLT"]          # barbell, buy-and-hold weights at start
    # formula-based prediction using each ETF's duration and the matched-maturity yield change
    dy = {k: w[k].iloc[-1] - w[k].iloc[0] for k in ["y2", "y5", "y10"]}
    pred_A = -ETF_D["TLT"] * dy["y10"]; pred_B = -ETF_D["IEF"] * dy["y10"]
    pred_C = wS * (-ETF_D["SHY"] * dy["y2"]) + wT * pred_A
    # stylized-bond model result (from the notebook)
    mA = ret(d10, c10, dy["y10"]); mB = ret(d5, c5, dy["y5"])
    mC = w2 * ret(d2, c2, dy["y2"]) + w10 * ret(d10, c10, dy["y10"])
    rows.append(dict(Window=lab,
        **{"A real (TLT) %": A*100, "B real (IEF) %": B*100, "C real (SHY+TLT) %": C*100,
           "A duration-formula %": pred_A*100, "B duration-formula %": pred_B*100, "C duration-formula %": pred_C*100,
           "A stylized-bond %": mA*100, "B stylized-bond %": mB*100, "C stylized-bond %": mC*100,
           "Loss cut B vs A real %": (B-A)/abs(A)*100 if A < 0 else np.nan,
           "Loss cut C vs A real %": (C-A)/abs(A)*100 if A < 0 else np.nan}))
bt = pd.DataFrame(rows).set_index("Window").round(2)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n=== ITEM 1: REAL-ETF BACKTEST ===")
print(bt.T.to_string())
bt.to_csv("output/real_etf_backtest.csv")

# ================= ITEM 3: historical rolling-60-day VaR =================
H = 60
chg = {k: m[k].diff(H).dropna() for k in ["y2", "y5", "y10"]}      # overlapping 60-day yield changes
idx = chg["y10"].index
h = pd.DataFrame(index=idx)
h["A"] = ret(d10, c10, chg["y10"]); h["B"] = ret(d5, c5, chg["y5"])
h["C"] = w2 * ret(d2, c2, chg["y2"]) + w10 * ret(d10, c10, chg["y10"])

def stats(r):
    cut = np.percentile(r, 5)
    return dict(VaR95=-cut*100, CVaR95=-r[r <= cut].mean()*100, Worst=-r.min()*100, N=len(r))
hist_raw = pd.DataFrame({k: stats(h[k].values) for k in "ABC"}).T

# same, with the 2022-style drift removed (to be comparable with the demeaned Monte Carlo)
hd = h - h.mean()
hist_dm = pd.DataFrame({k: stats(hd[k].values) for k in "ABC"}).T

# Monte Carlo from the notebook (parallel shift, demeaned daily 10y changes), reproduced here
np.random.seed(42)
dc = m["y10"].diff().dropna().values; dc = dc - dc.mean()
dy_mc = dc[np.random.randint(0, len(dc), size=(10000, 60))].sum(axis=1)
mcA, mcB = ret(d10, c10, dy_mc), ret(d5, c5, dy_mc)
mcC = w2 * ret(d2, c2, dy_mc) + w10 * ret(d10, c10, dy_mc)
mc = pd.DataFrame({k: stats(v) for k, v in zip("ABC", [mcA, mcB, mcC])}).T

# real ETF rolling 60-day returns (what an investor actually experienced)
er = pd.DataFrame({k: m[k].pct_change(H) for k in ["SHY", "IEF", "TLT"]}).dropna()
eh = pd.DataFrame({"A (TLT)": er["TLT"], "B (IEF)": er["IEF"], "C (SHY+TLT)": wS*er["SHY"] + wT*er["TLT"]})
etf_roll = pd.DataFrame({k: stats(eh[k].values) for k in eh}).T

print("\n=== ITEM 3: VaR COMPARISON (60-day horizon, 95%) ===")
print("Monte Carlo (10,000 paths, demeaned, parallel shift):\n", mc.round(3).to_string())
print("\nHistorical rolling-60d, stylized bonds, own-maturity yields, raw (includes 2022 drift):\n", hist_raw.round(3).to_string())
print("\nHistorical rolling-60d, stylized bonds, demeaned:\n", hist_dm.round(3).to_string())
print("\nHistorical rolling-60d, REAL ETF returns:\n", etf_roll.round(3).to_string())
print("\nVaR95 reduction A->B:  MC %.1f%% | hist raw %.1f%% | hist demeaned %.1f%% | real ETF %.1f%%" % (
    (1-mc.loc['B','VaR95']/mc.loc['A','VaR95'])*100, (1-hist_raw.loc['B','VaR95']/hist_raw.loc['A','VaR95'])*100,
    (1-hist_dm.loc['B','VaR95']/hist_dm.loc['A','VaR95'])*100, (1-etf_roll.loc['B (IEF)','VaR95']/etf_roll.loc['A (TLT)','VaR95'])*100))
print("VaR95 reduction A->C:  MC %.1f%% | hist raw %.1f%% | hist demeaned %.1f%% | real ETF %.1f%%" % (
    (1-mc.loc['C','VaR95']/mc.loc['A','VaR95'])*100, (1-hist_raw.loc['C','VaR95']/hist_raw.loc['A','VaR95'])*100,
    (1-hist_dm.loc['C','VaR95']/hist_dm.loc['A','VaR95'])*100, (1-etf_roll.loc['C (SHY+TLT)','VaR95']/etf_roll.loc['A (TLT)','VaR95'])*100))
print("\nStd of 60-day 10y yield change: MC %.3f pp | historical rolling %.3f pp" % (dy_mc.std()*100, chg['y10'].std()*100))
mc.round(3).to_csv("output/var_monte_carlo.csv"); hist_raw.round(3).to_csv("output/var_hist_raw.csv")
hist_dm.round(3).to_csv("output/var_hist_demeaned.csv"); etf_roll.round(3).to_csv("output/var_real_etf.csv")
