import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

st.set_page_config(page_title="Bursa Risk Dashboard", layout="wide")
st.title("Bursa Portfolio Risk Dashboard")
st.write("Interactive risk analysis of a Bursa Malaysia portfolio. Adjust the weights in the sidebar to see how volatility, VaR, drawdown and Sharpe ratio respond.")


names = {"1155.KL": "Maybank", "1295.KL": "Public Bank",
         "5347.KL": "Tenaga", "1023.KL": "CIMB"}
tickers = list(names.keys())

# ---- Sidebar inputs ----
st.sidebar.header("Settings")
start = st.sidebar.date_input("Start date", pd.to_datetime("2021-01-01"))
value = st.sidebar.number_input("Portfolio value (RM)", 1000, 10000000, 100000, step=1000)
rf = st.sidebar.number_input("Risk-free rate (%)", 0.0, 10.0, 3.0, step=0.1) / 100

st.sidebar.subheader("Weights (auto-normalised to 100%)")
raw = [st.sidebar.slider(f"{names[t]} ({t})", 0, 100, 25) for t in tickers]
if sum(raw) == 0:
    st.error("Set at least one weight above zero.")
    st.stop()
weights = np.array(raw) / sum(raw)

# ---- Data ----
@st.cache_data
def load(start):
    return yf.download(tickers, start=start)["Close"]

prices = load(start)
returns = prices.pct_change().dropna()[tickers]   # keeps column order = weight order
port = (returns * weights).sum(axis=1)

# ---- Metrics ----
vol = port.std() * np.sqrt(252)
ann_ret = port.mean() * 252
sharpe = (ann_ret - rf) / vol
var95 = np.percentile(port, 5)
var99 = np.percentile(port, 1)
pvar95 = port.mean() + norm.ppf(0.05) * port.std()
cum = (1 + port).cumprod()
dd = cum / cum.cummax() - 1

c1, c2, c3, c4 = st.columns(4)
c1.metric("Annualised return", f"{ann_ret*100:.2f}%")
c2.metric("Annualised volatility", f"{vol*100:.2f}%")
c3.metric("Sharpe ratio", f"{sharpe:.2f}")
c4.metric("Max drawdown", f"{dd.min()*100:.2f}%")

c5, c6, c7 = st.columns(3)
c5.metric("95% historical VaR", f"RM {-var95*value:,.0f}")
c6.metric("99% historical VaR", f"RM {-var99*value:,.0f}")
c7.metric("95% parametric VaR", f"RM {-pvar95*value:,.0f}")

# ---- Charts ----
left, right = st.columns(2)

fig1, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
ax[0].plot(cum, color="steelblue"); ax[0].set_title("Growth of RM1")
ax[1].fill_between(dd.index, dd * 100, 0, color="firebrick", alpha=0.5)
ax[1].set_title("Drawdown (%)")
fig1.tight_layout()
left.pyplot(fig1)

fig2, ax2 = plt.subplots(figsize=(7, 6))
ax2.hist(port * 100, bins=60, color="steelblue", alpha=0.7)
ax2.axvline(var95 * 100, color="orange", linestyle="--", label="95% VaR")
ax2.axvline(var99 * 100, color="red", linestyle="--", label="99% VaR")
ax2.set_title("Daily return distribution"); ax2.legend()
right.pyplot(fig2)

st.subheader("Correlation of daily returns")
corr = returns.corr()
fig3, ax3 = plt.subplots(figsize=(5, 4))
im = ax3.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
ax3.set_xticks(range(4)); ax3.set_xticklabels(corr.columns, rotation=45)
ax3.set_yticks(range(4)); ax3.set_yticklabels(corr.columns)
for i in range(4):
    for j in range(4):
        ax3.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
fig3.colorbar(im)
fig3.tight_layout()
st.pyplot(fig3)

with st.expander("Methodology and limitations"):
    st.markdown("""
**Data:** Daily closing prices from Yahoo Finance (not adjusted for the user's own trading costs).

**Returns:** Simple daily percentage changes. Portfolio return is the weighted sum of stock returns, assuming daily rebalancing to the chosen weights.

**Volatility:** Standard deviation of daily returns x √252 (trading days per year).

**Sharpe ratio:** (annualised return - risk-free rate) / annualised volatility. The risk-free rate is a user input.

**Historical VaR:** The 5th and 1st percentile of actual daily portfolio returns.

**Parametric VaR:** Assumes normally distributed returns: mean + z x standard deviation.

**Maximum drawdown:** Largest peak-to-trough fall in cumulative portfolio value.

**Limitations:**
- Past returns do not predict future losses.
- VaR says nothing about how bad losses can be beyond the threshold.
- Parametric VaR understates tail risk because real returns have fat tails.
- Four large-cap stocks is a small, concentrated sample, and no transaction costs or dividends are modelled.
""")

st.caption("Historical data from Yahoo Finance. For educational use, not investment advice.")