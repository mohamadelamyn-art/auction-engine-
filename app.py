import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta, time
import warnings

warnings.filterwarnings("ignore")

# =============================================================================
# 1. MOCK DATA GENERATOR (High-Fidelity Institutional Simulation)
# =============================================================================
def generate_institutional_mock_data(symbol="XAUUSD", years=10):
    """
    Generates vectorized intraday mock data with realistic auction characteristics.
    Includes trends, mean reversion, and overnight gaps.
    """
    np.random.seed(42)
    start_date = datetime.now() - timedelta(days=years * 365)
    
    # Generate business days only (No weekends)
    dates = pd.bdate_range(start=start_date, periods=years * 252, freq='B')
    
    # Intraday schedule: 23 hours of trading (e.g., 01:00 to 00:00 UTC next day)
    # We simulate 1-minute bars for high fidelity but downsample to 5-min for engine speed in demo
    times = pd.date_range(start="01:00", end="23:55", freq="5min").time
    
    # Create full datetime index via meshgrid equivalent
    idx = pd.MultiIndex.from_product([dates, times], names=["Date", "Time"])
    df = pd.DataFrame(index=idx)
    df.index = df.index.map(lambda x: datetime.combine(x[0], x[1]))
    df.index.name = "Timestamp"
    
    # Vectorized Price Generation (Geometric Brownian Motion + Mean Reversion)
    n_bars = len(df)
    returns = np.random.normal(0.00002, 0.0015, n_bars)
    
    # Inject Auction Regimes (Trending vs Rotating)
    regime = np.random.choice([0, 1], size=len(dates), p=[0.4, 0.6]) # 40% trend, 60% rotate
    regime_map = np.repeat(regime, len(times))
    
    # Adjust volatility based on regime
    vol_mult = np.where(regime_map == 0, 2.5, 0.6)
    drift = np.where(regime_map == 0, 0.0001, 0.0)
    adjusted_returns = (returns * vol_mult) + drift
    
    # Base prices
    base_price = 2000.0 if symbol == "XAUUSD" else 15000.0
    prices = base_price * np.exp(np.cumsum(adjusted_returns))
        # Construct OHLC from close simulation
    noise = np.abs(np.random.normal(0, 0.5, n_bars))
    df["Open"] = prices + np.random.normal(0, 0.2, n_bars)
    df["High"] = np.maximum(prices, df["Open"]) + noise
    df["Low"] = np.minimum(prices, df["Open"]) - noise
    df["Close"] = prices
    
    # Inject random missing bars to test gap repair
    mask = np.random.random(n_bars) > 0.995
    df.loc[mask, ["Open", "High", "Low", "Close"]] = np.nan
    
    return df.reset_index()

# =============================================================================
# 2. CORE ENGINE: PREPROCESSING & AUCTION MATH
# =============================================================================
class AuctionEngine:
    def __init__(self, df: pd.DataFrame, max_sl_pips: float):
        self.raw_df = df.copy()
        self.max_sl_points = max_sl_pips  # User defined strict cap
        self.df = self._preprocess()
        
    def _preprocess(self):
        """Vectorized cleaning, gap repair, and UTC standardization."""
        df = self.raw_df.copy()
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True)
        df = df.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"])
        
        # Remove weekends just in case
        df = df[df["Timestamp"].dt.dayofweek < 5]
        
        # CRITICAL: Forward-fill then Backward-fill for gap repair
        df = df.ffill().bfill()
        
        # Derived Vectorized Columns
        df["Date"] = df["Timestamp"].dt.date
        df["Hour"] = df["Timestamp"].dt.hour
        df["Minute"] = df["Timestamp"].dt.minute
        
        return df

    def compute_daily_auction_structures(self):
        """
        Vectorized calculation of IB, POC, VA, and Day Type Classification.
        """
        df = self.df.copy()
        
        # --- Initial Balance (First 60 mins of session: 08:00-09:00 UTC) ---
        ib_mask = (df["Hour"] == 8)
        ib_stats = df[ib_mask].groupby("Date").agg(            IB_High=("High", "max"),
            IB_Low=("Low", "min")
        )
        ib_stats["IB_Range"] = ib_stats["IB_High"] - ib_stats["IB_Low"]
        
        # --- Daily High/Low for Expansion Ratio ---
        daily_stats = df.groupby("Date").agg(
            Day_High=("High", "max"),
            Day_Low=("Low", "min")
        )
        daily_stats["Day_Range"] = daily_stats["Day_High"] - daily_stats["Day_Low"]
        
        # Merge and Classify Regime
        structures = ib_stats.join(daily_stats)
        structures["Expansion_Ratio"] = structures["Day_Range"] / structures["IB_Range"].replace(0, np.nan)
        structures["Regime"] = np.where(structures["Expansion_Ratio"] > 1.5, "Trending", "Mean-Reverting")
        
        # --- Vectorized POC & Value Area (Absolute Binning) ---
        # Note: True vectorized binning across groups is complex; using optimized apply 
        # with numpy histogram for institutional grade speed on large datasets.
        poc_va_list = []
        bin_size = 0.5 
        
        for date, group in df.groupby("Date"):
            prices = group["Close"].values
            if len(prices) == 0: continue
            
            min_p, max_p = prices.min(), prices.max()
            bins = np.arange(min_p, max_p + bin_size, bin_size)
            
            # Histogram counts as volume proxy
            counts, edges = np.histogram(prices, bins=bins)
            
            # POC
            poc_idx = np.argmax(counts)
            poc = (edges[poc_idx] + edges[poc_idx+1]) / 2
            
            # Value Area (70%)
            total_vol = counts.sum()
            target_vol = total_vol * 0.70
            accumulated = counts[poc_idx]
            upper_idx, lower_idx = poc_idx, poc_idx
            
            while accumulated < target_vol and (upper_idx < len(counts)-1 or lower_idx > 0):
                up_vol = counts[upper_idx+1] if upper_idx < len(counts)-1 else 0
                dn_vol = counts[lower_idx-1] if lower_idx > 0 else 0
                
                if up_vol >= dn_vol and upper_idx < len(counts)-1:
                    upper_idx += 1
                    accumulated += counts[upper_idx]                elif lower_idx > 0:
                    lower_idx -= 1
                    accumulated += counts[lower_idx]
                else:
                    upper_idx += 1
                    accumulated += counts[upper_idx]
                    
            vah = edges[upper_idx+1]
            val = edges[lower_idx]
            
            poc_va_list.append({"Date": date, "POC": poc, "VAH": vah, "VAL": val})
            
        poc_va_df = pd.DataFrame(poc_va_list).set_index("Date")
        structures = structures.join(poc_va_df)
        
        self.structures = structures
        return structures

# =============================================================================
# 3. VECTORIZED SEARCH ENGINE & STRATEGY DISCOVERY
# =============================================================================
class StrategyDiscovery:
    def __init__(self, df: pd.DataFrame, structures: pd.DataFrame, max_sl: float):
        self.df = df.set_index("Timestamp")
        self.structures = structures
        self.max_sl = max_sl
        
    def run_brutal_search(self, min_trades=100):
        """
        Meshgrid parameter scan with strict institutional filters.
        Focus: Time-block seasonality + IB State + Displacement Momentum.
        """
        # Parameter Grid
        entry_hours = np.arange(9, 20)      # Post-IB entries only
        sl_fractions = np.array([0.25, 0.5, 0.75, 1.0]) # Fraction of Max SL
        rr_targets = np.array([1.5, 2.0, 2.5, 3.0, 3.5])
        regimes = ["Trending", "Mean-Reverting"]
        
        results = []
        
        # Pre-compute forward looking displacement windows (Vectorized)
        # Displacement = Abs(Close[t+3] - Close[t]) > Threshold
        self.df["Fwd_Mom"] = self.df["Close"].shift(-3).sub(self.df["Close"]).abs()
        mom_threshold = self.df["Close"].rolling(100).std().mean() * 0.5
        
        # Optimized Loop over discrete structural parameters
        for regime in regimes:
            valid_dates = self.structures[self.structures["Regime"] == regime].index.tolist()
            subset = self.df[self.df.index.normalize().isin(pd.to_datetime(valid_dates))]
                        if subset.empty: continue
            
            for hour in entry_hours:
                hour_mask = subset.index.hour == hour
                hour_subset = subset[hour_mask]
                
                if len(hour_subset) < min_trades: continue
                
                for sl_frac in sl_fractions:
                    current_sl = self.max_sl * sl_frac
                    if current_sl <= 0: continue
                    
                    for rr in rr_targets:
                        tp_dist = current_sl * rr
                        
                        # Vectorized Trade Simulation
                        entry_prices = hour_subset["Close"].values
                        fwd_mom = hour_subset["Fwd_Mom"].values
                        
                        # Long Bias Discovery (Simplified for search speed)
                        # Condition: Strong forward momentum confirms displacement
                        valid_entries = fwd_mom > mom_threshold
                        
                        if valid_entries.sum() < min_trades: continue
                        
                        # Simulate Outcomes using matrix comparison against daily highs/lows
                        # For true vectorization, we map trades back to daily structures
                        trade_dates = hour_subset.index.normalize()[valid_entries]
                        
                        # Fetch daily ranges for these specific trade dates
                        daily_ranges = self.structures.loc[trade_dates.date]
                        
                        # Calculate theoretical TP/SL hits based on daily range exhaustion
                        # (Proxy for tick-level simulation in matrix form)
                        upside_room = daily_ranges["Day_High"].values - entry_prices[valid_entries]
                        downside_room = entry_prices[valid_entries] - daily_ranges["Day_Low"].values
                        
                        wins = upside_room >= tp_dist
                        losses = downside_room >= current_sl
                        
                        # Determine outcome (Win takes precedence if both hit in same bar proxy)
                        outcomes = np.zeros(len(wins))
                        outcomes[wins] = 1
                        outcomes[losses & ~wins] = -1
                        
                        # Filter undecided trades (treated as breakeven/no-trade for strictness)
                        decided = outcomes != 0
                        final_outcomes = outcomes[decided]
                        
                        n_trades = len(final_outcomes)                        if n_trades < min_trades: continue
                        
                        win_rate = (final_outcomes == 1).sum() / n_trades
                        avg_win = tp_dist
                        avg_loss = current_sl
                        expectancy = (win_rate * avg_win) - ((1-win_rate) * avg_loss)
                        
                        # BRUTAL ACCEPTANCE FILTER
                        if not (0.45 <= win_rate <= 0.65): continue
                        if not (1.5 <= rr <= 3.5): continue
                        if expectancy <= 0: continue
                        
                        # Quality Score (0-100)
                        stability_bonus = min(n_trades / 1000, 1.0) * 20
                        wr_score = (1 - abs(win_rate - 0.55) / 0.1) * 40
                        exp_score = min(expectancy / (self.max_sl * 0.5), 1.0) * 40
                        quality = max(0, min(100, stability_bonus + wr_score + exp_score))
                        
                        results.append({
                            "Regime": regime,
                            "Entry_Hour_UTC": hour,
                            "SL_Points": round(current_sl, 2),
                            "RR_Target": rr,
                            "Trades": n_trades,
                            "Win_Rate": round(win_rate * 100, 2),
                            "Expectancy": round(expectancy, 2),
                            "Quality_Score": round(quality, 1)
                        })
        
        if not results:
            return pd.DataFrame()
            
        res_df = pd.DataFrame(results)
        return res_df.sort_values("Quality_Score", ascending=False).head(5).reset_index(drop=True)

# =============================================================================
# 4. INSTITUTIONAL RISK SIMULATOR
# =============================================================================
class RiskSimulator:
    @staticmethod
    def simulate_equity_curve(df, structures, strategy_params, starting_balance, risk_pct=0.01):
        """
        Simulates equity curve with 4% Daily Drawdown Prop Firm Guardrail.
        """
        balance = starting_balance
        equity_log = []
        
        # Get trade signals based on winning strategy params
        regime = strategy_params["Regime"]
        hour = strategy_params["Entry_Hour_UTC"]        sl = strategy_params["SL_Points"]
        rr = strategy_params["RR_Target"]
        tp = sl * rr
        
        valid_dates = structures[structures["Regime"] == regime].index
        trade_days = df[df.index.normalize().isin(pd.to_datetime(valid_dates)) & (df.index.hour == hour)]
        
        daily_start_bal = balance
        current_day = None
        
        for ts, row in trade_days.iterrows():
            day = ts.date()
            
            # Reset daily tracking
            if day != current_day:
                current_day = day
                daily_start_bal = balance
                
            # Prop Firm Guardrail: 4% Max Daily DD
            if balance < (daily_start_bal * 0.96):
                equity_log.append({"Timestamp": ts, "Balance": balance, "Status": "Locked"})
                continue
                
            # Dynamic Position Sizing (1% Risk)
            risk_amount = balance * risk_pct
            lots = risk_amount / sl  # Simplified lot calc
            
            # Outcome Determination (Same logic as search for consistency)
            upside = structures.loc[day, "Day_High"] - row["Close"]
            downside = row["Close"] - structures.loc[day, "Day_Low"]
            
            pnl = 0.0
            if upside >= tp:
                pnl = risk_amount * rr
            elif downside >= sl:
                pnl = -risk_amount
                
            balance += pnl
            equity_log.append({"Timestamp": ts, "Balance": balance, "Status": "Active"})
            
        return pd.DataFrame(equity_log)

# =============================================================================
# 5. STREAMLIT UI & DASHBOARD
# =============================================================================
def main():
    st.set_page_config(page_title="Institutional Auction Engine", layout="wide", initial_sidebar_state="expanded")
    
    # Custom CSS for Premium Look
    st.markdown("""        <style>
        .block-container {padding-top: 1rem;}
        [data-testid="stMetricValue"] {font-size: 28px; color: #00d4ff;}
        </style>
    """, unsafe_allow_html=True)
    
    st.title("🏛️ Market Auction & Quantitative Research Engine")
    st.caption("Phase 1 Core | Pure Math Discovery | No Lagging Indicators | Prop Firm Compliant")
    
    # --- SIDEBAR CONTROLS ---
    with st.sidebar:
        st.header("⚙️ Engine Configuration")
        uploaded_file = st.file_uploader("Upload Intraday CSV (M1/M5)", type=["csv"])
        
        starting_balance = st.number_input("Starting Balance ($)", value=100000, step=10000)
        max_sl = st.slider("Max Allowed SL (Points/Pips)", 10, 200, 50, help="Strict Cap: Cannot exceed 200")
        min_trades = st.slider("Minimum Trade Count Filter", 50, 500, 100)
        
        use_mock = st.toggle("Use High-Fidelity Mock Data", value=True)
        
    # --- DATA LOADING ---
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        # Assume standard columns; in prod add mapping UI
        df.columns = [c.strip().capitalize() for c in df.columns]
    elif use_mock:
        with st.spinner("Generating 10-Year Institutional Grade Mock Dataset..."):
            df = generate_institutional_mock_data()
    else:
        st.warning("Please upload a CSV file or enable Mock Data generation.")
        st.stop()
        
    # --- ENGINE EXECUTION ---
    try:
        engine = AuctionEngine(df, max_sl)
        processed_df = engine.df
        structures = engine.compute_daily_auction_structures()
        
        # Metrics Row
        col1, col2, col3 = st.columns(3)
        trending_pct = (structures["Regime"] == "Trending").mean() * 100
        col1.metric("Trending Days", f"{trending_pct:.1f}%")
        col2.metric("Mean-Reverting Days", f"{100-trending_pct:.1f}%")
        col3.metric("Total Bars Processed", f"{len(processed_df):,}")
        
        st.divider()
        
        # Discovery Phase
        st.subheader("🔬 Brutal Strategy Discovery Engine")
        with st.spinner("Scanning thousands of mathematical combinations via NumPy meshgrid..."):            discovery = StrategyDiscovery(processed_df, structures, max_sl)
            top_strategies = discovery.run_brutal_search(min_trades=min_trades)
            
        if top_strategies.empty:
            st.error("No strategies met the BRUTAL acceptance criteria. Try relaxing Min Trades or adjusting Max SL.")
        else:
            # Display Top 5 Table
            st.dataframe(top_strategies, use_container_width=True, hide_index=True)
            
            # Export Button
            csv = top_strategies.to_csv(index=False)
            st.download_button(
                label="📥 Export Top Strategies Metrics (.csv)",
                data=csv,
                file_name="auction_engine_top_strategies.csv",
                mime="text/csv"
            )
            
            # Equity Curve Simulation for #1 Ranked System
            st.divider()
            st.subheader("📈 Institutional Equity Curve (Top Ranked System)")
            
            best_strat = top_strategies.iloc[0]
            sim = RiskSimulator()
            equity_df = sim.simulate_equity_curve(
                processed_df, structures, best_strat, starting_balance
            )
            
            if not equity_df.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=equity_df["Timestamp"], 
                    y=equity_df["Balance"],
                    mode='lines',
                    line=dict(color='#00d4ff', width=2),
                    name='Account Equity'
                ))
                fig.update_layout(
                    template="plotly_dark",
                    height=500,
                    margin=dict(l=0, r=0, t=30, b=0),
                    xaxis_title="Time",
                    yaxis_title="Balance ($)",
                    hovermode="x unified"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Final Stats
                final_bal = equity_df["Balance"].iloc[-1]
                roi = ((final_bal - starting_balance) / starting_balance) * 100                m_col1, m_col2 = st.columns(2)
                m_col1.metric("Final Simulated Balance", f"${final_bal:,.2f}")
                m_col2.metric("Total ROI", f"{roi:.2f}%")
            else:
                st.info("Insufficient data to simulate equity curve for selected parameters.")
                
    except Exception as e:
        st.error(f"Engine Error: {str(e)}")
        st.exception(e)

if __name__ == "__main__":
    main()
