import streamlit as st
import pandas as pd
import numpy as np
import duckdb
from datetime import datetime, date
import io

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wealth Management Agent · Chen Portfolio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&family=Source+Sans+3:wght@300;400;600&display=swap');

:root {
    --navy: #0f1c2e;
    --slate: #1e2f45;
    --gold: #c9a84c;
    --gold-light: #e8c97a;
    --cream: #f5f0e8;
    --text: #e8e4dc;
    --text-dim: #8fa3b8;
    --green: #4caf7d;
    --red: #e05c5c;
    --blue: #4a90d9;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--navy) !important;
    color: var(--text) !important;
}

[data-testid="stSidebar"] {
    background-color: var(--slate) !important;
    border-right: 1px solid rgba(201,168,76,0.2);
}

h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: var(--gold) !important; }
p, li, label, div { font-family: 'Source Sans 3', sans-serif !important; }
code, pre, .mono { font-family: 'IBM Plex Mono', monospace !important; }

[data-testid="stMetricValue"] { color: var(--gold-light) !important; font-family: 'IBM Plex Mono', monospace !important; font-size: 1.6rem !important; }
[data-testid="stMetricLabel"] { color: var(--text-dim) !important; font-family: 'Source Sans 3', sans-serif !important; }

.stButton > button {
    background: linear-gradient(135deg, var(--gold), #a07830) !important;
    color: var(--navy) !important;
    font-family: 'Source Sans 3', sans-serif !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.5rem 1.5rem !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

[data-testid="stDataFrame"] { border: 1px solid rgba(201,168,76,0.15) !important; border-radius: 6px !important; }

.card {
    background: rgba(30,47,69,0.7);
    border: 1px solid rgba(201,168,76,0.18);
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.card-title { font-family: 'Playfair Display', serif; color: var(--gold); font-size: 1.05rem; margin-bottom: 0.4rem; }
.badge-buy  { background: rgba(76,175,125,0.2); color: #4caf7d; padding: 2px 8px; border-radius: 3px; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; }
.badge-sell { background: rgba(224,92,92,0.2);  color: #e05c5c; padding: 2px 8px; border-radius: 3px; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; }
.badge-hold { background: rgba(74,144,217,0.2); color: #4a90d9; padding: 2px 8px; border-radius: 3px; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; }
.badge-sbuy { background: rgba(76,175,125,0.35); color: #2ecc71; padding: 2px 8px; border-radius: 3px; font-size: 0.78rem; font-family: 'IBM Plex Mono', monospace; font-weight: 700; }
.divider { border: none; border-top: 1px solid rgba(201,168,76,0.15); margin: 1rem 0; }
.over  { color: #e05c5c; }
.under { color: #4caf7d; }
.ok    { color: var(--text-dim); }
.gain  { color: #e05c5c; }
.loss  { color: #4caf7d; }

[data-testid="stExpander"] { border: 1px solid rgba(201,168,76,0.15) !important; border-radius: 6px !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
MOTHERDUCK_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJlbWFpbCI6InNhLWMxMThlYzUzLTZkNDItNGYwNC1hNjg2LTI3Y2IzMTYyZDFjYkBzYS5tb3RoZXJkdWNrLmNvbSIsInNlc3Npb24iOiJzYS1jMTE4ZWM1My02ZDQyLTRmMDQtYTY4Ni0yN2NiMzE2MmQxY2Iuc2EubW90aGVyZHVjay5jb20iLCJwYXQiOiJtWUZTX0FYMk5MV2pnWC1DT0p2a2VIQnJ5ek5RaGVSQllvWVlZUndOdU9zIiwidXNlcklkIjoiMjk0NDE0NmYtOWYwMy00NjUyLThlMzUtZTgzZjgwOTY5N2VlIiwiaXNzIjoibWRfcGF0IiwicmVhZE9ubHkiOmZhbHNlLCJ0b2tlblR5cGUiOiJyZWFkX3dyaXRlIiwiaWF0IjoxNzUzMDIzNzgzfQ.iYjIvy_FSJirhaFIxYka-J-6JHa9IEWxP8eVV05FaGI"

TARGET_WEIGHTS = {
    "Money Market":           0.1000,
    "Technology":             0.2538,
    "Financial Services":     0.1319,
    "Healthcare":             0.0966,
    "Consumer Cyclical":      0.0933,
    "Communication Services": 0.0840,
    "Industrials":            0.0791,
    "Consumer Defensive":     0.0548,
    "Energy":                 0.0374,
    "Real Estate":            0.0240,
    "Basic Materials":        0.0232,
    "Utilities":              0.0219,
}

MAX_DEVIATION   = 0.03   # ±3 pp
MAX_SINGLE_STOCK = 0.05  # 5%
BANNED_TICKERS  = {"MO", "PM", "BTI"}
MONEY_MARKET_CASH = 50_000  # 10% of ~$500k

# Excel serial date origin
EXCEL_EPOCH = datetime(1899, 12, 30)

# ── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_market_data():
    conn = duckdb.connect(f"md:student_stocks?motherduck_token={MOTHERDUCK_TOKEN}")
    df = conn.execute("""
        SELECT s.ticker, s.name, s.sector, s.industry, s.scalemarketcap,
               p.close, p.marketcap, p.pb,
               r.recommendation
        FROM stocks s
        JOIN prices p ON s.ticker = p.ticker
        JOIN recommendations r ON s.ticker = r.ticker
        WHERE s.isdelisted = 'N'
    """).fetchdf()
    conn.close()
    return df

def load_portfolio_lots():
    """Load portfolio lots from the embedded data."""
    raw = [
        # (excel_date, ticker, sector, industry, size, shares, price, cost)
        (43922,"AAPL","Technology","Consumer Electronics","Mega",5,60.227,301.135),
        (43922,"XOM","Energy","Oil & Gas Integrated","Mega",36,37.53,1351.08),
        (43922,"IBM","Technology","Information Technology Services","Mega",3,105.14,315.42),
        (43922,"BRK.B","Financial Services","Insurance - Diversified","Mega",8,175.95,1407.60),
        (43922,"TMUS","Communication Services","Telecom Services","Mega",11,85.13,936.43),
        (43922,"CVX","Energy","Oil & Gas Integrated","Mega",36,68.56,2468.16),
        (43922,"COP","Energy","Oil & Gas E&P","Large",14,29.62,414.68),
        (43922,"SHW","Basic Materials","Specialty Chemicals","Large",2,141.66,283.32),
        (43922,"BAC","Financial Services","Banks - Diversified","Mega",69,19.77,1364.13),
        (43922,"LIN","Basic Materials","Specialty Chemicals","Mega",8,160.87,1286.96),
        (43922,"META","Communication Services","Internet Content & Information","Mega",4,159.60,638.40),
        (43922,"GOOGL","Communication Services","Internet Content & Information","Mega",53,55.105,2920.565),
        (43922,"TJX","Consumer Cyclical","Apparel Retail","Large",8,44.62,356.96),
        (43922,"WELL","Real Estate","REIT - Healthcare Facilities","Large",2,40.60,81.20),
        (43922,"COST","Consumer Defensive","Discount Stores","Mega",1,286.78,286.78),
        (43922,"ABBV","Healthcare","Drug Manufacturers - General","Mega",46,73.42,3377.32),
        (43922,"AMZN","Consumer Cyclical","Internet Retail","Mega",1,95.385,95.385),
        (43922,"MCD","Consumer Cyclical","Restaurants","Mega",11,158.17,1739.87),
        (43922,"TSLA","Consumer Cyclical","Auto Manufacturers","Mega",1,32.104,32.104),
        (43922,"AMT","Real Estate","REIT - Specialty","Large",10,206.97,2069.70),
        (43922,"GE","Industrials","Aerospace & Defense","Mega",4,56.32,225.28),
        (43922,"CSCO","Technology","Communication Equipment","Mega",159,38.33,6094.47),
        (43922,"MA","Financial Services","Credit Services","Mega",5,228.61,1143.05),
        (43922,"RTX","Industrials","Aerospace & Defense","Mega",74,91.37,6761.38),
        (43922,"WMT","Consumer Defensive","Discount Stores","Mega",46,38.047,1750.162),
        (43922,"PG","Consumer Defensive","Household & Personal Products","Mega",9,109.33,983.97),
        (43922,"MSFT","Technology","Software - Infrastructure","Mega",41,152.11,6236.51),
        (43922,"AVGO","Technology","Semiconductors","Mega",1,22.363,22.363),
        (43922,"SO","Utilities","Utilities - Regulated Electric","Large",16,50.14,802.24),
        (43922,"ORCL","Technology","Software - Infrastructure","Mega",12,48.71,584.52),
        (43922,"HD","Consumer Cyclical","Home Improvement Retail","Mega",5,178.63,893.15),
        (43922,"CRM","Technology","Software - Application","Mega",30,134.06,4021.80),
        (43922,"CAT","Industrials","Farm & Heavy Construction Machinery","Mega",9,111.35,1002.15),
        (43922,"FCX","Basic Materials","Copper","Large",73,6.31,460.63),
        (44287,"CAT","Industrials","Farm & Heavy Construction Machinery","Mega",13,232.74,3025.62),
        (44287,"LLY","Healthcare","Drug Manufacturers - General","Mega",9,185.24,1667.16),
        (44287,"TJX","Consumer Cyclical","Apparel Retail","Large",23,65.98,1517.54),
        (44287,"SO","Utilities","Utilities - Regulated Electric","Large",1,62.33,62.33),
        (44287,"WELL","Real Estate","REIT - Healthcare Facilities","Large",9,73.25,659.25),
        (44287,"NVDA","Technology","Semiconductors","Mega",7,13.812,96.684),
        (44287,"JNJ","Healthcare","Drug Manufacturers - General","Mega",32,162.83,5210.56),
        (44287,"PG","Consumer Defensive","Household & Personal Products","Mega",3,134.28,402.84),
        (44287,"ABT","Healthcare","Medical Devices","Mega",73,118.94,8682.62),
        (44287,"AMZN","Consumer Cyclical","Internet Retail","Mega",16,158.05,2528.80),
        (44287,"MCD","Consumer Cyclical","Restaurants","Mega",9,225.21,2026.89),
        (44287,"CSCO","Technology","Communication Equipment","Mega",2,51.98,103.96),
        (44287,"AMT","Real Estate","REIT - Specialty","Large",2,240.06,480.12),
        (44287,"WMT","Consumer Defensive","Discount Stores","Mega",10,45.207,452.07),
        (44287,"TSLA","Consumer Cyclical","Auto Manufacturers","Mega",10,220.583,2205.83),
        (44287,"HD","Consumer Cyclical","Home Improvement Retail","Mega",2,307.75,615.50),
        (44287,"AAPL","Technology","Consumer Electronics","Mega",7,123.00,861.00),
        (44287,"GE","Industrials","Aerospace & Defense","Mega",11,106.24,1168.64),
        (44287,"TMUS","Communication Services","Telecom Services","Mega",20,127.65,2553.00),
        (44287,"AXP","Financial Services","Credit Services","Mega",10,144.57,1445.70),
        (44287,"AVGO","Technology","Semiconductors","Mega",20,47.595,951.90),
        (44287,"ORCL","Technology","Software - Infrastructure","Mega",1,71.81,71.81),
        (44287,"V","Financial Services","Credit Services","Mega",7,216.86,1518.02),
        (44287,"NFLX","Communication Services","Entertainment","Mega",16,53.942,863.072),
        (44287,"PLD","Real Estate","REIT - Industrial","Large",35,108.50,3797.50),
        (44287,"MA","Financial Services","Credit Services","Mega",2,363.30,726.60),
        (44287,"COP","Energy","Oil & Gas E&P","Large",12,54.02,648.24),
        (44287,"SHW","Basic Materials","Specialty Chemicals","Large",1,249.75,249.75),
        (44287,"IBM","Technology","Information Technology Services","Mega",40,133.23,5329.20),
        (44287,"BAC","Financial Services","Banks - Diversified","Mega",12,39.49,473.88),
        (44287,"META","Communication Services","Internet Content & Information","Mega",1,298.66,298.66),
        (44287,"WFC","Financial Services","Banks - Diversified","Mega",132,39.63,5231.16),
        (44287,"UNP","Industrials","Railroads","Large",16,220.21,3523.36),
        (44652,"COP","Energy","Oil & Gas E&P","Large",5,100.58,502.90),
        (44652,"DUK","Utilities","Utilities - Regulated Electric","Large",15,112.82,1692.30),
        (44652,"META","Communication Services","Internet Content & Information","Mega",2,224.85,449.70),
        (44652,"UNP","Industrials","Railroads","Large",15,259.96,3899.40),
        (44652,"NFLX","Communication Services","Entertainment","Mega",41,37.347,1531.227),
        (44652,"HD","Consumer Cyclical","Home Improvement Retail","Mega",10,301.89,3018.90),
        (44652,"GE","Industrials","Aerospace & Defense","Mega",26,92.49,2404.74),
        (44652,"PG","Consumer Defensive","Household & Personal Products","Mega",6,155.09,930.54),
        (44652,"TJX","Consumer Cyclical","Apparel Retail","Large",42,60.89,2557.38),
        (44652,"COST","Consumer Defensive","Discount Stores","Mega",1,575.57,575.57),
        (44652,"TSLA","Consumer Cyclical","Auto Manufacturers","Mega",8,361.53,2892.24),
        (44652,"CSCO","Technology","Communication Equipment","Mega",52,55.66,2894.32),
        (44652,"V","Financial Services","Credit Services","Mega",5,226.36,1131.80),
        (44652,"MA","Financial Services","Credit Services","Mega",4,363.97,1455.88),
        (44652,"CRM","Technology","Software - Application","Mega",17,212.25,3608.25),
        (44652,"BAC","Financial Services","Banks - Diversified","Mega",22,40.90,899.80),
        (44652,"BRK.B","Financial Services","Insurance - Diversified","Mega",9,351.88,3166.92),
        (44652,"ORCL","Technology","Software - Infrastructure","Mega",1,82.01,82.01),
        (44652,"SO","Utilities","Utilities - Regulated Electric","Large",4,74.12,296.48),
        (44652,"AXP","Financial Services","Credit Services","Mega",7,187.17,1310.19),
        (44652,"AMZN","Consumer Cyclical","Internet Retail","Mega",17,163.56,2780.52),
        (44652,"AMT","Real Estate","REIT - Specialty","Large",2,256.95,513.90),
        (44652,"AAPL","Technology","Consumer Electronics","Mega",2,174.31,348.62),
        (44652,"WELL","Real Estate","REIT - Healthcare Facilities","Large",7,97.82,684.74),
        (44652,"SHW","Basic Materials","Specialty Chemicals","Large",3,255.21,765.63),
        (45019,"AVGO","Technology","Semiconductors","Mega",15,64.247,963.705),
        (45019,"SO","Utilities","Utilities - Regulated Electric","Large",5,68.97,344.85),
        (45019,"ORCL","Technology","Software - Infrastructure","Mega",32,93.92,3005.44),
        (45019,"AAPL","Technology","Consumer Electronics","Mega",41,166.17,6812.97),
        (45019,"FCX","Basic Materials","Copper","Large",28,41.20,1153.60),
        (45019,"PG","Consumer Defensive","Household & Personal Products","Mega",10,149.51,1495.10),
        (45019,"WMT","Consumer Defensive","Discount Stores","Mega",29,49.563,1437.327),
        (45019,"COST","Consumer Defensive","Discount Stores","Mega",2,497.03,994.06),
        (45019,"CSCO","Technology","Communication Equipment","Mega",14,52.31,732.34),
        (45019,"SHW","Basic Materials","Specialty Chemicals","Large",3,226.64,679.92),
        (45019,"XOM","Energy","Oil & Gas Integrated","Mega",16,116.13,1858.08),
        (45019,"JPM","Financial Services","Banks - Diversified","Mega",38,130.16,4946.08),
        (45019,"HD","Consumer Cyclical","Home Improvement Retail","Mega",3,297.73,893.19),
        (45019,"COP","Energy","Oil & Gas E&P","Large",1,108.42,108.42),
        (45019,"AMZN","Consumer Cyclical","Internet Retail","Mega",2,102.41,204.82),
        (45019,"UNH","Healthcare","Healthcare Plans","Mega",12,494.19,5930.28),
        (45019,"WELL","Real Estate","REIT - Healthcare Facilities","Large",1,71.73,71.73),
        (45019,"TSLA","Consumer Cyclical","Auto Manufacturers","Mega",9,194.77,1752.93),
        (45019,"AXP","Financial Services","Credit Services","Mega",9,163.78,1474.02),
        (45019,"AMT","Real Estate","REIT - Specialty","Large",4,201.10,804.40),
        (45019,"META","Communication Services","Internet Content & Information","Mega",2,213.07,426.14),
        (45019,"MA","Financial Services","Credit Services","Mega",1,366.47,366.47),
        (45019,"V","Financial Services","Credit Services","Mega",15,229.00,3435.00),
        (45019,"NFLX","Communication Services","Entertainment","Mega",1,34.828,34.828),
        (45019,"BAC","Financial Services","Banks - Diversified","Mega",104,28.59,2973.36),
        (45383,"WELL","Real Estate","REIT - Healthcare Facilities","Large",5,91.99,459.95),
        (45383,"PG","Consumer Defensive","Household & Personal Products","Mega",2,160.58,321.16),
        (45383,"SHW","Basic Materials","Specialty Chemicals","Large",2,338.16,676.32),
        (45383,"COP","Energy","Oil & Gas E&P","Large",24,128.68,3088.32),
        (45383,"NEE","Utilities","Utilities - Regulated Electric","Large",3,63.38,190.14),
        (45383,"MCD","Consumer Cyclical","Restaurants","Mega",9,280.22,2521.98),
        (45383,"BAC","Financial Services","Banks - Diversified","Mega",20,37.52,750.40),
        (45383,"CRM","Technology","Software - Application","Mega",11,302.26,3324.86),
        (45383,"TSLA","Consumer Cyclical","Auto Manufacturers","Mega",2,175.22,350.44),
        (45383,"UNH","Healthcare","Healthcare Plans","Mega",1,489.70,489.70),
        (45383,"ORCL","Technology","Software - Infrastructure","Mega",3,125.48,376.44),
        (45383,"HD","Consumer Cyclical","Home Improvement Retail","Mega",1,368.03,368.03),
        (45383,"MA","Financial Services","Credit Services","Mega",3,478.40,1435.20),
        (45383,"LLY","Healthcare","Drug Manufacturers - General","Mega",2,760.55,1521.10),
        (45383,"META","Communication Services","Internet Content & Information","Mega",1,491.35,491.35),
        (45383,"AMZN","Consumer Cyclical","Internet Retail","Mega",8,180.97,1447.76),
        (45383,"AVGO","Technology","Semiconductors","Mega",40,135.026,5401.04),
        (45383,"NVDA","Technology","Semiconductors","Mega",136,90.363,12289.368),
        (45383,"T","Communication Services","Telecom Services","Mega",295,17.50,5162.50),
        (45383,"IBM","Technology","Information Technology Services","Mega",20,189.83,3796.60),
        (45383,"GE","Industrials","Aerospace & Defense","Mega",5,175.36,876.80),
        (45383,"AAPL","Technology","Consumer Electronics","Mega",15,170.03,2550.45),
        (45383,"CAT","Industrials","Farm & Heavy Construction Machinery","Mega",7,363.74,2546.18),
        (45383,"UNP","Industrials","Railroads","Large",6,243.30,1459.80),
        (45383,"AXP","Financial Services","Credit Services","Mega",4,227.61,910.44),
        (45383,"NFLX","Communication Services","Entertainment","Mega",9,61.431,552.879),
        (45383,"JNJ","Healthcare","Drug Manufacturers - General","Mega",31,157.78,4891.18),
        (45748,"COST","Consumer Defensive","Discount Stores","Mega",5,954.40,4772.00),
        (45748,"ORCL","Technology","Software - Infrastructure","Mega",62,141.94,8800.28),
        (45748,"NEE","Utilities","Utilities - Regulated Electric","Large",48,70.92,3404.16),
        (45748,"AAPL","Technology","Consumer Electronics","Mega",1,223.19,223.19),
        (45748,"SO","Utilities","Utilities - Regulated Electric","Large",13,91.82,1193.66),
        (45748,"CSCO","Technology","Communication Equipment","Mega",29,61.80,1792.20),
        (45748,"AVGO","Technology","Semiconductors","Mega",18,168.52,3033.36),
        (45748,"UNH","Healthcare","Healthcare Plans","Mega",5,523.12,2615.60),
        (45748,"WELL","Real Estate","REIT - Healthcare Facilities","Large",1,154.15,154.15),
        (45748,"AXP","Financial Services","Credit Services","Mega",4,270.48,1081.92),
        (45748,"WMT","Consumer Defensive","Discount Stores","Mega",17,88.83,1510.11),
        (45748,"AMZN","Consumer Cyclical","Internet Retail","Mega",4,192.17,768.68),
        (45748,"TSLA","Consumer Cyclical","Auto Manufacturers","Mega",4,268.46,1073.84),
        (45748,"COP","Energy","Oil & Gas E&P","Large",3,105.39,316.17),
        (45748,"HD","Consumer Cyclical","Home Improvement Retail","Mega",4,365.52,1462.08),
        (45748,"TJX","Consumer Cyclical","Apparel Retail","Large",3,122.72,368.16),
        (45748,"META","Communication Services","Internet Content & Information","Mega",4,586.00,2344.00),
        (45748,"NFLX","Communication Services","Entertainment","Mega",23,92.838,2135.274),
        (45748,"PG","Consumer Defensive","Household & Personal Products","Mega",23,170.56,3922.88),
        (45748,"GE","Industrials","Aerospace & Defense","Mega",2,203.79,407.58),
        (45748,"UNP","Industrials","Railroads","Large",4,237.17,948.68),
        (45748,"MA","Financial Services","Credit Services","Mega",2,548.51,1097.02),
        (45748,"DUK","Utilities","Utilities - Regulated Electric","Large",15,121.07,1816.05),
    ]
    rows = []
    for r in raw:
        purchase_date = EXCEL_EPOCH + pd.Timedelta(days=int(r[0]))
        rows.append({
            "purchase_date": purchase_date,
            "ticker": r[1],
            "sector": r[2],
            "industry": r[3],
            "size": r[4],
            "shares": r[5],
            "cost_per_share": r[6],
            "cost_basis": r[7],
        })
    return pd.DataFrame(rows)

# ── Core Analysis Functions ───────────────────────────────────────────────────
def build_portfolio(lots_df, market_df):
    """Merge lots with current prices & recommendations."""
    price_map = market_df.set_index("ticker")[["close","recommendation","name","sector","industry"]].to_dict("index")
    today = pd.Timestamp.today()
    
    lots = lots_df.copy()
    lots["current_price"] = lots["ticker"].map(lambda t: price_map.get(t, {}).get("close", np.nan))
    lots["recommendation"] = lots["ticker"].map(lambda t: price_map.get(t, {}).get("recommendation", "N/A"))
    lots["holding_days"]   = (today - lots["purchase_date"]).dt.days
    lots["is_long_term"]   = lots["holding_days"] >= 365
    lots["market_value"]   = lots["shares"] * lots["current_price"]
    lots["unrealized_gain"]= lots["market_value"] - lots["cost_basis"]
    lots["gain_pct"]       = (lots["unrealized_gain"] / lots["cost_basis"]) * 100
    return lots

def build_positions(lots):
    """Aggregate lots to position level."""
    pos = lots.groupby("ticker").agg(
        sector=("sector","first"),
        industry=("industry","first"),
        total_shares=("shares","sum"),
        total_cost=("cost_basis","sum"),
        market_value=("market_value","sum"),
        recommendation=("recommendation","first"),
    ).reset_index()
    pos["unrealized_gain"] = pos["market_value"] - pos["total_cost"]
    pos["avg_cost"] = pos["total_cost"] / pos["total_shares"]
    return pos.sort_values("market_value", ascending=False)

def sector_analysis(positions, cash=MONEY_MARKET_CASH):
    """Compute current vs target sector weights."""
    total_equity = positions["market_value"].sum()
    total_portfolio = total_equity + cash
    
    sector_vals = positions.groupby("sector")["market_value"].sum()
    rows = []
    for sector, target in TARGET_WEIGHTS.items():
        if sector == "Money Market":
            current_val = cash
        else:
            current_val = sector_vals.get(sector, 0)
        current_wt = current_val / total_portfolio
        target_wt  = target
        deviation  = current_wt - target_wt
        rows.append({
            "sector": sector,
            "current_value": current_val,
            "current_weight": current_wt,
            "target_weight":  target_wt,
            "deviation":      deviation,
        })
    return pd.DataFrame(rows), total_portfolio

def generate_trading_plan(lots, positions, sector_df, total_portfolio, market_df):
    """
    Generate BUY and SELL recommendations based on:
    1. Analyst recommendations (Sell → sell; Strong Buy/Buy → consider buying)
    2. Sector rebalancing needs (overweight → trim; underweight → add)
    3. Single-stock concentration (>5% → trim)
    4. Tax lot optimization (prefer highest cost basis when selling)
    """
    sells = []
    buys  = []
    today = pd.Timestamp.today()
    
    pos_dict = positions.set_index("ticker").to_dict("index")
    sector_deviation = sector_df.set_index("sector")["deviation"].to_dict()
    
    # ─ SELL LOGIC ─
    for _, row in positions.iterrows():
        ticker = row["ticker"]
        sector = row["sector"]
        rec    = row["recommendation"]
        pos_wt = row["market_value"] / total_portfolio
        sec_dev = sector_deviation.get(sector, 0)
        
        reasons = []
        priority = 0
        
        if rec == "Sell":
            reasons.append("Analyst: Sell")
            priority += 3
        if pos_wt > MAX_SINGLE_STOCK:
            reasons.append(f"Concentration {pos_wt:.1%} > 5% limit")
            priority += 2
        if sec_dev > MAX_DEVIATION:
            reasons.append(f"Sector overweight {sec_dev:+.1%}")
            priority += 1
        
        if not reasons:
            continue
        
        # Select tax lots to sell (highest cost basis first to minimize gains)
        ticker_lots = lots[lots["ticker"] == ticker].copy()
        ticker_lots = ticker_lots.sort_values("cost_per_share", ascending=False)
        
        # Prefer long-term lots; if must sell short-term, flag it
        lt_lots = ticker_lots[ticker_lots["is_long_term"]]
        st_lots = ticker_lots[~ticker_lots["is_long_term"]]
        ordered_lots = pd.concat([lt_lots, st_lots])
        
        # How many shares to sell?
        if rec == "Sell" and sec_dev > MAX_DEVIATION:
            # Full exit
            shares_to_sell = row["total_shares"]
            action = "FULL EXIT"
        elif rec == "Sell":
            shares_to_sell = row["total_shares"]
            action = "FULL EXIT"
        elif pos_wt > MAX_SINGLE_STOCK:
            # Trim to 4.5%
            target_val = 0.045 * total_portfolio
            shares_to_sell = max(0, int((row["market_value"] - target_val) / row["market_value"] * row["total_shares"]))
            action = "TRIM"
        else:
            # Trim sector overweight modestly
            shares_to_sell = max(0, int(row["total_shares"] * 0.25))
            action = "PARTIAL TRIM"
        
        if shares_to_sell <= 0:
            continue
        
        # Assign lots
        assigned_lots = []
        remaining = shares_to_sell
        for _, lot in ordered_lots.iterrows():
            if remaining <= 0:
                break
            take = min(remaining, lot["shares"])
            gain = take * (lot["current_price"] - lot["cost_per_share"])
            term = "Long-term" if lot["is_long_term"] else "⚠️ Short-term"
            assigned_lots.append({
                "purchase_date": lot["purchase_date"].strftime("%Y-%m-%d"),
                "shares": int(take),
                "cost_per_share": lot["cost_per_share"],
                "current_price": lot["current_price"],
                "gain_loss": gain,
                "term": term,
            })
            remaining -= take
        
        total_proceeds = sum(l["shares"] * l["current_price"] for l in assigned_lots)
        total_gain     = sum(l["gain_loss"] for l in assigned_lots)
        
        sells.append({
            "ticker": ticker,
            "action": action,
            "sector": sector,
            "recommendation": rec,
            "reasons": reasons,
            "priority": priority,
            "shares_to_sell": shares_to_sell,
            "estimated_proceeds": total_proceeds,
            "estimated_gain_loss": total_gain,
            "lots": assigned_lots,
        })
    
    sells.sort(key=lambda x: x["priority"], reverse=True)
    
    # ─ BUY LOGIC ─
    price_map = market_df.set_index("ticker").to_dict("index")
    held_tickers = set(positions["ticker"].tolist())
    
    # Sectors needing buys
    underweight_sectors = {
        s: abs(d) for s, d in sector_deviation.items()
        if d < -MAX_DEVIATION and s != "Money Market"
    }
    
    # Find candidates: Strong Buy or Buy, not already held in excess, not banned
    candidates = market_df[
        (market_df["recommendation"].isin(["Strong Buy", "Buy"])) &
        (~market_df["ticker"].isin(BANNED_TICKERS))
    ].copy()
    
    # Score: prefer Strong Buy and underweight sectors
    def score(row):
        s = 2 if row["recommendation"] == "Strong Buy" else 1
        if row["sector"] in underweight_sectors:
            s += underweight_sectors[row["sector"]] * 100
        # Prefer mega/large caps
        if "Mega" in str(row.get("scalemarketcap","")): s += 0.5
        if "Large" in str(row.get("scalemarketcap","")): s += 0.3
        return s
    
    candidates["score"] = candidates.apply(score, axis=1)
    candidates = candidates.sort_values("score", ascending=False)
    
    # Allocate estimated buy capital (80% of sell proceeds)
    sell_proceeds = sum(s["estimated_proceeds"] for s in sells)
    buy_budget = sell_proceeds * 0.80
    
    seen_sectors = {}
    for _, row in candidates.iterrows():
        ticker = row["ticker"]
        sector = row["sector"]
        
        if buy_budget < 500:
            break
        
        # Skip if already overweight in this sector (unless we have underweight)
        sec_dev = sector_deviation.get(sector, 0)
        if sec_dev > 0 and sector not in underweight_sectors:
            continue
        
        # Limit to 3 buys per underweight sector; 1 per neutral sector
        limit = 3 if sector in underweight_sectors else 1
        if seen_sectors.get(sector, 0) >= limit:
            continue
        
        # Don't double-down too hard on existing large positions
        if ticker in held_tickers:
            existing_val = pos_dict.get(ticker, {}).get("market_value", 0)
            if existing_val / total_portfolio > 0.04:
                continue
        
        # Size the buy: invest up to 1.5% of portfolio
        target_invest = min(buy_budget, 0.015 * total_portfolio)
        current_price = row["close"]
        if current_price <= 0:
            continue
        shares = max(1, int(target_invest / current_price))
        invest_amt = shares * current_price
        
        buys.append({
            "ticker": ticker,
            "name": row["name"],
            "sector": sector,
            "recommendation": row["recommendation"],
            "current_price": current_price,
            "shares_to_buy": shares,
            "estimated_cost": invest_amt,
            "reason": f"{'Sector underweight ' + f'{sec_dev:+.1%}; ' if sector in underweight_sectors else ''}Analyst: {row['recommendation']}",
            "is_new_position": ticker not in held_tickers,
        })
        
        buy_budget -= invest_amt
        seen_sectors[sector] = seen_sectors.get(sector, 0) + 1
        
        if len(buys) >= 10:
            break
    
    return sells, buys

# ── UI Helpers ────────────────────────────────────────────────────────────────
def badge(rec):
    cls = {"Strong Buy":"sbuy","Buy":"buy","Hold":"hold","Sell":"sell"}.get(rec,"hold")
    return f'<span class="badge-{cls}">{rec}</span>'

def fmt_money(v):
    return f"${v:,.0f}"

def fmt_pct(v):
    return f"{v:+.2%}"

def color_class(v, invert=False):
    if invert:
        return "gain" if v < 0 else "loss"
    return "gain" if v > 0 else "loss"

# ── Main App ──────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div style="border-bottom: 2px solid #c9a84c; padding-bottom: 0.6rem; margin-bottom: 1.5rem;">
        <h1 style="margin:0; font-size: 2rem;">Chen Family Portfolio</h1>
        <p style="color: #8fa3b8; margin: 0.2rem 0 0; font-size: 0.95rem; font-family: 'IBM Plex Mono', monospace;">
            Margaret & David Chen · Taxable Brokerage · Generated {date}
        </p>
    </div>
    """.format(date=datetime.today().strftime("%B %d, %Y")), unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Agent Controls")
        run_btn = st.button("🔄 Generate Trading Plan", use_container_width=True)
        st.markdown("---")
        st.markdown("**Client:** Margaret & David Chen")
        st.markdown("**Account:** Taxable Brokerage")
        st.markdown("**State:** Texas")
        st.markdown("**Risk:** Moderate")
        st.markdown("---")
        st.markdown("**Constraints**")
        st.markdown("- Max stock concentration: 5%")
        st.markdown("- Max sector deviation: ±3pp")
        st.markdown("- No tobacco / crypto stocks")
        st.markdown("- Prefer long-term lots")
        st.markdown("- Highest cost basis first")
        st.markdown("---")
        st.markdown("**Target Allocation**")
        for sector, wt in TARGET_WEIGHTS.items():
            st.markdown(f"<small>{sector}: **{wt:.1%}**</small>", unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading market data from MotherDuck…"):
        try:
            market_df = load_market_data()
        except Exception as e:
            st.error(f"Database connection error: {e}")
            return
    
    lots_df   = load_portfolio_lots()
    lots      = build_portfolio(lots_df, market_df)
    positions = build_positions(lots)
    sector_df, total_portfolio = sector_analysis(positions)
    
    # ── Portfolio Overview ────────────────────────────────────────────────────
    total_equity  = positions["market_value"].sum()
    total_cost    = positions["total_cost"].sum()
    total_gain    = total_equity - total_cost
    
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Portfolio Value",   fmt_money(total_portfolio))
    c2.metric("Equity Value",      fmt_money(total_equity))
    c3.metric("Cash (Money Mkt)",  fmt_money(MONEY_MARKET_CASH))
    g_color = "normal" if total_gain >= 0 else "inverse"
    c4.metric("Unrealized Gain",   fmt_money(total_gain), f"{total_gain/total_cost:.1%}")
    c5.metric("Positions",         str(len(positions)))
    
    st.markdown("---")
    
    # ── Tab layout ────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Trading Plan", "📊 Sector Analysis", "💼 Holdings", "📁 Tax Lots"])
    
    # ── TAB 1: Trading Plan ───────────────────────────────────────────────────
    with tab1:
        if "plan" not in st.session_state:
            st.info("Click **Generate Trading Plan** in the sidebar to run the agent.")
        
        if run_btn or "plan" in st.session_state:
            if run_btn:
                with st.spinner("Agent analyzing portfolio…"):
                    sells, buys = generate_trading_plan(lots, positions, sector_df, total_portfolio, market_df)
                    st.session_state["plan"] = (sells, buys)
            
            sells, buys = st.session_state["plan"]
            
            # Summary strip
            total_proceeds  = sum(s["estimated_proceeds"]  for s in sells)
            total_gains     = sum(s["estimated_gain_loss"] for s in sells)
            total_buy_cost  = sum(b["estimated_cost"]      for b in buys)
            net_tax_gain    = total_gains
            
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Sell Orders",         len(sells))
            sc2.metric("Buy Orders",          len(buys))
            sc3.metric("Estimated Proceeds",  fmt_money(total_proceeds))
            sc4.metric("Est. Taxable Gain",   fmt_money(net_tax_gain))
            
            st.markdown("---")
            
            # ─ SELLS ─
            st.markdown("### 📤 Sell Recommendations")
            if not sells:
                st.success("No sell orders required at this time.")
            else:
                for s in sells:
                    gain_cls = "gain" if s["estimated_gain_loss"] > 0 else "loss"
                    gain_sym = "+" if s["estimated_gain_loss"] > 0 else ""
                    reasons_html = " · ".join(s["reasons"])
                    short_term_flag = any(l["term"].startswith("⚠️") for l in s["lots"])
                    short_flag_html = '<span style="color:#e8c97a;font-size:0.75rem">⚠️ Contains short-term lot</span>' if short_term_flag else ""
                    
                    with st.expander(
                        f"**{s['ticker']}** — {s['action']} — {s['shares_to_sell']:,} shares — {fmt_money(s['estimated_proceeds'])} proceeds",
                        expanded=(s["priority"] >= 3)
                    ):
                        cols = st.columns([2,1,1,1])
                        cols[0].markdown(f"**Sector:** {s['sector']}")
                        cols[1].markdown(f"**Rating:** {badge(s['recommendation'])}", unsafe_allow_html=True)
                        cols[2].markdown(f"**Gain/Loss:** <span class='{gain_cls}'>{gain_sym}{fmt_money(s['estimated_gain_loss'])}</span>", unsafe_allow_html=True)
                        cols[3].markdown(short_flag_html, unsafe_allow_html=True)
                        st.markdown(f"**Reasons:** {reasons_html}")
                        
                        # Lot detail table
                        lot_df = pd.DataFrame(s["lots"])
                        lot_df.columns = ["Purchase Date","Shares","Cost/Share","Current Price","Gain/Loss","Term"]
                        lot_df["Cost/Share"]     = lot_df["Cost/Share"].map("${:.2f}".format)
                        lot_df["Current Price"]  = lot_df["Current Price"].map("${:.2f}".format)
                        lot_df["Gain/Loss"]      = lot_df["Gain/Loss"].map("${:+,.0f}".format)
                        st.dataframe(lot_df, use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # ─ BUYS ─
            st.markdown("### 📥 Buy Recommendations")
            if not buys:
                st.info("No buy orders generated.")
            else:
                for b in buys:
                    new_badge = '<span style="background:rgba(201,168,76,0.2);color:#e8c97a;padding:2px 6px;border-radius:3px;font-size:0.75rem">NEW POSITION</span>' if b["is_new_position"] else ""
                    with st.expander(
                        f"**{b['ticker']}** — {b['shares_to_buy']:,} shares @ ${b['current_price']:.2f} — {fmt_money(b['estimated_cost'])} cost"
                    ):
                        cols = st.columns([2,1,1,1])
                        cols[0].markdown(f"**{b['name']}**")
                        cols[1].markdown(f"**Sector:** {b['sector']}")
                        cols[2].markdown(f"**Rating:** {badge(b['recommendation'])}", unsafe_allow_html=True)
                        cols[3].markdown(new_badge, unsafe_allow_html=True)
                        st.markdown(f"**Rationale:** {b['reason']}")
            
            # ─ Capital Summary ─
            st.markdown("---")
            st.markdown("### 💰 Capital Flow Summary")
            cf1, cf2, cf3 = st.columns(3)
            cf1.metric("Total Sell Proceeds",   fmt_money(total_proceeds))
            cf2.metric("Total Buy Deployment",  fmt_money(total_buy_cost))
            cf3.metric("Net Cash Change",       fmt_money(total_proceeds - total_buy_cost))
            
            st.markdown(f"""
            <div class='card'>
            <div class='card-title'>Tax Notes</div>
            <ul style='margin:0.4rem 0 0; color: var(--text-dim);'>
              <li>All lots selected using <strong>specific identification</strong> (highest cost basis first)</li>
              <li>Long-term lots prioritized to qualify for preferential capital gains rates</li>
              <li>Short-term lots flagged ⚠️ — review before executing if gain is significant</li>
              <li>Wash-sale rule: do not repurchase a sold position within 30 days if sold at a loss</li>
              <li>Texas has no state income tax — only federal capital gains apply</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
    
    # ── TAB 2: Sector Analysis ────────────────────────────────────────────────
    with tab2:
        st.markdown("### Sector Allocation vs. Target")
        
        # Table
        display_df = sector_df.copy()
        display_df["Current Weight"] = display_df["current_weight"].map("{:.2%}".format)
        display_df["Target Weight"]  = display_df["target_weight"].map("{:.2%}".format)
        display_df["Deviation"]      = display_df["deviation"].map("{:+.2%}".format)
        display_df["Current Value"]  = display_df["current_value"].map("${:,.0f}".format)
        display_df["Status"]         = display_df["deviation"].apply(
            lambda d: "⚠️ Over" if d > MAX_DEVIATION else ("⚠️ Under" if d < -MAX_DEVIATION else "✅ OK")
        )
        st.dataframe(
            display_df[["sector","Current Value","Current Weight","Target Weight","Deviation","Status"]].rename(columns={"sector":"Sector"}),
            use_container_width=True, hide_index=True
        )
        
        # Visual bar chart
        st.markdown("### Weight Comparison")
        chart_data = sector_df.set_index("sector")[["current_weight","target_weight"]] * 100
        chart_data.columns = ["Current %","Target %"]
        st.bar_chart(chart_data)
    
    # ── TAB 3: Holdings ───────────────────────────────────────────────────────
    with tab3:
        st.markdown("### Current Holdings")
        
        display_pos = positions.copy()
        display_pos["Weight"]         = (display_pos["market_value"] / total_portfolio).map("{:.2%}".format)
        display_pos["Market Value"]   = display_pos["market_value"].map("${:,.0f}".format)
        display_pos["Total Cost"]     = display_pos["total_cost"].map("${:,.0f}".format)
        display_pos["Avg Cost"]       = display_pos["avg_cost"].map("${:.2f}".format)
        display_pos["Unrealized G/L"] = display_pos["unrealized_gain"].map("${:+,.0f}".format)
        display_pos["Gain %"]         = (display_pos["unrealized_gain"]/display_pos["total_cost"]).map("{:+.1%}".format)
        display_pos["Rating"]         = display_pos["recommendation"]
        
        st.dataframe(
            display_pos[["ticker","sector","industry","total_shares","Market Value","Weight","Total Cost","Unrealized G/L","Gain %","Rating"]].rename(columns={
                "ticker":"Ticker","sector":"Sector","industry":"Industry","total_shares":"Shares"
            }),
            use_container_width=True, hide_index=True, height=600
        )
    
    # ── TAB 4: Tax Lots ───────────────────────────────────────────────────────
    with tab4:
        st.markdown("### Tax Lot Detail")
        
        filter_ticker = st.selectbox("Filter by ticker (optional)", ["All"] + sorted(lots["ticker"].unique().tolist()))
        
        display_lots = lots.copy()
        if filter_ticker != "All":
            display_lots = display_lots[display_lots["ticker"] == filter_ticker]
        
        display_lots["Term"]           = display_lots["is_long_term"].map({True:"Long-term",False:"Short-term"})
        display_lots["Purchase Date"]  = display_lots["purchase_date"].dt.strftime("%Y-%m-%d")
        display_lots["Cost/Share"]     = display_lots["cost_per_share"].map("${:.2f}".format)
        display_lots["Current Price"]  = display_lots["current_price"].map("${:.2f}".format)
        display_lots["Cost Basis"]     = display_lots["cost_basis"].map("${:,.0f}".format)
        display_lots["Market Value"]   = display_lots["market_value"].map("${:,.0f}".format)
        display_lots["Unrealized G/L"] = display_lots["unrealized_gain"].map("${:+,.0f}".format)
        display_lots["Gain %"]         = display_lots["gain_pct"].map("{:+.1f}%".format)
        
        st.dataframe(
            display_lots[["ticker","Purchase Date","Term","shares","Cost/Share","Current Price","Cost Basis","Market Value","Unrealized G/L","Gain %","recommendation"]].rename(columns={
                "ticker":"Ticker","shares":"Shares","recommendation":"Rating"
            }),
            use_container_width=True, hide_index=True, height=600
        )

if __name__ == "__main__":
    main()
