import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Indian AI Stock Predictor", layout="wide")

st.title("🇮🇳 Indian Stock Price Predictor & Visualizer")
st.write("Predicting directional movement (Up/Down) for NSE stocks using Machine Learning.")

# Expanded list of major Indian Stocks (Nifty 50 & Top Cap)
INDIAN_STOCKS = {
    "Enter Any Custom Ticker": "CUSTOM",
    # IT Sector
    "Tata Consultancy Services (TCS)": "TCS.NS",
    "Infosys": "INFY.NS",
    "Wipro": "WIPRO.NS",
    "HCL Technologies": "HCLTECH.NS",
    "Tech Mahindra": "TECHM.NS",
    # Banking & Financials
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India (SBI)": "SBIN.NS",
    "Axis Bank": "AXISBANK.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    # Energy, Oil & Conglomerates
    "Reliance Industries": "RELIANCE.NS",
    "Adani Enterprises": "ADANIENT.NS",
    "Adani Ports": "ADANIPORTS.NS",
    "NTPC": "NTPC.NS",
    "Power Grid Corporation": "POWERGRID.NS",
    "ONGC": "ONGC.NS",
    # Automobile
    "Tata Motors": "TATAMOTORS.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Mahindra & Mahindra": "M&M.NS",
    "Bajaj Auto": "BAJAJ-AUTO.NS",
    # Consumer Goods (FMCG & Retail)
    "Hindustan Unilever": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "Nestle India": "NESTLEIND.NS",
    "Titan Company": "TITAN.NS",
    "Trent": "TRENT.NS",
    # Metals, Cement & Infrastructure
    "Larsen & Toubro (L&T)": "LT.NS",
    "Tata Steel": "TATASTEEL.NS",
    "Hindalco Industries": "HINDALCO.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    # Pharma & Healthcare
    "Sun Pharma": "SUNPHARMA.NS",
    "Cipla": "CIPLA.NS",
    "Dr. Reddy's Laboratories": "DRREDDY.NS",
    "Apollo Hospitals": "APOLLOHOSP.NS"
}

# Sidebar Controls
st.sidebar.header("User Options")
selected_option = st.sidebar.selectbox("Select Indian Stock", list(INDIAN_STOCKS.keys()))

if INDIAN_STOCKS[selected_option] == "CUSTOM":
    ticker = st.sidebar.text_input("Enter Ticker Symbol (e.g. ZOMATO.NS, SUZLON.NS)", value="RELIANCE.NS").strip().upper()
else:
    ticker = INDIAN_STOCKS[selected_option]

start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("today"))

@st.cache_data
def load_data(symbol, start, end):
    # progress=False AND threads=False prevents Windows console encoding/flush errors
    df = yf.download(symbol, start=start, end=end, progress=False, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

data_load_state = st.text(f"Fetching data for {ticker}...")
df = load_data(ticker, start_date, end_date)
data_load_state.text("")

if df.empty:
    st.error(f"No data found for '{ticker}'. Ensure NSE stock tickers end with '.NS' (e.g., RELIANCE.NS) or BSE tickers end with '.BO' (e.g., RELIANCE.BO).")
else:
    # Feature Engineering
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_Diff'] = df['SMA_10'] - df['SMA_50']

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    df['Pct_Change'] = df['Close'].pct_change()
    df['Volatility'] = df['Pct_Change'].rolling(window=20).std()
    df['Lag_1'] = df['Pct_Change'].shift(1)
    df['Lag_2'] = df['Pct_Change'].shift(2)

    df_clean = df.dropna()

    features = ['SMA_Diff', 'RSI', 'Volatility', 'Lag_1', 'Lag_2']
    X = df_clean[features]
    y = df_clean['Target']

    split = int(len(df_clean) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # Latest Prediction
    latest_features = X.iloc[[-1]]
    next_day_pred = model.predict(latest_features)[0]
    next_day_prob = model.predict_proba(latest_features)[0][next_day_pred]

    # Dashboard Metrics in INR
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Test Accuracy", f"{acc:.2%}")
    
    if next_day_pred == 1:
        col2.metric("Next Day Forecast", "📈 BULLISH (UP)", delta=f"{next_day_prob:.1%} confidence")
    else:
        col2.metric("Next Day Forecast", "📉 BEARISH (DOWN)", delta=f"-{next_day_prob:.1%} confidence", delta_color="inverse")
    
    latest_price = df['Close'].iloc[-1]
    col3.metric("Latest Close Price", f"₹{latest_price:,.2f}")

    # Charts
    st.subheader(f"{ticker} Historical Close Price (₹) & Moving Averages")
    st.line_chart(df[['Close', 'SMA_10', 'SMA_50']])

    st.subheader("Relative Strength Index (RSI)")
    st.line_chart(df['RSI'])

    # Charts
    st.subheader(f"{ticker} Historical Close Price (₹) & Moving Averages")
    st.line_chart(df[['Close', 'SMA_10', 'SMA_50']])

    st.subheader("Relative Strength Index (RSI)")
    st.line_chart(df['RSI'])

   # Footer Credit
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; font-size: 16px; font-weight: bold;'>Made with ❤️ by Omkar Kathare | 📧 <a href='mailto:omkarkathareworkplace@gmail.com'>omkarkathareworkplace@gmail.com</a></p>", 
        unsafe_allow_html=True
    )