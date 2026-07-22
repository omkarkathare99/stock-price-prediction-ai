# 🇮🇳 Indian AI Stock Price Predictor & Visualizer

An interactive machine learning web application built with Python and Streamlit that predicts directional price movements (Up/Down) for stocks listed on the National Stock Exchange (NSE) and Bombay Stock Exchange (BSE) in Indian Rupees (₹).

---

## ⏱️ Project Timeline & Performance

* **Total Project Duration**: **2 Weeks** (Research, Feature Engineering, UI Design & Deployment)
* **Initial Setup & Environment Configuration**: ~5 - 10 mins
* **Data Ingestion (`yfinance`)**: ~2 - 3 seconds per stock query
* **Feature Engineering & Model Training**: ~1 - 2 seconds (Real-time RandomForest fit)
* **Dashboard Render Time**: Instantaneous (< 1 second reload via Streamlit caching)

---

## 🌟 Key Features

* **Real-time NSE Data Integration**: Fetches market data directly using `yfinance`.
* **30+ Pre-configured Indian Tickers**: Includes top companies across IT, Banking, FMCG, Auto, Energy, and Pharma sectors.
* **Custom Ticker Support**: Analyze any listed stock by entering ticker symbols (e.g., `ZOMATO.NS`, `SUZLON.NS`, `PAYTM.NS`).
* **Technical Indicators**: Calculates Moving Averages (`SMA 10`, `SMA 50`), Relative Strength Index (`RSI`), and Volatility metrics.
* **Machine Learning Engine**: Uses a `RandomForestClassifier` trained on historical technical indicators to predict next-day bullish/bearish trends.

---

## 🛠️ Built With

* **Python 3.10+**
* **Streamlit** - Web UI Framework
* **scikit-learn** - Machine Learning Library
* **yfinance** - Financial Market Data Retrieval
* **Pandas & NumPy** - Data Manipulation & Feature Engineering

---

