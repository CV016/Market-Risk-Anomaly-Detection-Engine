# Market Risk Anomaly Detection Engine

A production-grade quantitative risk management system that detects correlation structure breakdown in multi-asset portfolios using PCA-based anomaly detection and calculates Value at Risk (VaR) using distributed computing.

## Overview

This project demonstrates advanced quantitative finance and data engineering skills by combining:
- **Distributed Computing**: PySpark for scalable VaR calculations
- **Machine Learning**: PCA-based anomaly detection for systemic risk monitoring
- **Risk Management**: Historical Value at Risk (VaR) computation
- **Data Engineering**: End-to-end pipeline from data ingestion to visualization

## Business Problem

In financial markets, asset correlations typically follow predictable patterns driven by common risk factors. However, during market stress events (2008 financial crisis, COVID-19 crash, etc.), these correlation structures break down unpredictably. Traditional risk models fail to detect these regime changes in real-time, leading to catastrophic losses.

This engine provides early warning signals by detecting when the current market behavior deviates significantly from the learned correlation structure.

## Technical Architecture

### Data Pipeline
1. **Data Ingestion**: Download 5 years of daily adjusted close prices for major asset classes
2. **Feature Engineering**: Calculate log returns (preferred for time-additive properties)
3. **Distributed Processing**: PySpark-based portfolio VaR calculation
4. **Anomaly Detection**: Rolling PCA with reconstruction error monitoring
5. **Output**: CSV export ready for Tableau visualization

### Asset Universe
- **SPY**: S&P 500 ETF (US Equities)
- **TLT**: 20+ Year Treasury Bond ETF (US Fixed Income)
- **GLD**: Gold ETF (Commodities)
- **EURUSD=X**: Euro/Dollar Exchange Rate (Foreign Exchange)

## Key Methodologies

### Historical Value at Risk (VaR)
- **Approach**: Non-parametric, distribution-free method
- **Calculation**: 95th percentile of historical return distribution
- **Window**: 252 trading days (1 year rolling window)
- **Implementation**: PySpark for horizontal scalability

### PCA Anomaly Detection

**Why PCA for Correlation Breakdown?**

Principal Component Analysis captures the dominant modes of variation in multi-asset returns. Under normal conditions, a small number of components explain most variance because assets move together driven by common factors (market risk, interest rates, etc.).

**Detection Mechanism:**
1. Fit PCA on 60-day rolling window of returns
2. Retain top 3 principal components
3. Reconstruct current day's returns using these components
4. Calculate reconstruction error (MSE between actual and reconstructed)
5. Flag anomaly if error exceeds 2 standard deviations

## Installation

### Local Environment
```bash
pip install -r requirements.txt
python market_risk_anomaly_detection.py
```


