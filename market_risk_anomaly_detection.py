"""
Market Risk Anomaly Detection Engine
=====================================
A quantitative risk management system that detects correlation structure 
breakdown in multi-asset portfolios using PCA-based anomaly detection 
and calculates Value at Risk (VaR) using PySpark.

Author: Quantitative Development Team
Compatible with: Google Colab, Local Python Environment
"""

# -----------------------------------------------------------------------------
# SECTION 1: ENVIRONMENT SETUP AND IMPORTS
# -----------------------------------------------------------------------------

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# PySpark imports for distributed computing demonstration
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType

# -----------------------------------------------------------------------------
# SECTION 2: CONFIGURATION PARAMETERS
# -----------------------------------------------------------------------------

class Config:
    """Central configuration for the risk detection engine."""
    
    # Asset universe representing major asset classes
    TICKERS = {
        'SPY': 'US Equities',      # S&P 500 ETF
        'TLT': 'US Treasuries',    # 20+ Year Treasury Bond ETF
        'GLD': 'Gold',             # Gold ETF
        'EURUSD=X': 'EUR/USD FX'   # Euro/Dollar Exchange Rate
    }
    
    # Time horizon for historical data
    LOOKBACK_YEARS = 5
    
    # Risk parameters
    VAR_CONFIDENCE_LEVEL = 0.95           # 95% VaR
    VAR_ROLLING_WINDOW = 252              # Trading days in a year
    
    # PCA anomaly detection parameters
    PCA_ROLLING_WINDOW = 60               # Rolling window for PCA fitting
    PCA_N_COMPONENTS = 3                  # Components to retain for reconstruction
    ANOMALY_THRESHOLD_SIGMA = 2.0         # Standard deviations for anomaly flag
    
    # Portfolio weights (equal-weighted)
    PORTFOLIO_WEIGHTS = None  # Will be set dynamically based on assets


# -----------------------------------------------------------------------------
# SECTION 3: DATA INGESTION MODULE
# -----------------------------------------------------------------------------

def fetch_market_data(tickers: list, years: int) -> pd.DataFrame:
    """
    Download adjusted close prices from Yahoo Finance.
    
    Parameters
    ----------
    tickers : list
        List of ticker symbols to download
    years : int
        Number of years of historical data
    
    Returns
    -------
    pd.DataFrame
        DataFrame with adjusted close prices indexed by date
    """
    end_date = datetime.today()
    start_date = end_date - timedelta(days=years * 365)
    
    data = yf.download(
        tickers=tickers,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        auto_adjust=True,
        progress=False
    )
    
    # Extract Close prices (auto_adjust=True means these are adjusted)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data
    
    # Clean column names for forex ticker
    prices.columns = [col.replace('=X', '') for col in prices.columns]
    
    return prices.dropna()


def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily logarithmic returns.
    
    Log returns are preferred in quantitative finance because:
    1. They are time-additive (multi-period returns = sum of single-period)
    2. They approximate normal distribution better than simple returns
    3. They are symmetric for gains and losses
    
    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame of asset prices
    
    Returns
    -------
    pd.DataFrame
        DataFrame of log returns
    """
    log_returns = np.log(prices / prices.shift(1))
    return log_returns.dropna()


# -----------------------------------------------------------------------------
# SECTION 4: PYSPARK VALUE AT RISK CALCULATION
# -----------------------------------------------------------------------------

def initialize_spark_session() -> SparkSession:
    """
    Initialize a local Spark session for distributed computing.
    
    In production, this would connect to a cluster. For demonstration,
    we use local mode which still showcases PySpark API proficiency.
    """
    spark = SparkSession.builder \
        .appName("MarketRiskAnomalyDetection") \
        .master("local[*]") \
        .config("spark.sql.shuffle.partitions", "4") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def pandas_to_spark(spark: SparkSession, pdf: pd.DataFrame) -> 'pyspark.sql.DataFrame':
    """
    Convert Pandas DataFrame to PySpark DataFrame.
    
    This conversion is essential for scaling the analysis to larger datasets
    that exceed single-machine memory capacity.
    """
    pdf_reset = pdf.reset_index()
    pdf_reset.columns = ['Date'] + list(pdf.columns)
    pdf_reset['Date'] = pdf_reset['Date'].astype(str)
    
    return spark.createDataFrame(pdf_reset)


def calculate_portfolio_returns_spark(sdf, weights: dict):
    """
    Calculate equal-weighted portfolio returns using PySpark.
    
    Parameters
    ----------
    sdf : pyspark.sql.DataFrame
        Spark DataFrame with asset returns
    weights : dict
        Dictionary of asset weights
    
    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame with portfolio returns column added
    """
    weight_val = 1.0 / len(weights)
    
    # Build portfolio return as weighted sum of individual asset returns
    portfolio_expr = sum(
        F.col(asset) * weight_val for asset in weights.keys()
    )
    
    return sdf.withColumn("Portfolio_Return", portfolio_expr)


def calculate_rolling_var_spark(sdf, window_size: int, confidence: float):
    """
    Calculate rolling Historical Value at Risk using PySpark.
    
    Historical VaR (also called Historical Simulation) is a non-parametric
    approach that makes no assumptions about return distribution. It uses
    the actual historical return distribution to estimate potential losses.
    
    The 95% VaR represents the loss level that will not be exceeded with
    95% confidence over the specified time horizon.
    
    Parameters
    ----------
    sdf : pyspark.sql.DataFrame
        DataFrame with portfolio returns
    window_size : int
        Rolling window size for VaR calculation
    confidence : float
        Confidence level (e.g., 0.95 for 95% VaR)
    
    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame with rolling VaR column
    """
    # Define UDF to calculate percentile from array
    def calculate_percentile_udf(returns_array, percentile):
        if returns_array is None or len(returns_array) < window_size:
            return None
        sorted_returns = sorted(returns_array)
        index = int(percentile * len(sorted_returns))
        return float(sorted_returns[index])
    
    # Register UDF
    var_percentile = 1.0 - confidence
    percentile_udf = F.udf(lambda x: calculate_percentile_udf(x, var_percentile), DoubleType())
    
    # Define window specification for rolling calculation
    window_spec = Window.orderBy("Date").rowsBetween(
        -(window_size - 1), 0
    )
    
    # Collect returns in rolling window
    sdf = sdf.withColumn(
        "returns_window",
        F.collect_list("Portfolio_Return").over(window_spec)
    )
    
    # Calculate VaR percentile using UDF (left tail of distribution)
    # 95% VaR = 5th percentile of returns
    sdf = sdf.withColumn(
        "rolling_VaR_95",
        percentile_udf(F.col("returns_window"))
    )
    
    # VaR is typically expressed as a positive number representing loss
    sdf = sdf.withColumn(
        "rolling_VaR_95",
        F.when(
            F.col("rolling_VaR_95").isNotNull(),
            -1 * F.col("rolling_VaR_95")  # Convert to positive loss value
        ).otherwise(F.lit(None))
    )
    
    return sdf.drop("returns_window")


# -----------------------------------------------------------------------------
# SECTION 5: PCA-BASED ANOMALY DETECTION
# -----------------------------------------------------------------------------

"""
WHY PCA FOR CORRELATION BREAKDOWN DETECTION?
============================================

Principal Component Analysis captures the dominant correlation structure of 
asset returns. Under normal market conditions, a small number of principal 
components explain most of the portfolio variance because assets move in 
predictable, correlated patterns driven by common factors (market risk, 
interest rate risk, etc.).

During market stress events (2008 crisis, COVID crash, etc.), the historical
correlation structure breaks down:
- Assets that typically move together may diverge
- Safe havens may fail to provide protection
- Cross-asset correlations spike toward 1 or -1

This breakdown manifests as HIGH RECONSTRUCTION ERROR:
1. We fit PCA on a rolling window of "normal" market behavior
2. We reconstruct today's returns using only the top principal components
3. If reconstruction error is abnormally high, the current market regime
   differs significantly from recent history - indicating systemic stress

This approach is superior to simple correlation monitoring because:
- PCA captures multi-dimensional correlation structure simultaneously
- It's computationally efficient for high-dimensional portfolios
- Reconstruction error provides a single, interpretable risk metric
"""


def calculate_pca_reconstruction_error(
    returns: pd.DataFrame,
    window_size: int,
    n_components: int
) -> pd.Series:
    """
    Calculate rolling PCA reconstruction error for anomaly detection.
    
    The reconstruction error measures how well today's returns can be
    explained by the principal components derived from recent history.
    High error indicates the current market behavior deviates from the
    learned correlation structure.
    
    Parameters
    ----------
    returns : pd.DataFrame
        DataFrame of asset returns
    window_size : int
        Rolling window for PCA fitting
    n_components : int
        Number of principal components to retain
    
    Returns
    -------
    pd.Series
        Series of reconstruction errors indexed by date
    """
    n_assets = returns.shape[1]
    n_components = min(n_components, n_assets)
    
    reconstruction_errors = pd.Series(index=returns.index, dtype=float)
    
    for i in range(window_size, len(returns)):
        # Extract rolling window for training (excluding current day)
        window_data = returns.iloc[i - window_size:i].values
        current_observation = returns.iloc[i].values.reshape(1, -1)
        
        # Standardize the data (PCA is sensitive to scale)
        scaler = StandardScaler()
        window_scaled = scaler.fit_transform(window_data)
        current_scaled = scaler.transform(current_observation)
        
        # Fit PCA on the rolling window
        pca = PCA(n_components=n_components)
        pca.fit(window_scaled)
        
        # Project current observation to PC space and reconstruct
        projected = pca.transform(current_scaled)
        reconstructed = pca.inverse_transform(projected)
        
        # Calculate Mean Squared Error between original and reconstructed
        mse = np.mean((current_scaled - reconstructed) ** 2)
        reconstruction_errors.iloc[i] = mse
    
    return reconstruction_errors


def flag_anomalies(
    reconstruction_errors: pd.Series,
    threshold_sigma: float
) -> pd.Series:
    """
    Flag observations where reconstruction error exceeds threshold.
    
    An anomaly is flagged when the reconstruction error is more than
    threshold_sigma standard deviations above the rolling mean. This
    indicates the correlation structure has broken down significantly.
    
    Parameters
    ----------
    reconstruction_errors : pd.Series
        Series of reconstruction errors
    threshold_sigma : float
        Number of standard deviations for anomaly threshold
    
    Returns
    -------
    pd.Series
        Binary series (0/1) indicating anomaly flags
    """
    # Calculate rolling statistics for dynamic thresholding
    rolling_mean = reconstruction_errors.rolling(
        window=Config.PCA_ROLLING_WINDOW,
        min_periods=Config.PCA_ROLLING_WINDOW
    ).mean()
    
    rolling_std = reconstruction_errors.rolling(
        window=Config.PCA_ROLLING_WINDOW,
        min_periods=Config.PCA_ROLLING_WINDOW
    ).std()
    
    # Flag if error > mean + threshold * std
    threshold = rolling_mean + (threshold_sigma * rolling_std)
    anomaly_flags = (reconstruction_errors > threshold).astype(int)
    
    return anomaly_flags


# -----------------------------------------------------------------------------
# SECTION 6: MAIN EXECUTION PIPELINE
# -----------------------------------------------------------------------------

def run_risk_detection_pipeline():
    """
    Execute the complete market risk anomaly detection pipeline.
    
    Returns
    -------
    pd.DataFrame
        Final dataset ready for Tableau visualization
    """
    # Step 1: Data Ingestion
    print("Stage 1: Fetching market data...")
    tickers = list(Config.TICKERS.keys())
    prices = fetch_market_data(tickers, Config.LOOKBACK_YEARS)
    returns = calculate_log_returns(prices)
    
    # Clean column names
    returns.columns = [col.replace('=X', '') for col in returns.columns]
    asset_cols = list(returns.columns)
    
    print(f"  Data range: {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"  Total observations: {len(returns)}")
    
    # Step 2: Initialize Spark and calculate VaR
    print("\nStage 2: PySpark VaR calculation...")
    spark = initialize_spark_session()
    
    sdf = pandas_to_spark(spark, returns)
    
    weights = {col: 1.0/len(asset_cols) for col in asset_cols}
    sdf = calculate_portfolio_returns_spark(sdf, weights)
    sdf = calculate_rolling_var_spark(
        sdf, 
        Config.VAR_ROLLING_WINDOW, 
        Config.VAR_CONFIDENCE_LEVEL
    )
    
    # Convert back to Pandas for PCA (sklearn requires local data)
    result_pdf = sdf.select(
        "Date", "Portfolio_Return", "rolling_VaR_95"
    ).toPandas()
    
    result_pdf['Date'] = pd.to_datetime(result_pdf['Date'])
    result_pdf = result_pdf.set_index('Date').sort_index()
    
    spark.stop()
    print("  VaR calculation complete.")
    
    # Step 3: PCA Anomaly Detection
    print("\nStage 3: PCA anomaly detection...")
    reconstruction_errors = calculate_pca_reconstruction_error(
        returns,
        Config.PCA_ROLLING_WINDOW,
        Config.PCA_N_COMPONENTS
    )
    
    anomaly_flags = flag_anomalies(
        reconstruction_errors,
        Config.ANOMALY_THRESHOLD_SIGMA
    )
    
    # Step 4: Merge results
    print("\nStage 4: Compiling final dataset...")
    result_pdf['Reconstruction_Error'] = reconstruction_errors
    result_pdf['Anomaly_Flag'] = anomaly_flags
    
    # Remove rows with insufficient data for calculations
    final_df = result_pdf.dropna()
    
    anomaly_count = final_df['Anomaly_Flag'].sum()
    anomaly_pct = 100 * anomaly_count / len(final_df)
    print(f"  Anomalies detected: {anomaly_count} ({anomaly_pct:.1f}% of observations)")
    
    return final_df


def export_for_tableau(df: pd.DataFrame, filename: str):
    """
    Export the risk metrics DataFrame to CSV for Tableau visualization.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with risk metrics
    filename : str
        Output filename
    """
    output_df = df.reset_index()
    output_df.columns = [
        'Date', 'Portfolio_Return', 'rolling_VaR_95', 
        'Reconstruction_Error', 'Anomaly_Flag'
    ]
    
    # Format numeric columns
    output_df['Portfolio_Return'] = output_df['Portfolio_Return'].round(6)
    output_df['rolling_VaR_95'] = output_df['rolling_VaR_95'].round(6)
    output_df['Reconstruction_Error'] = output_df['Reconstruction_Error'].round(6)
    output_df['Anomaly_Flag'] = output_df['Anomaly_Flag'].astype(int)
    
    output_df.to_csv(filename, index=False)
    print(f"\nOutput saved to: {filename}")


# -----------------------------------------------------------------------------
# SECTION 7: EXECUTION ENTRY POINT
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    
    print("=" * 60)
    print("MARKET RISK ANOMALY DETECTION ENGINE")
    print("=" * 60)
    
    # Run the complete pipeline
    risk_data = run_risk_detection_pipeline()
    
    # Export for Tableau
    export_for_tableau(risk_data, "risk_dashboard_data.csv")
    
    # Display sample output
    print("\nSample output (last 10 rows):")
    print("-" * 60)
    print(risk_data.tail(10).to_string())
    
    print("\n" + "=" * 60)
    print("Pipeline execution complete.")
    print("=" * 60)

