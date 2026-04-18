"""Feature engineering service using SQL queries for fraud detection."""

import logging
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import pandas as pd
import numpy as np

from src.config import config
from src.services.database import DatabaseService
from src.utils.security import SecurityUtils

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering using SQL queries for fraud detection."""

    def __init__(self, db_service: Optional[DatabaseService] = None):
        self.db_service = db_service or DatabaseService()
        self.logger = logging.getLogger(self.__class__.__name__)

        # Feature definitions for fraud detection
        self.feature_templates = {
            'transaction_amount': [
                'amount_log',  # Log transform for skewed amounts
                'amount_zscore',  # Z-score of amount
                'amount_is_round',  # Binary: is amount a round number
                'amount_decimal_places',  # Number of decimal places
            ],
            'temporal': [
                'hour_of_day',  # Hour transaction occurred
                'day_of_week',  # Day of week
                'is_weekend',  # Binary: weekend transaction
                'is_business_hours',  # Binary: during business hours
                'time_since_midnight',  # Seconds since midnight
            ],
            'velocity': [
                'count_last_1h',  # Transaction count in last hour
                'count_last_24h',  # Transaction count in last 24h
                'sum_last_24h',  # Sum of amounts in last 24h
                'avg_last_24h',  # Average amount in last 24h
                'velocity_score',  # Composite velocity metric
            ],
            'behavioral': [
                'unique_merchants_24h',  # Unique merchants in 24h
                'unique_devices_24h',  # Unique devices in 24h
                'location_change_score',  # How often location changes
                'amount_std_24h',  # Standard deviation of amounts
            ],
            'merchant': [
                'merchant_risk_score',  # Historical risk score for merchant
                'merchant_volume_24h',  # Transaction volume for merchant
                'merchant_fraud_rate',  # Historical fraud rate
            ],
            'card': [
                'card_age_days',  # Days since card issued
                'card_verification_type',  # CVV required, etc.
                'card_is_international',  # Foreign card indicator
                'card_bin_risk',  # BIN (first 6 digits) risk score
            ],
            'customer': [
                'customer_tenure_days',  # Days as customer
                'customer_total_txns',  # Total transactions
                'customer_avg_amount',  # Average transaction amount
                'customer_fraud_history',  # Past fraud flag
            ],
        }

    def generate_features_from_table(
        self,
        source_table: str,
        output_table: str,
        timestamp_column: str = 'transaction_time',
        amount_column: str = 'amount',
        customer_id_column: str = 'customer_id',
        merchant_id_column: str = 'merchant_id',
        transaction_id_column: str = 'transaction_id'
    ) -> Dict[str, Any]:
        """
        Generate features from a transaction table using SQL.

        Args:
            source_table: Source table name
            output_table: Output table name for features
            timestamp_column: Name of timestamp column
            amount_column: Name of amount column
            customer_id_column: Name of customer ID column
            merchant_id_column: Name of merchant ID column
            transaction_id_column: Name of transaction ID column

        Returns:
            Dictionary with feature generation info
        """
        # Validate table and column names for SQL injection prevention
        if not SecurityUtils.is_valid_table_name(source_table):
            raise ValueError(f"Invalid table name: {source_table}")
        if not SecurityUtils.is_valid_table_name(output_table):
            raise ValueError(f"Invalid table name: {output_table}")

        self.logger.info(f"Generating features from {source_table}")

        # Build feature SQL using CTEs
        feature_sql = self._build_feature_sql(
            source_table=source_table,
            timestamp_column=timestamp_column,
            amount_column=amount_column,
            customer_id_column=customer_id_column,
            merchant_id_column=merchant_id_column,
            transaction_id_column=transaction_id_column,
            output_table=output_table
        )

        # Execute the feature generation SQL
        result = self.db_service.execute_script(feature_sql)

        if result['success']:
            row_count = self._get_row_count(output_table)
            self.logger.info(f"Generated features for {row_count} rows")
            return {
                'success': True,
                'output_table': output_table,
                'row_count': row_count,
                'features_generated': self._get_feature_count(output_table)
            }
        else:
            raise RuntimeError(f"Feature generation failed: {result.get('error')}")

    def _build_feature_sql(
        self,
        source_table: str,
        timestamp_column: str,
        amount_column: str,
        customer_id_column: str,
        merchant_id_column: str,
        transaction_id_column: str,
        output_table: str
    ) -> str:
        """Build the SQL for feature generation."""

        # Get column types for the source table
        columns_info = self.db_service.get_table_columns(source_table)
        column_types = {col['name']: col['data_type'] for col in columns_info}

        sql = f"""
-- Feature Engineering SQL for Fraud Detection
-- Generated at: {datetime.now().isoformat()}

-- Drop output table if exists
DROP TABLE IF EXISTS {output_table};

-- CTE 1: Base with temporal features
WITH base_features AS (
    SELECT
        {transaction_id_column} as txn_id,
        {customer_id_column} as customer_id,
        {merchant_id_column} as merchant_id,
        {amount_column} as amount,
        {timestamp_column} as txn_timestamp,

        -- Temporal features
        EXTRACT(HOUR FROM {timestamp_column}) as hour_of_day,
        EXTRACT(DOW FROM {timestamp_column}) as day_of_week,
        CASE WHEN EXTRACT(DOW FROM {timestamp_column}) IN (0, 6) THEN 1 ELSE 0 END as is_weekend,
        CASE WHEN EXTRACT(HOUR FROM {timestamp_column}) BETWEEN 9 AND 17 THEN 1 ELSE 0 END as is_business_hours,
        EXTRACT(EPOCH FROM {timestamp_column} - DATE_TRUNC('day', {timestamp_column})) as time_since_midnight,

        -- Amount features
        CASE WHEN {amount_column} > 0 THEN LOG(10, {amount_column} + 1) ELSE 0 END as amount_log,
        {amount_column} % 1 as amount_decimal_part

    FROM {source_table}
),

-- CTE 2: Calculate customer-level aggregates
customer_stats AS (
    SELECT
        customer_id,
        COUNT(*) as customer_total_txns,
        AVG(amount) as customer_avg_amount,
        STDDEV(amount) as customer_amount_std,
        SUM(amount) as customer_total_amount,
        MIN(amount) as customer_min_amount,
        MAX(amount) as customer_max_amount
    FROM base_features
    GROUP BY customer_id
),

-- CTE 3: Calculate merchant-level aggregates
merchant_stats AS (
    SELECT
        merchant_id,
        COUNT(*) as merchant_total_txns,
        AVG(amount) as merchant_avg_amount,
        SUM(amount) as merchant_total_amount
    FROM base_features
    GROUP BY merchant_id
),

-- CTE 4: Calculate velocity features (transaction counts in various windows)
velocity_features AS (
    SELECT
        txn_id,
        COUNT(*) OVER (
            PARTITION BY customer_id
            ORDER BY txn_timestamp
            RANGE INTERVAL '1 hour' PRECEDING
        ) - 1 as count_last_1h,

        COUNT(*) OVER (
            PARTITION BY customer_id
            ORDER BY txn_timestamp
            RANGE INTERVAL '24 hours' PRECEDING
        ) - 1 as count_last_24h,

        SUM(amount) OVER (
            PARTITION BY customer_id
            ORDER BY txn_timestamp
            RANGE INTERVAL '24 hours' PRECEDING
        ) - amount as sum_last_24h,

        AVG(amount) OVER (
            PARTITION BY customer_id
            ORDER BY txn_timestamp
            RANGE INTERVAL '24 hours' PRECEDING
        ) as avg_last_24h

    FROM base_features
),

-- CTE 5: Calculate merchant risk scores based on volume
merchant_risk AS (
    SELECT
        merchant_id,
        merchant_total_txns,
        CASE
            WHEN merchant_total_txns > 1000 THEN 0.1
            WHEN merchant_total_txns > 100 THEN 0.3
            WHEN merchant_total_txns > 10 THEN 0.5
            ELSE 0.7
        END as merchant_risk_score
    FROM merchant_stats
),

-- CTE 6: Calculate z-scores for amounts
amount_stats AS (
    SELECT
        AVG(amount) as overall_avg,
        STDDEV(amount) as overall_std
    FROM base_features
),

-- Final: Combine all features
final_features AS (
    SELECT
        bf.txn_id,
        bf.customer_id,
        bf.merchant_id,
        bf.amount,

        -- Temporal features
        bf.hour_of_day,
        bf.day_of_week,
        bf.is_weekend,
        bf.is_business_hours,
        bf.time_since_midnight,

        -- Amount features
        bf.amount_log,
        CASE WHEN bf.amount_decimal_part = 0 THEN 1 ELSE 0 END as amount_is_round,
        LENGTH(CAST(bf.amount_decimal_part AS TEXT)) - 2 as amount_decimal_places,

        -- Z-score for amount
        (bf.amount - ags.overall_avg) / NULLIF(ags.overall_std, 0) as amount_zscore,

        -- Velocity features
        vf.count_last_1h,
        vf.count_last_24h,
        vf.sum_last_24h,
        vf.avg_last_24h,

        -- Velocity score (composite)
        (COALESCE(vf.count_last_1h, 0) * 0.4 +
         COALESCE(vf.count_last_24h, 0) * 0.3 +
         COALESCE(vf.sum_last_24h, 0) / NULLIF(bf.amount, 0) * 0.3) as velocity_score,

        -- Customer features
        cs.customer_total_txns,
        cs.customer_avg_amount,
        cs.customer_amount_std,
        cs.customer_total_amount,
        cs.customer_min_amount,
        cs.customer_max_amount,

        -- Merchant features
        mr.merchant_risk_score,
        mr.merchant_total_txns as merchant_txn_count,

        -- Time since midnight as hour:minute
        TO_CHAR(bf.txn_timestamp, 'HH24:MI') as txn_hour_minute

    FROM base_features bf
    LEFT JOIN customer_stats cs ON bf.customer_id = cs.customer_id
    LEFT JOIN merchant_risk mr ON bf.merchant_id = mr.merchant_id
    LEFT JOIN velocity_features vf ON bf.txn_id = vf.txn_id
    LEFT JOIN amount_stats ags ON 1=1
)

-- Create output table with all features
SELECT * INTO {output_table} FROM final_features;

-- Add primary key
ALTER TABLE {output_table} ADD COLUMN id SERIAL PRIMARY KEY;
"""

        return sql

    def generate_feature_statistics(self, table_name: str) -> Dict[str, Any]:
        """Generate statistics for features in a table."""
        if not SecurityUtils.is_valid_table_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")

        columns = self.db_service.get_table_columns(table_name)
        numeric_columns = [
            col['name'] for col in columns
            if 'int' in col['data_type'].lower() or 'float' in col['data_type'].lower()
        ]

        statistics = {}
        for col in numeric_columns:
            stats = self.db_service.execute_query(
                f"""
                SELECT
                    COUNT(*) as count,
                    AVG({col}) as mean,
                    STDDEV({col}) as std,
                    MIN({col}) as min,
                    MAX({col}) as max,
                    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY {col}) as q1,
                    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {col}) as median,
                    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY {col}) as q3
                FROM {table_name}
                WHERE {col} IS NOT NULL
                """
            )
            if stats and stats[0]:
                statistics[col] = {
                    'count': int(stats[0][0]),
                    'mean': float(stats[0][1]) if stats[0][1] else None,
                    'std': float(stats[0][2]) if stats[0][2] else None,
                    'min': float(stats[0][3]) if stats[0][3] else None,
                    'max': float(stats[0][4]) if stats[0][4] else None,
                    'q1': float(stats[0][5]) if stats[0][5] else None,
                    'median': float(stats[0][6]) if stats[0][6] else None,
                    'q3': float(stats[0][7]) if stats[0][7] else None,
                }

        return {
            'table_name': table_name,
            'numeric_columns': numeric_columns,
            'statistics': statistics,
        }

    def _get_feature_count(self, table_name: str) -> int:
        """Get the number of features (columns) in a table."""
        columns = self.db_service.get_table_columns(table_name)
        return len(columns)

    def _get_row_count(self, table_name: str) -> int:
        """Get row count from a table."""
        result = self.db_service.execute_query(f"SELECT COUNT(*) FROM {table_name}")
        return result[0][0] if result else 0

    def export_features_to_csv(
        self,
        table_name: str,
        output_path: str,
        limit: Optional[int] = None
    ) -> str:
        """Export features from database to CSV file."""
        if not SecurityUtils.is_valid_table_name(table_name):
            raise ValueError(f"Invalid table name: {table_name}")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Get column names
        columns = self.db_service.get_table_columns(table_name)
        column_names = [col['name'] for col in columns]

        # Build query with optional limit
        query = f"SELECT {', '.join(column_names)} FROM {table_name}"
        if limit:
            query += f" LIMIT {limit}"

        # Execute query and fetch all results
        results = self.db_service.execute_query(query)

        # Convert to DataFrame and save
        df = pd.DataFrame(results, columns=column_names)
        df.to_csv(output_path, index=False)

        return str(output_path)


def load_sample_transactions() -> pd.DataFrame:
    """Load sample transaction data for testing."""
    np.random.seed(42)

    n_samples = 10000

    # Generate transaction data
    customer_ids = [f"CUST_{i:05d}" for i in range(1, 101)]
    merchant_ids = [f"MERCH_{i:05d}" for i in range(1, 51)]

    # Generate base data
    transaction_times = pd.date_range(
        start='2024-01-01',
        periods=n_samples,
        freq='5min'
    ) + pd.to_timedelta(np.random.randint(-24, 24, n_samples), unit='h')

    data = {
        'transaction_id': [f"TXN_{i:08d}" for i in range(1, n_samples + 1)],
        'customer_id': np.random.choice(customer_ids, n_samples),
        'merchant_id': np.random.choice(merchant_ids, n_samples),
        'amount': np.random.lognormal(5, 1.5, n_samples),
        'transaction_time': transaction_times,
        'card_number': [f"41111111111111{str(i)[-2:]}" for i in range(1, n_samples + 1)],
        'card_type': np.random.choice(['credit', 'debit'], n_samples),
        'country': np.random.choice(['US', 'UK', 'CA', 'DE', 'FR', 'AU', 'BR', 'IN'], n_samples),
        'device_id': [f"DEV_{hashlib.md5(str(i).encode()).hexdigest()[:8]}" for i in range(n_samples)],
    }

    # Convert to DataFrame first
    df = pd.DataFrame(data)

    # Create some fraud patterns
    fraud_indices = np.random.choice(n_samples, int(n_samples * 0.02), replace=False)
    for idx in fraud_indices:
        # Fraud transactions tend to be higher amounts
        df.loc[idx, 'amount'] *= 3
        # At odd hours
        df.loc[idx, 'transaction_time'] = df.loc[idx, 'transaction_time'] - pd.Timedelta(hours=np.random.randint(6, 18))
        # Foreign countries more often
        if np.random.random() > 0.5:
            df.loc[idx, 'country'] = np.random.choice(['BR', 'IN', 'RU'])

    df['is_fraud'] = [1 if i in fraud_indices else 0 for i in range(n_samples)]

    return df


if __name__ == "__main__":
    # Test the feature engineer
    engineer = FeatureEngineer()

    # Load sample data
    df = load_sample_transactions()
    print(f"Loaded {len(df)} transactions")

    # Create table from DataFrame
    db_service = DatabaseService()
    db_service.create_table_from_df("sample_transactions", df)
    print("Created sample_transactions table")

    # Generate features
    result = engineer.generate_features_from_table(
        source_table="sample_transactions",
        output_table="transaction_features",
        timestamp_column="transaction_time",
        amount_column="amount",
        customer_id_column="customer_id",
        merchant_id_column="merchant_id",
        transaction_id_column="transaction_id"
    )
    print(f"Feature generation result: {result}")

    # Get statistics
    stats = engineer.generate_feature_statistics("transaction_features")
    print(f"Generated {len(stats['numeric_columns'])} numeric features")
