"""Training data generator for SQL cleaning tasks.

Generates 10,000+ distinct, diverse datasets for ML fine-tuning.
Each dataset includes messy real-world data issues and corresponding SQL cleaning pipelines.
"""

import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

from src.config import config

logger = logging.getLogger(__name__)


# =============================================================================
# DATA VARIATIONS - Mix and match for dataset diversity
# =============================================================================

TABLE_NAMES = [
    "transactions", "orders", "customers", "users", "products", "logs",
    "sales", "invoices", "payments", "registrations", "events", "sessions",
    "feedback", "reviews", "appointments", "reservations", "tickets", "cases",
    "leads", "prospects", "accounts", "contacts", "addresses", "phones",
    "emails", "credentials", "tokens", "permissions", "roles", "settings"
]

COLUMN_TEMPLATES = {
    "id": [
        ("id", "INT", "NOT NULL"),
        ("record_id", "BIGINT", "NOT NULL"),
        ("pk", "SERIAL", "NOT NULL"),
        ("uid", "UUID", "PRIMARY KEY"),
    ],
    "name": [
        ("name", "VARCHAR(100)", ""),
        ("full_name", "VARCHAR(150)", ""),
        ("first_name", "VARCHAR(50)", ""),
        ("last_name", "VARCHAR(50)", ""),
        ("company_name", "VARCHAR(100)", ""),
        ("product_name", "VARCHAR(200)", ""),
    ],
    "email": [
        ("email", "VARCHAR(100)", ""),
        ("contact_email", "VARCHAR(100)", ""),
        ("billing_email", "VARCHAR(100)", ""),
    ],
    "phone": [
        ("phone", "VARCHAR(20)", ""),
        ("mobile", "VARCHAR(20)", ""),
        ("fax", "VARCHAR(20)", ""),
        ("support_phone", "VARCHAR(20)", ""),
    ],
    "address": [
        ("address", "VARCHAR(200)", ""),
        ("street_address", "VARCHAR(150)", ""),
        ("billing_address", "VARCHAR(200)", ""),
        ("shipping_address", "VARCHAR(200)", ""),
    ],
    "city": [
        ("city", "VARCHAR(50)", ""),
        ("locality", "VARCHAR(50)", ""),
        ("municipality", "VARCHAR(50)", ""),
    ],
    "state": [
        ("state", "VARCHAR(2)", ""),
        ("province", "VARCHAR(50)", ""),
        ("region", "VARCHAR(50)", ""),
        ("state_code", "CHAR(2)", ""),
    ],
    "zip": [
        ("zip_code", "VARCHAR(10)", ""),
        ("postal_code", "VARCHAR(10)", ""),
        ("postcode", "VARCHAR(10)", ""),
        ("zip", "VARCHAR(5)", ""),
    ],
    "date": [
        ("date", "DATE", ""),
        ("created_at", "TIMESTAMP", ""),
        ("updated_at", "TIMESTAMP", ""),
        ("started_at", "TIMESTAMP", ""),
        ("ended_at", "TIMESTAMP", ""),
        ("order_date", "DATE", ""),
        ("purchase_date", "DATE", ""),
        ("signup_date", "DATE", ""),
        ("last_login", "TIMESTAMP", ""),
    ],
    "numeric": [
        ("amount", "DECIMAL(10,2)", ""),
        ("price", "DECIMAL(12,2)", ""),
        ("cost", "DECIMAL(10,2)", ""),
        ("total", "DECIMAL(12,2)", ""),
        ("quantity", "INT", ""),
        ("count", "INT", ""),
        ("rating", "INT", ""),
        ("score", "INT", ""),
        ("duration", "INT", ""),
        ("fee", "DECIMAL(10,2)", ""),
    ],
    "status": [
        ("status", "VARCHAR(20)", ""),
        ("state", "VARCHAR(20)", ""),
        ("condition", "VARCHAR(20)", ""),
        ("payment_status", "VARCHAR(20)", ""),
        ("order_status", "VARCHAR(20)", ""),
        ("account_status", "VARCHAR(20)", ""),
    ],
    "boolean": [
        ("is_active", "BOOLEAN", ""),
        ("is_enabled", "BOOLEAN", ""),
        ("is_paid", "BOOLEAN", ""),
        ("is_verified", "BOOLEAN", ""),
        ("completed", "BOOLEAN", ""),
        ("processed", "BOOLEAN", ""),
        ("is_deleted", "BOOLEAN", "DEFAULT false"),
    ],
    "text": [
        ("description", "TEXT", ""),
        ("notes", "TEXT", ""),
        ("comments", "TEXT", ""),
        ("details", "TEXT", ""),
        ("message", "TEXT", ""),
        ("body", "TEXT", ""),
    ],
    "category": [
        ("category", "VARCHAR(50)", ""),
        ("type", "VARCHAR(50)", ""),
        ("group", "VARCHAR(50)", ""),
        ("department", "VARCHAR(50)", ""),
        ("class", "VARCHAR(50)", ""),
    ],
    "currency": [
        ("currency", "VARCHAR(3)", ""),
        ("currency_code", "CHAR(3)", ""),
    ],
    "country": [
        ("country", "VARCHAR(50)", ""),
        ("country_code", "CHAR(2)", ""),
    ],
    "boolean_flags": [
        ("flag", "BOOLEAN", ""),
        ("is_flagged", "BOOLEAN", ""),
        ("needs_review", "BOOLEAN", ""),
    ],
    "url": [
        ("url", "VARCHAR(500)", ""),
        ("website", "VARCHAR(500)", ""),
        ("redirect_url", "VARCHAR(500)", ""),
    ],
    "ip": [
        ("ip_address", "VARCHAR(45)", ""),
        ("client_ip", "VARCHAR(45)", ""),
        ("remote_addr", "VARCHAR(45)", ""),
    ],
    "user_ref": [
        ("user_id", "INT", ""),
        ("customer_id", "INT", ""),
        ("merchant_id", "INT", ""),
        ("vendor_id", "INT", ""),
        ("supplier_id", "INT", ""),
        ("owner_id", "INT", ""),
        ("created_by", "INT", ""),
        ("updated_by", "INT", ""),
    ],
    "timestamp": [
        ("timestamp", "TIMESTAMP", ""),
        ("created", "TIMESTAMP", ""),
        ("modified", "TIMESTAMP", ""),
        ("logged_at", "TIMESTAMP", ""),
        ("occurred_at", "TIMESTAMP", ""),
    ],
    "code": [
        ("code", "VARCHAR(50)", ""),
        ("sku", "VARCHAR(50)", ""),
        ("product_code", "VARCHAR(50)", ""),
        ("order_code", "VARCHAR(50)", ""),
        ("transaction_code", "VARCHAR(50)", ""),
        ("reference", "VARCHAR(50)", ""),
    ],
    "percent": [
        ("discount", "DECIMAL(5,2)", ""),
        ("tax_rate", "DECIMAL(5,2)", ""),
        ("commission", "DECIMAL(5,2)", ""),
        ("completion_rate", "DECIMAL(5,2)", ""),
    ],
    "product_ref": [
        ("product_id", "INT", ""),
        ("item_id", "INT", ""),
        ("sku_id", "INT", ""),
    ],
    "region": [
        ("region", "VARCHAR(50)", ""),
        ("area", "VARCHAR(50)", ""),
        ("territory", "VARCHAR(50)", ""),
    ],
    "salesperson": [
        ("salesperson", "VARCHAR(100)", ""),
        ("agent", "VARCHAR(100)", ""),
        ("representative", "VARCHAR(100)", ""),
    ],
    "gender": [
        ("gender", "VARCHAR(10)", ""),
        ("sex", "VARCHAR(10)", ""),
    ],
    "age": [
        ("age", "INT", ""),
        ("dob", "DATE", ""),
    ],
    "weight": [
        ("weight", "DECIMAL(6,2)", ""),
        ("mass", "DECIMAL(6,2)", ""),
    ],
    "height": [
        ("height", "DECIMAL(5,2)", ""),
        ("length", "DECIMAL(5,2)", ""),
    ],
}


class TrainingDataGenerator:
    """Generates training data for SQL data cleaning tasks."""

    def __init__(self, seed: int = 42):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.output_dir = config.TRAINING_DATA_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        random.seed(seed)

    def generate_all_datasets(self, num_datasets: int = 10000) -> List[Dict[str, Any]]:
        """
        Generate the specified number of distinct training datasets.

        Args:
            num_datasets: Number of datasets to generate (default 10000)

        Returns:
            List of training dataset dictionaries
        """
        datasets = []

        self.logger.info(f"Generating {num_datasets} distinct training datasets...")

        for i in range(num_datasets):
            dataset = self._generate_unique_dataset(i)
            datasets.append(dataset)

            if (i + 1) % 1000 == 0:
                self.logger.info(f"Generated {i + 1}/{num_datasets} datasets")

        self.logger.info(f"Successfully generated {len(datasets)} datasets")
        return datasets

    def _generate_unique_dataset(self, dataset_id: int) -> Dict[str, Any]:
        """
        Generate a single unique training dataset with diverse schema and issues.

        Args:
            dataset_id: Unique identifier for the dataset

        Returns:
            Dictionary with input (schema + problem) and output (SQL pipeline)
        """
        # Select a unique combination of column categories
        categories = random.sample(
            list(COLUMN_TEMPLATES.keys()),
            k=random.randint(5, 8)
        )

        columns = []
        for cat in categories:
            cols = COLUMN_TEMPLATES[cat]
            # Select random column from category
            col = random.choice(cols)
            # Add slight variation to column name
            col_name = col[0]
            if random.random() > 0.7:
                col_name = f"{col_name}_{random.randint(1, 99)}"
            col = (col_name, col[1], col[2])
            columns.append(col)

        # Generate data issues based on column types
        data_issues = self._generate_data_issues(columns)
        cleaning_tasks = self._generate_cleaning_tasks(columns, data_issues)
        sql_operations = self._generate_sql_operations(columns, cleaning_tasks)

        # Generate input description
        input_text = self._format_input_text(dataset_id, columns, data_issues, cleaning_tasks)

        # Generate output SQL
        output_sql = self._generate_sql_pipeline(dataset_id, columns, sql_operations)

        return {
            "id": dataset_id,
            "input": input_text,
            "output": output_sql,
            "columns": columns,
            "data_issues": data_issues,
            "cleaning_tasks": cleaning_tasks,
        }

    def _generate_data_issues(self, columns: List[Tuple]) -> List[str]:
        """Generate realistic data issues based on column types."""
        issues = []

        issue_templates = [
            ("id", "Duplicate or NULL IDs found"),
            ("name", "Inconsistent name casing (UPPER, lower, Title)"),
            ("email", "Invalid email formats or NULL values"),
            ("phone", "Multiple phone number formats"),
            ("address", "Missing or incomplete address fields"),
            ("city", "Inconsistent city naming"),
            ("state", "Missing state codes or invalid abbreviations"),
            ("zip", "Invalid postal codes or missing values"),
            ("date", "Mixed date formats or invalid dates"),
            ("numeric", "Negative values where positive expected"),
            ("status", "Inconsistent status values"),
            ("boolean", "Mixed boolean formats (true/false, yes/no, 1/0)"),
            ("text", "NULL or empty description fields"),
            ("category", "Inconsistent category naming"),
            ("currency", "Invalid currency codes"),
            ("country", "Missing country information"),
            ("code", "Invalid code formats"),
            ("percent", "Percentages outside 0-100 range"),
        ]

        for col in columns:
            col_name = col[0].lower()
            col_type = col[1].lower()

            for issue_col, issue_desc in issue_templates:
                if issue_col in col_name:
                    issues.append(issue_desc)
                    break

        # Add general issues
        if len(columns) >= 4:
            issues.append("Duplicate records present")
            issues.append("NULL values scattered across columns")

        # Ensure we have enough issues
        required_issues = [
            "NULL values scattered across columns",
            "Inconsistent data formats",
        ]

        for issue in required_issues:
            if issue not in issues:
                issues.append(issue)

        return list(set(issues))

    def _generate_cleaning_tasks(self, columns: List[Tuple], data_issues: List[str]) -> List[str]:
        """Generate cleaning tasks based on detected issues."""
        tasks = []

        task_mapping = {
            "Duplicate or NULL IDs": "Remove duplicates, fill NULL IDs with generated values",
            "Inconsistent name casing": "Standardize names to title case",
            "Invalid email formats": "Validate emails, fill invalid with placeholder",
            "Multiple phone number formats": "Standardize phone format to (XXX) XXX-XXXX",
            "Missing or incomplete address": "Fill missing address parts with 'N/A'",
            "Inconsistent city naming": "Standardize city names to consistent format",
            "Missing state codes": "Fill missing states with 'NA' or valid codes",
            "Invalid postal codes": "Validate zip codes, fill invalid with '00000'",
            "Mixed date formats": "Convert all dates to ISO format (YYYY-MM-DD)",
            "Negative values": "Filter or convert negative values to zero",
            "Inconsistent status values": "Standardize status values to lowercase",
            "Mixed boolean formats": "Normalize all boolean values to true/false",
            "NULL or empty description": "Fill empty text fields with 'N/A'",
            "Inconsistent category naming": "Standardize categories to lowercase",
            "Invalid currency codes": "Validate currency codes, default to USD",
            "Missing country": "Fill missing country with 'Unknown'",
            "Invalid code formats": "Validate and standardize code formats",
            "Percentages outside range": "Cap percentage values between 0 and 100",
            "Duplicate records": "Remove duplicate rows, keeping first occurrence",
            "NULL values scattered": "Fill NULLs with appropriate defaults",
            "Inconsistent data formats": "Standardize all data formats consistently",
        }

        for issue in data_issues:
            for key, task in task_mapping.items():
                if key.lower() in issue.lower():
                    tasks.append(task)
                    break

        # Ensure minimum cleaning tasks
        required_tasks = [
            "Fill NULL values with appropriate defaults",
            "Standardize text formatting",
        ]

        for task in required_tasks:
            if task not in tasks:
                tasks.append(task)

        return list(set(tasks))

    def _generate_sql_operations(self, columns: List[Tuple], cleaning_tasks: List[str]) -> List[str]:
        """Generate SQL operation patterns for cleaning."""
        operations = []

        # Common SQL patterns with variety for ML training
        coalesce_patterns = [
            # ID patterns - more variety
            ("id", "COALESCE(id, nextval('seq_id'))"),
            ("record_id", "COALESCE(record_id, nextval('seq_record'))"),
            ("pk", "COALESCE(pk, gen_random_uuid())"),
            ("uid", "COALESCE(uid, gen_random_uuid())"),
            ("user_id", "COALESCE(user_id, 0)"),
            ("customer_id", "COALESCE(customer_id, 0)"),
            ("merchant_id", "COALESCE(merchant_id, 0)"),
            ("vendor_id", "COALESCE(vendor_id, 0)"),
            ("supplier_id", "COALESCE(supplier_id, 0)"),
            ("owner_id", "COALESCE(owner_id, 0)"),
            ("created_by", "COALESCE(created_by, 0)"),
            ("updated_by", "COALESCE(updated_by, 0)"),
            ("product_id", "COALESCE(product_id, 0)"),
            ("item_id", "COALESCE(item_id, 0)"),
            ("sku_id", "COALESCE(sku_id, 0)"),
            # Name patterns - more variety
            ("name", "INITCAP(TRIM(name))"),
            ("full_name", "LOWER(REGEXP_REPLACE(full_name, '\\s+', ' ', 'g'))"),
            ("first_name", "INITCAP(TRIM(first_name))"),
            ("last_name", "INITCAP(TRIM(last_name))"),
            ("company_name", "UPPER(TRIM(company_name))"),
            ("product_name", "INITCAP(TRIM(product_name))"),
            ("billing_email", "LOWER(TRIM(billing_email))"),
            # Email patterns - more variety
            ("email", "LOWER(TRIM(email))"),
            ("contact_email", "COALESCE(NULLIF(TRIM(contact_email), ''), 'no-email@example.com')"),
            # Phone patterns - more variety
            ("phone", "REGEXP_REPLACE(phone, '[^0-9]', '')"),
            ("mobile", "REGEXP_REPLACE(mobile, '[^0-9]', '')"),
            ("fax", "REGEXP_REPLACE(fax, '[^0-9]', '')"),
            ("support_phone", "REGEXP_REPLACE(support_phone, '[^0-9]', '')"),
            # Address patterns - more variety
            ("address", "TRIM(address)"),
            ("street_address", "TRIM(street_address)"),
            ("billing_address", "TRIM(billing_address)"),
            ("shipping_address", "TRIM(shipping_address)"),
            # City patterns - more variety
            ("city", "INITCAP(TRIM(city))"),
            ("locality", "INITCAP(TRIM(locality))"),
            ("municipality", "INITCAP(TRIM(municipality))"),
            # State patterns - more variety
            ("state", "COALESCE(NULLIF(UPPER(TRIM(state)), ''), 'NA')"),
            ("province", "INITCAP(TRIM(province))"),
            ("region", "INITCAP(TRIM(region))"),
            ("state_code", "COALESCE(NULLIF(state_code, ''), 'NA')"),
            # Zip patterns - more variety
            ("zip_code", "COALESCE(zip_code, '00000')"),
            ("postal_code", "COALESCE(postal_code, '00000')"),
            ("postcode", "COALESCE(postcode, '00000')"),
            ("zip", "COALESCE(zip, '00000')"),
            # Date patterns - more variety
            ("date", "COALESCE(CAST(date AS DATE), CURRENT_DATE)"),
            ("created_at", "COALESCE(created_at, CURRENT_TIMESTAMP)"),
            ("updated_at", "COALESCE(updated_at, CURRENT_TIMESTAMP)"),
            ("started_at", "COALESCE(CAST(started_at AS TIMESTAMP), CURRENT_TIMESTAMP)"),
            ("ended_at", "COALESCE(CAST(ended_at AS TIMESTAMP), CURRENT_TIMESTAMP)"),
            ("order_date", "COALESCE(CAST(order_date AS DATE), CURRENT_DATE)"),
            ("purchase_date", "COALESCE(CAST(purchase_date AS DATE), CURRENT_DATE)"),
            ("signup_date", "COALESCE(CAST(signup_date AS DATE), CURRENT_DATE)"),
            ("last_login", "COALESCE(last_login, CURRENT_TIMESTAMP)"),
            ("timestamp", "COALESCE(timestamp, CURRENT_TIMESTAMP)"),
            ("created", "COALESCE(created, CURRENT_TIMESTAMP)"),
            ("modified", "COALESCE(modified, CURRENT_TIMESTAMP)"),
            ("logged_at", "COALESCE(CAST(logged_at AS TIMESTAMP), CURRENT_TIMESTAMP)"),
            ("occurred_at", "COALESCE(CAST(occurred_at AS TIMESTAMP), CURRENT_TIMESTAMP)"),
            # Numeric patterns - more variety
            ("amount", "COALESCE(amount, 0)"),
            ("price", "CASE WHEN price < 0 THEN 0 ELSE price END"),
            ("cost", "COALESCE(cost, 0)"),
            ("total", "COALESCE(total, 0)"),
            ("quantity", "CASE WHEN quantity < 0 THEN 0 ELSE quantity END"),
            ("count", "COALESCE(count, 0)"),
            ("rating", "CASE WHEN rating < 1 THEN 1 WHEN rating > 5 THEN 5 ELSE rating END"),
            ("score", "CASE WHEN score < 0 THEN 0 ELSE score END"),
            ("duration", "CASE WHEN duration < 0 THEN 0 ELSE duration END"),
            ("fee", "COALESCE(fee, 0)"),
            ("discount", "CASE WHEN discount < 0 THEN 0 WHEN discount > 100 THEN 100 ELSE discount END"),
            ("tax_rate", "CASE WHEN tax_rate < 0 THEN 0 ELSE tax_rate END"),
            ("commission", "COALESCE(commission, 0)"),
            ("completion_rate", "CASE WHEN completion_rate < 0 THEN 0 ELSE completion_rate END"),
            # Status patterns - more variety
            ("status", "LOWER(TRIM(status))"),
            ("state", "LOWER(TRIM(state))"),
            ("condition", "INITCAP(TRIM(condition))"),
            ("payment_status", "UPPER(TRIM(payment_status))"),
            ("order_status", "INITCAP(TRIM(order_status))"),
            ("account_status", "LOWER(TRIM(account_status))"),
            # Boolean patterns - more variety
            ("is_active", "CASE WHEN LOWER(is_active) IN ('true','yes','1') THEN true ELSE false END"),
            ("is_enabled", "CASE WHEN LOWER(is_enabled) IN ('true','yes','1') THEN true ELSE false END"),
            ("is_paid", "CASE WHEN LOWER(is_paid) IN ('true','yes','1') THEN true ELSE false END"),
            ("is_verified", "CASE WHEN LOWER(is_verified) IN ('true','yes','1') THEN true ELSE false END"),
            ("completed", "CASE WHEN LOWER(completed) IN ('true','yes','1') THEN true ELSE false END"),
            ("processed", "CASE WHEN LOWER(processed) IN ('true','yes','1') THEN true ELSE false END"),
            ("is_deleted", "CASE WHEN LOWER(is_deleted) IN ('true','yes','1') THEN true ELSE false END"),
            ("flag", "CASE WHEN LOWER(flag) IN ('true','yes','1') THEN true ELSE false END"),
            ("is_flagged", "CASE WHEN LOWER(is_flagged) IN ('true','yes','1') THEN true ELSE false END"),
            ("needs_review", "CASE WHEN LOWER(needs_review) IN ('true','yes','1') THEN true ELSE false END"),
            # Text patterns - more variety
            ("description", "COALESCE(NULLIF(TRIM(description), ''), 'N/A')"),
            ("notes", "COALESCE(NULLIF(TRIM(notes), ''), 'No notes')"),
            ("comments", "TRIM(comments)"),
            ("details", "COALESCE(NULLIF(TRIM(details), ''), 'N/A')"),
            ("message", "COALESCE(NULLIF(TRIM(message), ''), 'No message')"),
            ("body", "TRIM(body)"),
            ("feedback", "COALESCE(NULLIF(TRIM(feedback), ''), 'No feedback')"),
            # Category patterns - more variety
            ("category", "LOWER(TRIM(category))"),
            ("type", "INITCAP(TRIM(type))"),
            ("group", "LOWER(TRIM(group))"),
            ("department", "INITCAP(TRIM(department))"),
            ("class", "UPPER(TRIM(class))"),
            # Currency patterns - more variety
            ("currency", "COALESCE(NULLIF(currency, ''), 'USD')"),
            ("currency_code", "COALESCE(NULLIF(UPPER(currency_code), ''), 'USD')"),
            # Country patterns - more variety
            ("country", "INITCAP(TRIM(country))"),
            ("country_code", "COALESCE(NULLIF(UPPER(country_code), ''), 'US')"),
            # URL patterns
            ("url", "TRIM(url)"),
            ("website", "TRIM(website)"),
            ("redirect_url", "TRIM(redirect_url)"),
            # IP patterns - more variety
            ("ip_address", "TRIM(ip_address)"),
            ("client_ip", "TRIM(client_ip)"),
            ("remote_addr", "TRIM(remote_addr)"),
            # Timestamp patterns - more variety
            ("timestamp", "COALESCE(timestamp, CURRENT_TIMESTAMP)"),
            # Code patterns - more variety
            ("code", "TRIM(code)"),
            ("sku", "UPPER(TRIM(sku))"),
            ("product_code", "TRIM(product_code)"),
            ("order_code", "TRIM(order_code)"),
            ("transaction_code", "TRIM(transaction_code)"),
            ("reference", "TRIM(reference)"),
            # Age patterns
            ("age", "CASE WHEN age < 0 OR age > 150 THEN NULL ELSE age END"),
            ("dob", "COALESCE(CAST(dob AS DATE), CURRENT_DATE - INTERVAL '30 years')"),
            # Weight patterns
            ("weight", "CASE WHEN weight < 0 THEN 0 ELSE weight END"),
            ("mass", "CASE WHEN mass < 0 THEN 0 ELSE mass END"),
            # Height patterns
            ("height", "CASE WHEN height < 0 THEN 0 ELSE height END"),
            ("length", "CASE WHEN length < 0 THEN 0 ELSE length END"),
            # Gender patterns
            ("gender", "LOWER(TRIM(gender))"),
            ("sex", "LOWER(TRIM(sex))"),
            # Region patterns
            ("region", "INITCAP(TRIM(region))"),
            ("area", "INITCAP(TRIM(area))"),
            ("territory", "INITCAP(TRIM(territory))"),
            # Salesperson patterns
            ("salesperson", "INITCAP(TRIM(salesperson))"),
            ("agent", "INITCAP(TRIM(agent))"),
            ("representative", "INITCAP(TRIM(representative))"),
        ]

        for col in columns:
            col_name = col[0].lower()

            for pattern_col, sql in coalesce_patterns:
                if pattern_col in col_name:
                    operations.append((col_name, sql))
                    break

        return operations

    def _format_input_text(self, dataset_id: int, columns: List[Tuple],
                          data_issues: List[str], cleaning_tasks: List[str]) -> str:
        """Format the input description for the ML model."""
        col_names = ", ".join([c[0] for c in columns])
        issues_str = "\n".join([f"- {issue}" for issue in data_issues[:5]])
        tasks_str = "\n".join([f"{i+1}. {task}" for i, task in enumerate(cleaning_tasks[:6])])

        input_text = f"""Dataset: Messy Data Record
Dataset ID: {dataset_id}
Columns: {col_names}

Issues detected:
{issues_str}

Clean the data to:
{tasks_str}"""
        return input_text

    def _generate_sql_pipeline(self, dataset_id: int, columns: List[Tuple],
                               sql_operations: List[Tuple]) -> str:
        """Generate a complete SQL cleaning pipeline."""
        table_name = f"data_table_{dataset_id}"
        staging_table = f"{table_name}_staging"

        col_list = ", ".join([c[0] for c in columns])
        col_definitions = "\n    ".join([
            f"{col[0]} {col[1]} {col[2]}".strip()
            for col in columns
        ])

        # Build SELECT clause with SQL operations
        select_parts = []
        for col in columns:
            col_name = col[0]
            matched = False
            for pattern_col, sql in sql_operations:
                if pattern_col in col_name.lower():
                    select_parts.append(f"    {sql} AS {col_name}")
                    matched = True
                    break
            if not matched:
                select_parts.append(f"    {col_name}")

        select_clause = ",\n".join(select_parts)

        # Determine WHERE clause
        where_clause = ""
        for _, sql in sql_operations:
            if "CASE WHEN" in sql and ("price" in sql or "quantity" in sql or "rating" in sql):
                where_clause = "\nWHERE price >= 0"
                break

        # Build SQL pipeline
        sql_pipeline = f"""-- Data Cleaning Pipeline
-- Generated for dataset_id: {dataset_id}

-- Step 1: Create staging table with cleaned data
CREATE TEMP TABLE {staging_table} AS
SELECT
{select_clause}
FROM {table_name}{where_clause};

-- Step 2: Remove duplicates
DELETE FROM {staging_table}
WHERE ctid NOT IN (
    SELECT MIN(ctid)
    FROM {staging_table}
    GROUP BY {columns[0][0]}
);

-- Step 3: Insert cleaned data into final table
INSERT INTO {table_name}_cleaned ({col_list})
SELECT {col_list} FROM {staging_table};

-- Step 4: Log cleaning statistics
SELECT
    COUNT(*) AS total_rows,
    {", ".join([f"COUNT({col[0]}) AS {col[0]}_non_null" for col in columns[:3]])}
FROM {staging_table};"""

        return sql_pipeline

    def save_training_data(self, datasets: List[Dict[str, Any]],
                          output_file: str = None) -> Path:
        """
        Save training data to JSONL file.

        Args:
            datasets: List of training datasets
            output_file: Optional output file name

        Returns:
            Path to saved file
        """
        if output_file is None:
            output_file = self.output_dir / "training_data.jsonl"
        else:
            output_file = Path(self.output_dir) / output_file

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            for dataset in datasets:
                entry = {
                    "id": dataset["id"],
                    "input": dataset["input"],
                    "output": dataset["output"],
                    "columns": dataset["columns"],
                    "data_issues": dataset["data_issues"],
                    "cleaning_tasks": dataset["cleaning_tasks"],
                }
                f.write(json.dumps(entry) + '\n')

        self.logger.info(f"Saved {len(datasets)} training examples to {output_file}")
        return output_file


def main():
    """Generate and save training data."""
    generator = TrainingDataGenerator()

    # Generate training data
    datasets = generator.generate_all_datasets(
        num_datasets=config.TRAINING_DATASETS_COUNT
    )

    # Save to file
    output_path = generator.save_training_data(datasets)

    print(f"Generated {len(datasets)} training examples")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
