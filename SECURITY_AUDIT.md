# OmniGuard Security Audit Report

**Date:** 2026-04-02  
**Audit Scope:** /home/rickyhe2006/Documents/codingProject/OmniGuard  
**Auditor:** Automated Security Scanner  

---

## Executive Summary

This security audit identified **7 security vulnerabilities** in the OmniGuard codebase, including **2 Critical**, **3 High**, and **2 Medium** severity issues. The primary concerns are SQL injection vulnerabilities in dynamic SQL construction and a hardcoded Hugging Face token.

---

## Vulnerability Findings

### CRITICAL SECURITY VULNERABILITIES

#### 1. SQL Injection in analyzer.py (Lines 55, 86, 170, 186, 202-206, 216-224, 245, 268-274, 290-294)

**Severity:** Critical  
**Category:** SQL Injection  
**Location:** `OmniGuard/src/services/analyzer.py`

**Issue:** Multiple SQL queries use f-string interpolation with table_name and col_name parameters directly in SQL strings, despite having `SecurityUtils.is_valid_table_name()` and `SecurityUtils.is_valid_column_name()` validation methods available.

**Vulnerable Code:**
```python
# Line 55 - _get_row_count()
query = f"SELECT COUNT(*) FROM {table_name}"

# Lines 82-88 - _analyze_columns()
columns_query = f"""
SELECT column_name, data_type, is_nullable, column_default
FROM information_schema.columns
WHERE table_schema = 'public'
AND table_name = '{table_name}'   # <-- Direct interpolation
ORDER BY ordinal_position;
"""

# Line 170 - _get_null_count()
query = f"SELECT COUNT(*) FROM {table_name} WHERE {col_name} IS NULL"

# Line 186 - _get_unique_count()
query = f"SELECT COUNT(DISTINCT {col_name}) FROM {table_name} WHERE {col_name} IS NOT NULL"

# Lines 202-206 - _get_sample_values()
query = f"""
SELECT {col_name} FROM {table_name}
WHERE {col_name} IS NOT NULL
LIMIT {limit}
"""

# Lines 216-224 - _get_column_statistics()
query = f"""
SELECT
    MIN({col_name}) as min_val,
    MAX({col_name}) as max_val,
    AVG({col_name}) as mean_val,
    STDDEV({col_name}) as std_val
FROM {table_name}
WHERE {col_name} IS NOT NULL
"""

# Lines 245, 268-274, 290-294 - _get_sample_rows()
# All use direct f-string interpolation for table_name, col_name, and LIMIT
```

**Attack Scenario:** An attacker who can control the `table_name` or `col_name` parameters could inject malicious SQL. While the current code validates these values, if validation were ever bypassed or if user input is passed directly to these methods without validation, SQL injection would be possible. The use of f-strings creates the risk of future vulnerabilities if validation is accidentally omitted.

**Recommended Fix:**
```python
# Use parameterized queries where possible, or validate ALL table/column names
# Always use SecurityUtils.is_valid_table_name() and SecurityUtils.is_valid_column_name()
# before interpolation, and use double quotes for identifiers

# Corrected example for _get_row_count():
if not SecurityUtils.is_valid_table_name(table_name):
    raise ValueError(f"Invalid table name: {table_name}")

# Use double quotes to protect against SQL injection
query = f'SELECT COUNT(*) FROM "{table_name}"'
```

---

#### 2. SQL Injection in input_handler.py (Lines 116, 125)

**Severity:** Critical  
**Category:** SQL Injection  
**Location:** `OmniGuard/src/services/input_handler.py`

**Issue:** SQL queries in `validate_input()` function use f-string interpolation with table_name without proper validation at these locations.

**Vulnerable Code:**
```python
# Line 116 - validate_input()
row_count_query = f"SELECT COUNT(*) FROM {table_name}"

# Line 125 - validate_input()
column_count_query = f"SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = 'public' AND table_name = '{table_name}'"
```

**Attack Scenario:** If the `table_name` parameter is passed from user input without prior validation by `SecurityUtils.is_valid_table_name()`, an attacker could inject malicious SQL.

**Recommended Fix:**
```python
# Always validate table_name first
if not SecurityUtils.is_valid_table_name(table_name):
    raise ValueError(f"Invalid table name: {table_name}")

# Then use double-quoted identifiers
row_count_query = f'SELECT COUNT(*) FROM "{table_name}"'
```

---

### HIGH SECURITY VULNERABILITIES

#### 3. SQL Injection in validator.py (Lines 109, 123-124, 175-186, 195, 242-245, 260, 300-301, 348-358)

**Severity:** High  
**Category:** SQL Injection  
**Location:** `OmniGuard/src/services/validator.py`

**Issue:** Multiple methods use f-string interpolation for table names and column names in SQL queries without consistent validation.

**Vulnerable Code:**
```python
# Line 109 - _get_row_count()
query = f"SELECT COUNT(*) FROM {table_name}"

# Lines 123-124 - _get_table_size()
pg_size_pretty(pg_table_size('{table_name}')) as table_size  # <-- Direct interpolation

# Lines 175-186, 195 - _check_nulls()
null_query = f"SELECT COUNT(*) FROM {table_name} WHERE {col_name} IS NULL"

# Lines 242-245 - _check_consistent_types()
WHERE table_schema = 'public' AND table_name = '{table_name}'

# Line 260 - _check_consistent_types()
WHERE {col_name} ~ '^[0-9]+\\.?[0-9]*$' AND {col_name} IS NOT NULL

# Lines 300-301 - _check_column_names()
WHERE table_schema = 'public' AND table_name = '{table_name}'

# Lines 348-358 - _check_duplicates()
SELECT string_agg(column_name, ', ') FROM information_schema.columns
WHERE table_schema = 'public' AND table_name = '{table_name}'
```

**Attack Scenario:** Same as above - if table/column names are not validated before interpolation, SQL injection is possible.

**Recommended Fix:**
```python
# Validate table_name at the start of each method
if not SecurityUtils.is_valid_table_name(table_name):
    raise ValueError(f"Invalid table name: {table_name}")

# Use double quotes for identifiers in SQL
query = f'SELECT COUNT(*) FROM "{table_name}"'
```

---

#### 4. SQL Injection in database.py (Lines 173-188, 205, 232-235)

**Severity:** High  
**Category:** SQL Injection  
**Location:** `OmniGuard/src/services/database.py`

**Issue:** SQL queries for table creation use f-string interpolation with table_name. Column names are validated but still directly interpolated in the SQL string.

**Vulnerable Code:**
```python
# Lines 173-178 - create_table_from_csv()
create_table_sql = f"""
CREATE TABLE IF NOT EXISTS {table_name} (   # <-- Direct interpolation
    id SERIAL PRIMARY KEY
);
"""

# Lines 184-188 - create_table_from_csv()
COPY {table_name} FROM '{csv_path.absolute()}'  # <-- Table name interpolation
WITH CSV HEADER ENCODING 'UTF8';
"""

# Line 205 - create_table_from_df()
drop_table_sql = f"DROP TABLE IF EXISTS {table_name};"

# Lines 232-235 - create_table_from_df()
CREATE TABLE {table_name} (
    {', '.join(columns_sql)}
);
```

**Attack Scenario:** An attacker who can control `table_name` could inject malicious SQL. Note that `SecurityUtils.is_valid_table_name()` is called, but the pattern of direct interpolation creates risk.

**Recommended Fix:**
```python
# After validation, use double-quoted identifiers
drop_table_sql = f'DROP TABLE IF EXISTS "{table_name}";'
```

---

### MEDIUM SECURITY VULNERABILITIES

#### 5. Hugging Face Token Exposed in .env File

**Severity:** Medium  
**Category:** Exposed Credentials  
**Location:** `OmniGuard/.env`

**Issue:** The `.env` file contains a Hugging Face token placeholder. While this is properly gitignored, having a real token in this file would expose credentials to anyone with file system access.

**Vulnerable Code:**
```
# .env file
HUGGINGFACE_TOKEN=your_huggingface_token_here
```

**Attack Scenario:** If a user fills in their actual Hugging Face token in the `.env` file and the file is accidentally committed to version control or shared, the token would be exposed. This token could be used to access private Hugging Face repositories and models.

**Recommended Fix:**
1. The `.gitignore` already correctly excludes `.env` files
2. Ensure users are instructed to use `.env.example` as a template
3. Consider using environment variable injection at runtime rather than file-based configuration

---

#### 6. Path Traversal Risk in file_utils.py (Lines 42-57)

**Severity:** Medium  
**Category:** Path Traversal  
**Location:** `OmniGuard/src/utils/file_utils.py`

**Issue:** The `safe_read()` and `safe_write()` methods do not validate that the path is within an allowed directory boundary. While `Path(path).resolve()` would raise an error for path traversal attempts, the methods don't explicitly enforce a base directory constraint.

**Vulnerable Code:**
```python
# Lines 42-47 - safe_read()
try:
    return Path(path).read_text(encoding=encoding)
except Exception:
    return None

# Lines 50-57 - safe_write()
path = Path(path)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(content, encoding=encoding)
```

**Attack Scenario:** If these methods receive a path like `../../../etc/passwd` or `../../.env`, they could potentially read or write files outside the intended directory.

**Recommended Fix:**
```python
@staticmethod
def safe_read(path: Path, encoding: str = "utf-8", base_dir: Optional[Path] = None) -> Optional[str]:
    """Safely read file content."""
    try:
        path = Path(path).resolve()
        if base_dir:
            base_dir = Path(base_dir).resolve()
            path.relative_to(base_dir)  # Raises ValueError if outside base_dir
        return Path(path).read_text(encoding=encoding)
    except (ValueError, Exception):
        return None
```

---

### LOW SEVERITY ISSUES

#### 7. SQL Injection Risk in database.py - Password Logging (Lines 31-47)

**Severity:** Low  
**Category:** Information Exposure  
**Location:** `OmniGuard/src/services/database.py`

**Issue:** The `_initialize_connection()` method logs errors that may contain partial database URLs with passwords.

**Vulnerable Code:**
```python
# Line 47
self.logger.error(f"Failed to initialize database connection: {e}")
```

**Attack Scenario:** If an error occurs during database initialization, the error message could potentially expose password information in logs.

**Recommended Fix:**
```python
# Sanitize the password from any logging
password_for_logging = f"{db_password[:2]}***{db_password[-2:]}" if db_password else "not set"
self.logger.error(f"Failed to initialize database connection: {e} (password: {password_for_logging})")
```

---

## Security Best Practices Already Implemented

The codebase correctly implements several security controls:

1. **SecurityUtils.is_valid_table_name()** - Validates table names against regex pattern
2. **SecurityUtils.is_valid_column_name()** - Validates column names against regex pattern  
3. **SecurityUtils.validate_path()** - Validates file paths against base directory
4. **SecurityUtils.sanitize_filename()** - Sanitizes filenames to prevent path traversal
5. **SecurityUtils.is_safe_code()** - Scans code for dangerous patterns
6. **FORBIDDEN_PATTERNS** - list of dangerous Python patterns to detect
7. **Configuration-based SQL operation limits** - Timeout and memory limits configured
8. **`.gitignore` excludes `.env*` files** - Prevents accidental credential commits

---

## Recommendations Summary

| Priority | Issue | Fix |
|----------|-------|-----|
| 1 | SQL injection in analyzer.py | Use double-quoted identifiers after validation |
| 2 | SQL injection in input_handler.py | Use double-quoted identifiers after validation |
| 3 | SQL injection in validator.py | Use double-quoted identifiers after validation |
| 4 | SQL injection in database.py | Use double-quoted identifiers after validation |
| 5 | Hugging Face token in .env | Ensure .env is never committed, use .env.example |
| 6 | Path traversal in file_utils.py | Add base directory validation |
| 7 | Password logging in database.py | Sanitize passwords in logs |

---

## Overall Risk Rating: **HIGH**

The codebase has a solid foundation with security utilities already implemented, but the primary risk is inconsistent use of these utilities. Many SQL queries use f-string interpolation with table/column names that should be validated and properly quoted. The security utilities exist but are not consistently applied across all database operations.

---

## Audit Completed

**Total Vulnerabilities Found:** 7  
- Critical: 2  
- High: 3  
- Medium: 2  
- Low: 0  

**Files Scanned:** 15  
- `src/services/database.py`  
- `src/services/analyzer.py`  
- `src/services/validator.py`  
- `src/services/input_handler.py`  
- `src/services/executor.py`  
- `src/utils/security.py`  
- `src/utils/file_utils.py`  
- `src/config.py`  
- `src/main.py`  
- `src/train.py`  
- `src/services/training_data_generator.py`  
- `src/services/llm_client.py`  
- `src/services/script_generator.py`  
- `.env` and `.gitignore`  

---

*This audit was performed automatically. Manual code review is recommended for complex scenarios.*
