import os
from typing import Dict, List, Optional, Tuple
from dotenv import load_dotenv

# Graceful fallback if langchain is not available during tests
try:
    from langchain_core.tools import tool as lc_tool
except Exception:
    def lc_tool(name: Optional[str] = None):
        def decorator(fn):
            return fn
        return decorator

from src.sql_connector import SQLConnector
from src.logging_config import setup_logging, get_logger
setup_logging()
logger = get_logger(__name__)

load_dotenv()

def _get_db_path() -> str:
    db_path = os.getenv("DATABASE_PATH")
    if not db_path:
        raise ValueError("DATABASE_PATH environment variable is not set")
    return db_path

def _get_connector() -> SQLConnector:
    return SQLConnector(_get_db_path())

@lc_tool("get_tables")
def get_tables(_: str = "") -> Dict[str, List[str]]:
    """
    Tool: Return a mapping of table name -> list of column names for the configured SQLite database.
    """
    logger.info("Tool:get_tables called")
    try:
        connector = _get_connector()
        schema = connector.get_tables_from_db()
        logger.info("Tool:get_tables returning", extra={"table_count": len(schema)})
        return schema
    except Exception:
        logger.exception("Tool:get_tables failed")
        raise

@lc_tool("get_table_schema")
def get_table_schema(table_name: str) -> str:
    """
    Tool: Return the CREATE TABLE DDL for the given table name. Empty string if not found.
    """
    logger.info("Tool:get_table_schema called", extra={"table": table_name})
    connector = _get_connector()
    sql = "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;"
    try:
        rows = connector.execute_query(sql, (table_name,))
        ddl = ""
        if rows and len(rows) > 0 and rows[0] and rows[0][0]:
            ddl = str(rows[0][0])
        logger.info("Tool:get_table_schema returning", extra={"has_ddl": bool(ddl)})
        return ddl
    except Exception:
        logger.exception("Tool:get_table_schema failed", extra={"table": table_name})
        raise

@lc_tool("execute_query")
def execute_query(sql: str) -> str:
    """
    Tool: Execute the given SQL query and return results as a simple CSV-like string.
    For SELECT queries: returns header line followed by rows.
    For non-SELECT: returns 'OK' on success, or an error string on failure.
    """
    logger.info("Tool:execute_query called", extra={"sql": sql})
    connector = _get_connector()
    try:
        rows, cols = connector.execute_query_with_description(sql)
        if rows is None and cols is None:
            logger.error("Tool:execute_query failed to execute")
            return "ERROR: Failed to execute query"
        if cols == []:
            # Non-select that committed successfully
            logger.info("Tool:execute_query non-select OK")
            return "OK"
        # Build a CSV-like string
        header = ",".join(cols)
        lines = [header]
        for r in rows:
            # Convert to string and escape commas minimally
            values = [str(v) if v is not None else "" for v in r]
            lines.append(",".join(values))
        out = "\n".join(lines)
        logger.info("Tool:execute_query returning", extra={"col_count": len(cols), "row_count": len(rows)})
        return out
    except Exception:
        logger.exception("Tool:execute_query crashed")
        return "ERROR: Exception during execution"
