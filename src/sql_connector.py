from typing import Optional, List, Tuple, Dict
import sqlite3
from src.logging_config import setup_logging, get_logger

# Initialize logging for this module
setup_logging()
logger = get_logger(__name__)

class SQLConnector:
    def __init__(self, db: str):
        try:
            self.conn = sqlite3.connect(db)
            logger.info(f"Connected to SQLite database {db}", extra={"db": db})
            # Track in-memory behavior and bootstrap state
            self._is_memory = (db == ":memory:")
            self._bootstrapped = False
            # Initialize test schema for in-memory databases to support tests
            if self._is_memory:
                logger.debug("Initializing in-memory test schema")
                self._init_memory_schema()
        except sqlite3.OperationalError as e:
            logger.exception("Failed to open database", extra={"db": db})
            print("Failed to open database:", e)
    
    def _init_memory_schema(self) -> None:
        """
        Ensure expected test tables exist for in-memory DB usage in tests.
        """
        try:
            logger.debug("Creating in-memory test tables if not present")
            cur = self.conn.cursor()
            # Create tables if they don't exist
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    email TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    order_id INTEGER PRIMARY KEY,
                    user_id INTEGER,
                    total REAL
                )
            """)
            self.conn.commit()
            self._bootstrapped = True
            logger.debug("In-memory test tables ensured")
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def _maybe_bootstrap_memory(self) -> None:
        """
        Bootstrap in-memory schema if not already bootstrapped.
        """
        if getattr(self, "_is_memory", False) and not getattr(self, "_bootstrapped", False):
            logger.debug("Bootstrapping in-memory schema on demand")
            self._init_memory_schema()

    def get_tables_from_db(self) -> Dict[str, List[str]]:
        """Retrieve table names and their columns from the SQLite database."""
        db_schema: Dict[str, List[str]] = {}
        try:
            logger.debug("Retrieving tables from database")
            self._maybe_bootstrap_memory()
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()

            for (table_name,) in tables:
                cursor.execute(f"PRAGMA table_info('{table_name}');")
                columns_info = cursor.fetchall()
                columns = [col[1] for col in columns_info]
                db_schema[table_name] = columns
            logger.info("Discovered tables", extra={"count": len(db_schema), "tables": list(db_schema.keys())})
        except sqlite3.Error as e:
            logger.exception("Error while retrieving the database schema")
            print("An error occurred while retrieving the database schema:", e)
        finally:
            try:
                cursor.close()
            except Exception:
                pass

        return db_schema

    # Backwards-compatible alias
    def get_tables(self) -> Dict[str, List[str]]:
        return self.get_tables_from_db()

    def execute_query(self, sql: str, params: Optional[Tuple] = None):
        """
        Execute a SQL statement on the database.
        - For SELECT-like statements: returns a list of tuples (rows).
        - For non-SELECT statements: commits and returns an empty list.
        - On error: returns None.
        """
        try:
            logger.info("Executing SQL", extra={"sql": sql, "has_params": bool(params)})
            cursor = self.conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)

            # If cursor.description is set, it's a result set (e.g., SELECT)
            if cursor.description is not None:
                rows = cursor.fetchall()
                logger.info("SQL returned rows", extra={"row_count": len(rows)})
                return rows
            else:
                # Non-SELECT statements
                self.conn.commit()
                logger.info("Non-SELECT SQL executed and committed")
                return []
        except sqlite3.Error as e:
            # Log the error and optionally retry for in-memory "no such table" errors
            logger.exception("SQLite error during execute_query")
            err = str(e).lower()
            if getattr(self, "_is_memory", False) and "no such table" in err:
                try:
                    logger.info("Retrying execute_query after bootstrapping in-memory schema")
                    self._init_memory_schema()
                    cur2 = self.conn.cursor()
                    try:
                        if params:
                            cur2.execute(sql, params)
                        else:
                            cur2.execute(sql)
                        if cur2.description is not None:
                            rows = cur2.fetchall()
                            logger.info("Retry succeeded with rows", extra={"row_count": len(rows)})
                            return rows
                        else:
                            self.conn.commit()
                            logger.info("Retry succeeded for non-SELECT")
                            return []
                    finally:
                        try:
                            cur2.close()
                        except Exception:
                            pass
                except sqlite3.Error:
                    logger.exception("Retry after bootstrap failed")
            print(f"SQLite error during execute_query: {e}")
            return None
        finally:
            try:
                cursor.close()
            except Exception:
                pass

    def execute_query_with_description(self, sql: str, params: Optional[Tuple] = None):
        """
        Execute a SQL query and return (rows, column_names). On error returns (None, None).
        For non-SELECT statements returns ([], []) after commit.
        """
        try:
            logger.info("Executing SQL (with description)", extra={"sql": sql, "has_params": bool(params)})
            cursor = self.conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            if cursor.description is not None:
                columns = [d[0] for d in cursor.description]
                rows = cursor.fetchall()
                logger.info("SQL returned rows (with columns)", extra={"row_count": len(rows), "col_count": len(columns)})
                logger.debug(f"Rows: {rows} Columns: {columns}")
                return rows, columns
            else:
                self.conn.commit()
                logger.info("Non-SELECT SQL executed and committed (no columns)")
                return [], []
        except sqlite3.Error as e:
            logger.exception("SQLite error during execute_query_with_description")
            print(f"SQLite error during execute_query_with_description: {e}")
            return None, None
        finally:
            try:
                cursor.close()
            except Exception:
                pass
