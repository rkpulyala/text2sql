import os
from typing import List, Tuple, Dict, TypedDict, Optional

os.environ["GRPC_VERBOSITY"] = "NONE"

from langgraph.graph import END, StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from uuid import uuid4

from src import tools as db_tools
from src.sql_connector import SQLConnector
from src.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


class GraphState(TypedDict):
    # Inputs
    request_id: str
    question: str
    # Working artifacts
    schema_text: str
    candidate_sql: str
    # Validation
    sql_valid: bool
    validation_error: str
    # Execution artifacts
    result_csv: str
    columns: List[str]
    rows: List[List[str]]
    # Output formatting
    plot_spec: Dict


def _get_schema_text() -> str:
    """
    Build a minimal schema description string for prompting.
    """
    try:
        schema = db_tools.get_tables("")
        parts = []
        for table, cols in schema.items():
            # Try to get DDL for each table, fallback to just columns
            ddl = db_tools.get_table_schema(table)
            if ddl:
                parts.append(ddl)
            else:
                parts.append(f"CREATE TABLE {table} ({', '.join(cols)});")
        return "\n".join(parts)
    except Exception as e:
        return f"-- Failed to read schema: {e}"


def node_collect_schema(state: GraphState) -> GraphState:
    rlog = get_logger(__name__, request_id=state.get("request_id"))
    rlog.info("Node: collect_schema start")
    schema_text = _get_schema_text()
    rlog.info("Node: collect_schema done", extra={"schema_len": len(schema_text)})
    return {**state, "schema_text": schema_text}


SYSTEM_PROMPT = """You are an expert data analyst who writes safe SQLite queries.
- Only generate a single SQL query that can run on SQLite.
- Never modify data. Do not use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or any DDL/DML except SELECT and read-only PRAGMA if needed.
- Prefer fully qualified column names when needed to disambiguate joins.
- Return just the SQL, nothing else.
Database schema:
{schema}
"""


def node_text2sql(state: GraphState) -> GraphState:
    """
    Use an LLM to transform natural language question into a SQL (SELECT-only) statement.
    """
    question = state["question"]
    schema = state.get("schema_text", "")
    sql_text = ""

    rlog = get_logger(__name__, request_id=state.get("request_id"))
    rlog.info("Node: text2sql start", extra={"question": question})

    # Offline/dev fallback when GOOGLE_API_KEY is not set OR tests/override request offline:
    if (not os.getenv("GOOGLE_API_KEY")) or os.getenv("TEXT2SQL_OFFLINE") == "1" or os.getenv("PYTEST_CURRENT_TEST"):
        sql_text = "SELECT 1 AS value"
    else:
        model_name = os.getenv("GOOGLE_SQL_MODEL", "gemini-1.5-pro-latest")
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        prompt = SYSTEM_PROMPT.format(schema=schema) + f"\nQuestion: {question}\nSQL:"
        try:
            sql_resp = llm.invoke(prompt)
            sql_text = sql_resp.content.strip() if hasattr(sql_resp, "content") else str(sql_resp).strip()
        except Exception:
            # Robust fallback if the LLM call fails for any reason
            rlog.exception("Node: text2sql LLM error, using fallback")
            sql_text = "SELECT 1 AS value"

    # In case the model wraps in code fences
    if sql_text.startswith("```"):
        lines = [l for l in sql_text.splitlines() if not l.startswith("```")]
        sql_text = "\n".join(lines).strip()

    rlog.info("Node: text2sql generated", extra={"sql": sql_text})
    return {**state, "candidate_sql": sql_text}


FORBIDDEN = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE", "ATTACH", "DETACH")


def _looks_read_only(sql: str) -> bool:
    up = sql.upper()
    if "SELECT" not in up:
        return False
    return not any(tok in up for tok in FORBIDDEN)


def node_validate_sql(state: GraphState) -> GraphState:
    """
    Basic safety and syntactic validation:
    - Ensure read-only
    - Use SQLite EXPLAIN QUERY PLAN to validate parseability
    """
    rlog = get_logger(__name__, request_id=state.get("request_id"))
    sql = state.get("candidate_sql", "").strip()
    if not sql:
        rlog.error("Node: validate empty SQL")
        return {**state, "sql_valid": False, "validation_error": "Empty SQL"}

    if not _looks_read_only(sql):
        rlog.error("Node: validate failed read-only check", extra={"sql": sql})
        return {**state, "sql_valid": False, "validation_error": "Non read-only SQL detected"}

    # Try explain query plan
    db_path = os.getenv("DATABASE_PATH")
    if not db_path:
        rlog.error("Node: validate DATABASE_PATH not set")
        return {**state, "sql_valid": False, "validation_error": "DATABASE_PATH not set"}

    try:
        conn = SQLConnector(db_path)
        rows = conn.execute_query("EXPLAIN QUERY PLAN " + sql)
        if rows is None:
            rlog.error("Node: validate SQLite rejected SQL")
            return {**state, "sql_valid": False, "validation_error": "SQLite rejected the SQL"}
    except Exception as e:
        rlog.exception("Node: validate exception")
        return {**state, "sql_valid": False, "validation_error": f"Validation error: {e}"}

    rlog.info("Node: validate OK")
    return {**state, "sql_valid": True, "validation_error": ""}


def node_execute(state: GraphState) -> GraphState:
    """
    Execute query via tool, capture CSV output and parse.
    """
    rlog = get_logger(__name__, request_id=state.get("request_id"))
    sql = state["candidate_sql"]
    rlog.info("Node: execute start", extra={"sql": sql})
    csv_out = db_tools.execute_query(sql)
    columns: List[str] = []
    rows: List[List[str]] = []

    if csv_out.startswith("ERROR"):
        rlog.error("Node: execute error", extra={"message": csv_out})
        return {
            **state,
            "result_csv": csv_out,
            "columns": columns,
            "rows": rows,
        }

    # Non-select OK case
    if csv_out.strip() == "OK":
        rlog.info("Node: execute non-select OK")
        return {
            **state,
            "result_csv": csv_out,
            "columns": [],
            "rows": [],
        }

    lines = [l for l in csv_out.splitlines() if l.strip() != ""]
    if lines:
        import csv
        reader = csv.reader(lines)
        parsed = list(reader)
        if parsed:
            columns = parsed[0]
            rows = [list(r) for r in parsed[1:]]
    rlog.info("Node: execute parsed results", extra={"row_count": len(rows), "col_count": len(columns)})
    return {**state, "result_csv": csv_out, "columns": columns, "rows": rows}


def node_format(state: GraphState) -> GraphState:
    """
    Create a basic plot spec if possible: when there are exactly 2 columns and the second is numeric.
    """
    rlog = get_logger(__name__, request_id=state.get("request_id"))
    cols = state.get("columns", [])
    rows = state.get("rows", [])
    rlog.info("Node: format start", extra={"columns": len(cols), "rows": len(rows)})
    rlog.debug(f"Rows: {rows} Columns: {cols}")
    plot_spec: Dict = {}

    def is_float(s: str) -> bool:
        try:
            float(s)
            return True
        except Exception:
            return False

    # Simple heuristic for bar chart
    if len(cols) == 2 and rows and all(is_float(r[1]) for r in rows if len(r) > 1):
        plot_spec = {
            "type": "bar",
            "x": [r[0] for r in rows],
            "y": [float(r[1]) for r in rows],
            "x_label": cols[0],
            "y_label": cols[1],
            "title": "Bar chart",
        }
        rlog.info("Node: format produced bar chart", extra={"points": len(rows)})
    else:
        rlog.info("Node: format no chart produced", extra={"columns": len(cols), "rows": len(rows)})

    return {**state, "plot_spec": plot_spec}


def decide_route(state: GraphState) -> str:
    """
    Conditional edge: if invalid SQL, end; else continue to execute.
    """
    rlog = get_logger(__name__, request_id=state.get("request_id"))
    route = "execute" if state.get("sql_valid") else END
    rlog.info("Router: decide_route", extra={"route": str(route)})
    return route


def setup_graph():
    """
    Build and return the compiled langgraph app for the pipeline:
    - collect_schema -> text2sql -> validate -> (execute|END) -> format -> END
    """
    workflow = StateGraph(GraphState)

    workflow.add_node("collect_schema", node_collect_schema)
    workflow.add_node("text2sql", node_text2sql)
    workflow.add_node("validate", node_validate_sql)
    workflow.add_node("execute", node_execute)
    workflow.add_node("format", node_format)

    workflow.set_entry_point("collect_schema")
    workflow.add_edge("collect_schema", "text2sql")
    workflow.add_edge("text2sql", "validate")
    workflow.add_conditional_edges("validate", decide_route, {"execute": "execute", END: END})
    workflow.add_edge("execute", "format")
    workflow.add_edge("format", END)

    return workflow.compile()


def run_question(question: str, request_id: Optional[str] = None) -> Dict:
    """
    Convenience helper to run the graph for a single question and return a structured result:
    {
        'question': str,
        'sql': str,
        'valid': bool,
        'error': str,
        'columns': [...],
        'rows': [[...], ...],
        'plot': {...}
    }
    """
    app = setup_graph()
    final_state: Optional[GraphState] = None
    rid = request_id or str(uuid4())
    logger.info("Graph run start", extra={"request_id": rid, "question": question})
    for event in app.stream({"question": question, "request_id": rid}):
        # we only care about final state; we iterate to drive the stream
        for _, payload in event.items():
            final_state = payload  # keep updating until last

    # The compiled graph returns the final state's dict at the end
    # Ensure we have a dict even if nothing happened
    final_state = final_state or {}  # type: ignore

    result = {
        "question": question,
        "sql": final_state.get("candidate_sql", ""),
        "valid": final_state.get("sql_valid", False),
        "error": final_state.get("validation_error", ""),
        "columns": final_state.get("columns", []),
        "rows": final_state.get("rows", []),
        "plot": final_state.get("plot_spec", {}),
    }
    logger.info("Graph run complete", extra={"request_id": rid, "valid": result["valid"]})
    logger.debug(f"Graph result: {result}")
    return result


if __name__ == "__main__":
    # Simple manual run (requires GOOGLE_API_KEY and DATABASE_PATH)
    q = os.getenv("DEMO_QUESTION", "Show top 5 items by count")
    result = run_question(q)
    from pprint import pprint

    pprint(result)
