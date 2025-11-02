import os
from typing import Dict, Any
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from uuid import uuid4

from src.graph import run_question
from src import tools as db_tools
from src.logging_config import setup_logging, get_logger

load_dotenv()
setup_logging()
logger = get_logger(__name__)

st.set_page_config(page_title="Text-to-SQL Dashboard", layout="wide")
st.title("Text-to-SQL over SQLite")

with st.sidebar:
    st.header("Configuration")
    db_path = os.getenv("DATABASE_PATH", "")
    st.text_input("DATABASE_PATH", value=db_path, disabled=True)
    has_key = bool(os.getenv("GOOGLE_API_KEY"))
    st.toggle("LLM Enabled (requires GOOGLE_API_KEY)", value=has_key, disabled=True)
    log_level = os.getenv("LOG_LEVEL", "INFO")
    st.text(f"LOG_LEVEL: {log_level}")
    st.caption("Set GOOGLE_API_KEY in .env to enable real text-to-SQL. Without it, a safe fallback query is used.")

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Ask a question")
    default_q = "How many records are in the users table?"
    question = st.text_area("Natural language question", value=default_q, height=100)
    if st.button("Run"):
        rid = str(uuid4())
        logger.info("Streamlit run start", extra={"request_id": rid, "question": question})
        with st.spinner("Running..."):
            result: Dict[str, Any] = run_question(question, request_id=rid)
        logger.info(
            "Streamlit run complete",
            extra={"request_id": rid, "valid": result.get("valid"), "sql": result.get("sql")}
        )
        st.session_state["last_request_id"] = rid

        st.subheader("Generated SQL")
        st.code(result.get("sql", ""), language="sql")
        st.caption(f"Request ID: {rid}")

        valid = result.get("valid", False)
        error = result.get("error", "")
        if valid:
            st.success("SQL validated")
        else:
            st.error(f"SQL invalid: {error}")

        cols = result.get("columns", [])
        rows = result.get("rows", [])
        if cols and rows:
            st.subheader("Results")
            try:
                df = pd.DataFrame(rows, columns=cols)
                st.dataframe(df, use_container_width=True)
                logger.info(
                    "Displayed results",
                    extra={"request_id": rid, "row_count": len(rows), "column_count": len(cols)}
                )
            except Exception:
                logger.exception("Failed to display results dataframe", extra={"request_id": rid})
                st.text(result.get("result_csv", ""))

        plot = result.get("plot", {})
        if plot and plot.get("type") == "bar":
            st.subheader("Chart")
            x = plot.get("x", [])
            y = plot.get("y", [])
            if x and y:
                chart_df = pd.DataFrame({"x": x, "y": y})
                st.bar_chart(chart_df.set_index("x"))
        elif not valid and error:
            st.info("Fix the query or try a simpler question.")

with col_right:
    st.subheader("Database Schema")
    try:
        schema = db_tools.get_tables("")
        if isinstance(schema, dict) and schema:
            for table, cols in schema.items():
                with st.expander(table, expanded=False):
                    ddl = db_tools.get_table_schema(table)
                    if ddl:
                        st.code(ddl, language="sql")
                    else:
                        st.write(", ".join(cols))
        else:
            st.caption("No tables found or database not configured.")
    except Exception as e:
        logger.exception("Failed to load schema in Streamlit sidebar")
        st.error(f"Failed to load schema: {e}")

st.caption("Tip: Create or point DATABASE_PATH to your SQLite DB. Then ask questions to generate SQL, view results, and see quick charts.")
