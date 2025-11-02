from typing import Dict, Any
import os
from uuid import uuid4
from dotenv import load_dotenv
from rich import print

from src.graph import run_question
from src.logging_config import setup_logging, get_logger

# Ensure environment variables are loaded (e.g., DATABASE_PATH, GOOGLE_API_KEY)
load_dotenv()
setup_logging()
logger = get_logger(__name__)


class SQLQueryGenerator:
    """
    Facade for the Text-to-SQL pipeline backed by LangGraph.
    Usage:
        generator = SQLQueryGenerator()
        result = generator.run("How many customers are there?")
    Returns a dict with keys:
        - question, sql, valid, error, columns, rows, plot
    """
    def run(self, question: str) -> Dict[str, Any]:
        rid = str(uuid4())
        logger.info("SQLQueryGenerator.run start", extra={"request_id": rid, "question": question})
        result = run_question(question, request_id=rid)
        logger.info("SQLQueryGenerator.run complete", extra={"request_id": rid, "valid": result.get("valid")})
        return result


if __name__ == "__main__":
    # Simple CLI using Typer (optional)
    import typer

    app = typer.Typer(help="Text-to-SQL over SQLite using LangGraph")

    @app.command()
    def query(q: str):
        """
        Convert an English question to SQL and get the answer.
        Requires env DATABASE_PATH (and GOOGLE_API_KEY for LLM).
        """
        if not os.getenv("DATABASE_PATH"):
            print("[bold red]DATABASE_PATH is not set in environment[/bold red]")
        rid = str(uuid4())
        logger.info("CLI query start", extra={"request_id": rid, "question": q})
        result = run_question(q, request_id=rid)
        logger.info("CLI query complete", extra={"request_id": rid, "valid": result.get("valid")})
        print("[bold green]Result:[/bold green]")
        print(result)

    app()
