import logging
import sys
import threading
import time
import webbrowser
from pathlib import Path

import typer

from ursa.sandbox import validate_network_sandbox_configuration
from ursa.util.http import inject_truststore_into_ssl

logger = logging.getLogger(__name__)

app = typer.Typer(help="Ursa Dashboard Runner")


@app.command()
def main(
    host: str = typer.Option("127.0.0.1", help="The interface to bind to."),
    port: int = typer.Option(8080, help="The port to bind to."),
    group: str = typer.Option("default", help="Agent group to use."),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        resolve_path=True,
        help="YAML/JSON URSA config whose model settings and inference providers initialize the dashboard.",
    ),
    use_web: bool = typer.Option(
        False,
        "--use-web",
        help="Enable web/arXiv/OSTI search tools for dashboard-created agents. "
        "Mirrors `ursa --use-web`. Also settable via URSA_DASHBOARD_USE_WEB=1. "
        "Individual runs can still override this in the UI.",
    ),
):
    """Launch the Ursa Web Dashboard."""
    logging.basicConfig(level=logging.INFO)
    inject_truststore_into_ssl()
    try:
        validate_network_sandbox_configuration()
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from None
    try:
        import os

        import uvicorn

        os.environ["URSA_DASHBOARD_GROUP"] = str(group or "default")
        if config is not None:
            os.environ["URSA_DASHBOARD_CONFIG"] = str(config)
        else:
            os.environ.pop("URSA_DASHBOARD_CONFIG", None)
        # Must be set before `uvicorn.run` below: `create_app` reads this env
        # var at import/factory time, and worker subprocesses inherit it.
        if use_web:
            os.environ["URSA_DASHBOARD_USE_WEB"] = "1"
        if host in ["127.0.0.1", "localhost"]:

            def open_browser():
                time.sleep(1.5)
                webbrowser.open(f"http://{host}:{port}")

            threading.Thread(target=open_browser, daemon=True).start()
        uvicorn.run(
            "ursa_dashboard.app:create_app", factory=True, host=host, port=port
        )
    except ImportError:
        logger.error("Dashboard dependencies not found")
        logger.error(
            "Please install them with: pip install 'ursa-ai[dashboard]'"
        )
        sys.exit(1)


if __name__ == "__main__":
    app()
