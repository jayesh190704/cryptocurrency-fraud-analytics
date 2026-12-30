"""Custom Flask CLI commands.

Exposed as ``flask <command>`` once the application factory has registered them.

Phase 1 provides the safe administrator bootstrap required by the brief: no
credentials are hardcoded anywhere in the codebase, and the interactive
password prompt is hidden.
"""

from __future__ import annotations

import logging
from pathlib import Path

import click
from flask import Flask
from flask.cli import with_appcontext

from app.extensions import db
from app.models import User
from app.models.user import ROLE_ADMIN, ROLE_INVESTIGATOR
from app.services import auth_service

logger = logging.getLogger(__name__)


@click.command("init-db")
@click.option("--force", is_flag=True, help="Skip the confirmation prompt.")
@with_appcontext
def init_db_command(force: bool) -> None:
    """Create database tables without touching existing data.

    ``create_all`` only creates missing tables; it never drops or overwrites an
    existing database.  For schema *changes* use ``flask db upgrade``
    (Flask-Migrate) instead.
    """
    if not force:
        click.confirm(
            "Create any missing tables in the configured database?", abort=True
        )
    db.create_all()
    click.secho("Database schema is up to date.", fg="green")


@click.command("create-user")
@click.option("--email", prompt="Email", help="Login email address.")
@click.option("--full-name", prompt="Full name", help="Display name of the investigator.")
@click.option(
    "--password",
    prompt="Password",
    hide_input=True,
    confirmation_prompt=True,
    help="Account password (minimum 8 characters). Leave blank to be prompted.",
)
@click.option(
    "--role",
    type=click.Choice([ROLE_ADMIN, ROLE_INVESTIGATOR]),
    default=ROLE_INVESTIGATOR,
    show_default=True,
    help="Account role.",
)
@with_appcontext
def create_user_command(email: str, full_name: str, password: str, role: str) -> None:
    """Create an investigator or administrator account."""
    try:
        user = auth_service.create_user(email, password, full_name, role=role)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    click.secho(f"Created {user.role} account: {user.email}", fg="green")


@click.command("list-users")
@with_appcontext
def list_users_command() -> None:
    """List existing accounts (never prints password hashes)."""
    users = db.session.execute(db.select(User).order_by(User.id)).scalars().all()
    if not users:
        click.echo("No accounts exist yet. Run: flask create-user")
        return
    for user in users:
        state = "active" if user.is_active else "disabled"
        click.echo(f"{user.id:>4}  {user.email:<40} {user.role:<14} {state}")


@click.command("db-check")
@with_appcontext
def db_check_command() -> None:
    """Run a read-only database connectivity check."""
    from flask import current_app
    from sqlalchemy import text

    uri = str(current_app.config["SQLALCHEMY_DATABASE_URI"])
    safe_uri = uri.split("://", 1)[0] + "://[redacted]"
    result = db.session.execute(text("SELECT 1")).scalar_one()
    if result != 1:
        raise click.ClickException("Database connectivity check returned an unexpected result.")
    click.secho(f"Database connection OK ({safe_uri})", fg="green")


# ---------------------------------------------------------------------------
# Dataset ingestion
# ---------------------------------------------------------------------------
@click.command("import-dataset")
@click.option(
    "--source",
    type=click.Choice(["elliptic", "elliptic_plus"]),
    required=True,
    help="Which dataset layout the raw directory uses.",
)
@click.option("--name", required=True, help="Logical dataset name (also used for storage paths).")
@click.option(
    "--raw-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing the raw dataset files.",
)
@click.option("--limit", type=int, default=None, help="Only import the first N transactions (preview).")
@with_appcontext
def import_dataset_command(source: str, name: str, raw_dir: Path, limit: int | None) -> None:
    """Ingest a dataset directory into the database and the feature store."""
    from app.services import dataset_service

    click.echo(f"Importing '{name}' ({source}) from {raw_dir} ...")
    record = dataset_service.import_directory(source, name, raw_dir, limit=limit)

    if record.status == "failed":
        raise click.ClickException(f"Import failed: {record.error_message}")

    click.secho(
        f"Status: {record.status}  transactions={record.n_transactions}  "
        f"edges={record.n_edges}  addresses={record.n_addresses}",
        fg="green" if record.is_usable else "yellow",
    )
    for warning in record.warnings or []:
        click.secho(f"  ! {warning}", fg="yellow")


@click.command("generate-synthetic")
@click.option("--name", default="synthetic-demo", show_default=True, help="Dataset name.")
@click.option("--n-transactions", type=int, default=400, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@with_appcontext
def generate_synthetic_command(name: str, n_transactions: int, seed: int) -> None:
    """Generate and import the clearly-labelled synthetic test fixture.

    This data is fabricated for testing only and is stored marked as synthetic.
    """
    from app.services import dataset_service

    click.echo(f"Generating synthetic dataset '{name}' ({n_transactions} transactions) ...")
    record = dataset_service.create_synthetic_import(
        name=name, n_transactions=n_transactions, seed=seed
    )
    click.secho(
        f"[SYNTHETIC] status={record.status} transactions={record.n_transactions} "
        f"illicit={record.n_labelled_illicit} edges={record.n_edges}",
        fg="cyan",
    )


@click.command("list-datasets")
@with_appcontext
def list_datasets_command() -> None:
    """List dataset import runs."""
    from app.services import dataset_service

    records = dataset_service.list_imports()
    if not records:
        click.echo("No datasets imported yet. Run: flask generate-synthetic")
        return
    for record in records:
        marker = "SYNTHETIC" if record.is_synthetic else "real"
        click.echo(
            f"{record.id:>4}  {record.name:<24} {record.source:<14} {record.status:<10} "
            f"{marker:<9} tx={record.n_transactions or 0:<8} edges={record.n_edges or 0}"
        )


def register_cli(app: Flask) -> None:
    app.cli.add_command(init_db_command)
    app.cli.add_command(create_user_command)
    app.cli.add_command(list_users_command)
    app.cli.add_command(db_check_command)
    app.cli.add_command(import_dataset_command)
    app.cli.add_command(generate_synthetic_command)
    app.cli.add_command(list_datasets_command)
