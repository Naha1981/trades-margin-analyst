"""
Load the canonical contractor CSVs into DuckDB and build the analytical views.

The three base tables hold exactly what the CSVs hold. Everything the app or the
AI agent is meant to query is a *view*: deterministic SQL with the guardrails
baked in, so the same question always gives the same answer and an unverified
cost can never be read as profit.

Views
-----
``v_suburb_profitability``  jobs, invoiced value, cost, true net profit and unverified-cost jobs per suburb
``v_channel_roas_vs_margin``ad spend against revenue and net profit per channel, with a 0_tracked_leads flag
``v_stalled_quotes``        quotes still pending after five days, biggest first
``v_kpi``                   the four sidebar cards
``v_data_gaps``             what the records cannot prove

Usage:
    python db/init_duckdb.py [--data data/sample] [--db data/trades.duckdb]
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import tempfile

import duckdb

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "sample"
DEFAULT_DB = ROOT / "data" / "trades.duckdb"

TABLES = ("marketing_spend", "inquiries", "jobs_cost_profit")

TABLE_DDL = {
    "marketing_spend": """
        CREATE OR REPLACE TABLE marketing_spend AS
        SELECT
            date::DATE          AS date,
            suburb_zone::VARCHAR AS suburb_zone,
            channel::VARCHAR    AS channel,
            campaign::VARCHAR   AS campaign,
            spend_zar::DOUBLE   AS spend_zar
        FROM read_csv(?, header=true, all_varchar=true)
    """,
    "inquiries": """
        CREATE OR REPLACE TABLE inquiries AS
        SELECT
            inquiry_id::VARCHAR            AS inquiry_id,
            inquiry_date::DATE             AS inquiry_date,
            suburb::VARCHAR                AS suburb,
            channel::VARCHAR               AS channel,
            service_type::VARCHAR          AS service_type,
            callout_fee_charged::VARCHAR   AS callout_fee_charged,
            quoted_value_zar::DOUBLE       AS quoted_value_zar,
            status::VARCHAR                AS status,
            days_pending::INTEGER          AS days_pending
        FROM read_csv(?, header=true, all_varchar=true)
    """,
    "jobs_cost_profit": """
        CREATE OR REPLACE TABLE jobs_cost_profit AS
        SELECT
            job_id::VARCHAR              AS job_id,
            inquiry_id::VARCHAR          AS inquiry_id,
            completion_date::DATE        AS completion_date,
            technician_van::VARCHAR      AS technician_van,
            suburb::VARCHAR              AS suburb,
            service_type::VARCHAR        AS service_type,
            invoice_amount_zar::DOUBLE   AS invoice_amount_zar,
            TRY_CAST(parts_cost_zar AS DOUBLE) AS parts_cost_zar,
            labour_hours::DOUBLE         AS labour_hours,
            labour_cost_zar::DOUBLE      AS labour_cost_zar,
            travel_fuel_zar::DOUBLE      AS travel_fuel_zar,
            net_profit_zar::DOUBLE       AS net_profit_zar,
            (cost_missing::VARCHAR IN ('True', 'true', '1')) AS cost_missing
        FROM read_csv(?, header=true, all_varchar=true)
    """,
}

VIEWS = {
    # A job whose parts cost was never recorded cannot be counted as profitable.
    # Its money is counted, its margin is not, and the count of such jobs is
    # reported beside the percentage so nobody reads a gap as a win.
    "v_suburb_profitability": """
        CREATE OR REPLACE VIEW v_suburb_profitability AS
        SELECT
            suburb,
            COUNT(*)                                                          AS jobs_count,
            ROUND(SUM(invoice_amount_zar), 2)                                 AS invoice_total_zar,
            ROUND(SUM(COALESCE(parts_cost_zar, 0)) + SUM(labour_cost_zar) + SUM(travel_fuel_zar), 2) AS total_cost_zar,
            ROUND(SUM(net_profit_zar), 2)                                     AS net_profit_zar,
            SUM(CASE WHEN cost_missing THEN 1 ELSE 0 END)                     AS unverified_cost_jobs,
            SUM(CASE WHEN net_profit_zar < 0 THEN 1 ELSE 0 END)               AS loss_making_jobs,
            ROUND(
                100.0 * SUM(CASE WHEN cost_missing THEN 0 ELSE net_profit_zar END)
                      / NULLIF(SUM(CASE WHEN cost_missing THEN 0 ELSE invoice_amount_zar END), 0),
                1
            )                                                                 AS margin_pct
        FROM jobs_cost_profit
        GROUP BY suburb
        ORDER BY net_profit_zar ASC
    """,
    # Spend, leads, revenue and true net profit on one line per channel, with a
    # flag for a channel that spent money and produced no tracked enquiry at all.
    "v_channel_roas_vs_margin": """
        CREATE OR REPLACE VIEW v_channel_roas_vs_margin AS
        WITH spend AS (
            SELECT channel, ROUND(SUM(spend_zar), 2) AS spend_zar
            FROM marketing_spend GROUP BY channel
        ),
        leads AS (
            SELECT channel,
                   COUNT(*)                                            AS inquiries,
                   SUM(CASE WHEN status = 'Closed_Paid' THEN 1 ELSE 0 END) AS closed_inquiries
            FROM inquiries GROUP BY channel
        ),
        jobs AS (
            SELECT i.channel,
                   COUNT(*)                             AS jobs_count,
                   ROUND(SUM(j.invoice_amount_zar), 2)  AS revenue_zar,
                   ROUND(SUM(j.net_profit_zar), 2)      AS net_profit_zar
            FROM jobs_cost_profit j
            JOIN inquiries i USING (inquiry_id)
            GROUP BY i.channel
        )
        SELECT
            s.channel,
            s.spend_zar,
            COALESCE(l.inquiries, 0)        AS inquiries,
            COALESCE(l.closed_inquiries, 0) AS closed_inquiries,
            COALESCE(j.jobs_count, 0)       AS jobs_count,
            COALESCE(j.revenue_zar, 0)      AS revenue_zar,
            COALESCE(j.net_profit_zar, 0)   AS net_profit_zar,
            ROUND(COALESCE(j.net_profit_zar, 0) - s.spend_zar, 2) AS profit_after_spend_zar,
            CASE WHEN COALESCE(l.inquiries, 0) = 0 THEN '0_tracked_leads' ELSE 'tracked' END AS tracking_flag
        FROM spend s
        LEFT JOIN leads l ON l.channel = s.channel
        LEFT JOIN jobs  j ON j.channel = s.channel
        ORDER BY profit_after_spend_zar DESC
    """,
    "v_stalled_quotes": """
        CREATE OR REPLACE VIEW v_stalled_quotes AS
        SELECT
            inquiry_id,
            inquiry_date,
            suburb,
            channel,
            service_type,
            callout_fee_charged,
            quoted_value_zar,
            days_pending
        FROM inquiries
        WHERE status = 'Quoted_Pending' AND days_pending > 5
        ORDER BY quoted_value_zar DESC
    """,
    "v_kpi": """
        CREATE OR REPLACE VIEW v_kpi AS
        SELECT
            (SELECT ROUND(SUM(invoice_amount_zar), 2) FROM jobs_cost_profit)                AS invoiced_zar,
            (SELECT ROUND(SUM(net_profit_zar), 2) FROM jobs_cost_profit)                    AS net_profit_zar,
            (SELECT COUNT(*) FROM jobs_cost_profit WHERE net_profit_zar < 0)                AS loss_making_jobs,
            (SELECT COUNT(*) FROM jobs_cost_profit WHERE cost_missing)                      AS unverified_cost_jobs,
            (SELECT COUNT(*) FROM v_stalled_quotes)                                         AS stalled_quotes,
            (SELECT ROUND(SUM(quoted_value_zar), 2) FROM v_stalled_quotes)                  AS stalled_value_zar,
            (SELECT ROUND(SUM(spend_zar), 2) FROM marketing_spend)                          AS ad_spend_zar
    """,
    "v_data_gaps": """
        CREATE OR REPLACE VIEW v_data_gaps AS
        SELECT 'jobs with no parts cost recorded (profit unverified)' AS gap,
               COUNT(*) AS records,
               ROUND(SUM(invoice_amount_zar), 2) AS value_zar
        FROM jobs_cost_profit WHERE cost_missing
        UNION ALL
        SELECT 'quotes pending more than 5 days',
               COUNT(*), ROUND(SUM(quoted_value_zar), 2)
        FROM v_stalled_quotes
        UNION ALL
        SELECT 'channels that spent money with no tracked enquiry',
               COUNT(*), ROUND(SUM(spend_zar), 2)
        FROM marketing_spend
        WHERE channel NOT IN (SELECT DISTINCT channel FROM inquiries)
        UNION ALL
        SELECT 'enquiries with no job card (quote never invoiced)',
               COUNT(*), ROUND(SUM(quoted_value_zar), 2)
        FROM inquiries i
        WHERE i.status = 'Closed_Paid'
          AND NOT EXISTS (SELECT 1 FROM jobs_cost_profit j WHERE j.inquiry_id = i.inquiry_id)
    """,
}

VIEW_ORDER = tuple(VIEWS)


def build_database(db_path: str | pathlib.Path = DEFAULT_DB,
                   data_dir: str | pathlib.Path = DEFAULT_DATA_DIR) -> pathlib.Path:
    """Create (or rebuild) the DuckDB file from the canonical CSVs."""
    db_path = pathlib.Path(db_path)
    data_dir = pathlib.Path(data_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        for table in TABLES:
            csv_path = data_dir / f"{table}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"missing {csv_path}; run scripts/generate_trades_data.py")
            con.execute(TABLE_DDL[table], [str(csv_path)])
        for view in VIEW_ORDER:
            con.execute(VIEWS[view])
    finally:
        con.close()
    return db_path


def connect_read_only(db_path: str | pathlib.Path = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Open the built database read-only."""
    return duckdb.connect(str(db_path), read_only=True)


def session_copy(db_path: str | pathlib.Path = DEFAULT_DB) -> str:
    """Give a web session its own throwaway copy of the database."""
    handle, path = tempfile.mkstemp(prefix="trades-session-", suffix=".duckdb")
    pathlib.Path(path).unlink()
    shutil.copyfile(str(db_path), path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the trade DuckDB database and views.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--db", default=str(DEFAULT_DB))
    args = parser.parse_args()
    path = build_database(args.db, args.data)
    con = connect_read_only(path)
    try:
        objects = [row[0] for row in con.execute(
            "SELECT table_name FROM information_schema.tables ORDER BY table_type, table_name"
        ).fetchall()]
        print(f"{path} built with {len(objects)} objects: {', '.join(objects)}")
        for table in TABLES:
            count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table}: {count} rows")
        print("  kpi:", con.execute("SELECT * FROM v_kpi").fetchone())
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
