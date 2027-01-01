"""
The views have to agree with the CSVs, exactly.

These tests do not re-derive the numbers from the views they are checking: they
read the generated CSVs, compute the expected figure in plain Python, and assert
the view returns it. A silent change to a view's guardrail - counting an
unverified cost as profit, or hiding a loss - fails here.
"""
from __future__ import annotations

import csv
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.init_duckdb import build_database, connect_read_only  # noqa: E402
from etl.column_mapper import map_dataframe, parse_date, parse_money, read_table  # noqa: E402

DATA = ROOT / "data" / "sample"


def rows(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    path = tmp_path_factory.mktemp("trades") / "trades.duckdb"
    build_database(path, DATA)
    connection = connect_read_only(path)
    yield connection
    connection.close()


def money(value) -> float:
    return round(float(value or 0), 2)


def test_loss_making_jobs_and_their_sum_match_the_csv(con):
    jobs = rows("jobs_cost_profit.csv")
    expected_losses = [money(job["net_profit_zar"]) for job in jobs if money(job["net_profit_zar"]) < 0]

    total_jobs, total_net, losses = con.execute(
        "SELECT SUM(jobs_count), ROUND(SUM(net_profit_zar), 2), SUM(loss_making_jobs) "
        "FROM v_suburb_profitability"
    ).fetchone()

    assert total_jobs == len(jobs)
    assert total_net == round(sum(money(job["net_profit_zar"]) for job in jobs), 2)
    assert losses == len(expected_losses)
    assert round(sum(expected_losses), 2) < 0


def test_the_no_callout_outlying_repairs_are_the_negative_ones(con):
    jobs = rows("jobs_cost_profit.csv")
    inquiries = {row["inquiry_id"]: row for row in rows("inquiries.csv")}

    outlying = {"Midrand", "Centurion"}
    seeded = [
        job for job in jobs
        if inquiries[job["inquiry_id"]]["callout_fee_charged"] == "0_NoCallout"
        and job["suburb"] in outlying
        and money(job["invoice_amount_zar"]) == 0.0
    ]
    assert seeded, "the sample must contain no-callout repairs in outlying suburbs"
    assert all(money(job["net_profit_zar"]) < 0 for job in seeded)


def test_unverified_cost_jobs_are_counted_and_kept_out_of_the_margin(con):
    jobs = rows("jobs_cost_profit.csv")
    for suburb, jobs_count, unverified, margin_pct in con.execute(
        "SELECT suburb, jobs_count, unverified_cost_jobs, margin_pct FROM v_suburb_profitability"
    ).fetchall():
        suburb_jobs = [job for job in jobs if job["suburb"] == suburb]
        clean = [job for job in suburb_jobs if job["cost_missing"] != "True"]

        assert jobs_count == len(suburb_jobs)
        assert unverified == len(suburb_jobs) - len(clean)

        invoice = sum(money(job["invoice_amount_zar"]) for job in clean)
        profit = sum(money(job["net_profit_zar"]) for job in clean)
        expected = round(100.0 * profit / invoice, 1) if invoice else None
        assert margin_pct == expected


def test_stalled_quotes_are_pending_over_five_days_biggest_first(con):
    inquiries = rows("inquiries.csv")
    expected = [
        row for row in inquiries
        if row["status"] == "Quoted_Pending" and int(row["days_pending"]) > 5
    ]
    stalled = con.execute(
        "SELECT inquiry_id, quoted_value_zar FROM v_stalled_quotes"
    ).fetchall()

    assert len(stalled) == len(expected)
    assert round(sum(value for _id, value in stalled), 2) == round(
        sum(money(row["quoted_value_zar"]) for row in expected), 2
    )
    values = [value for _id, value in stalled]
    assert values == sorted(values, reverse=True)

    kpi_count, kpi_value = con.execute(
        "SELECT stalled_quotes, stalled_value_zar FROM v_kpi"
    ).fetchone()
    assert kpi_count == len(expected)
    assert kpi_value == round(sum(values), 2)


def test_a_channel_with_spend_and_no_tracked_enquiry_is_flagged(con):
    spend = rows("marketing_spend.csv")
    inquiries = rows("inquiries.csv")
    spent_channels = {row["channel"] for row in spend}
    tracked = {row["channel"] for row in inquiries}

    flyer_spend = round(sum(money(row["spend_zar"]) for row in spend if row["channel"] == "Estate_Flyers"), 2)
    assert flyer_spend == 4200.0

    for channel, spend_zar, leads, flag in con.execute(
        "SELECT channel, spend_zar, inquiries, tracking_flag FROM v_channel_roas_vs_margin"
    ).fetchall():
        assert channel in spent_channels
        assert leads == sum(1 for row in inquiries if row["channel"] == channel)
        assert flag == ("0_tracked_leads" if channel not in tracked else "tracked")


def test_the_kpi_cards_read_the_same_jobs_as_the_views(con):
    jobs = rows("jobs_cost_profit.csv")
    invoiced, net, losses, unverified, stalled, stalled_value, spend = con.execute(
        "SELECT invoiced_zar, net_profit_zar, loss_making_jobs, unverified_cost_jobs, "
        "stalled_quotes, stalled_value_zar, ad_spend_zar FROM v_kpi"
    ).fetchone()

    assert invoiced == round(sum(money(job["invoice_amount_zar"]) for job in jobs), 2)
    assert net == round(sum(money(job["net_profit_zar"]) for job in jobs), 2)
    assert losses == sum(1 for job in jobs if money(job["net_profit_zar"]) < 0)
    assert unverified == sum(1 for job in jobs if job["cost_missing"] == "True")
    assert stalled == len([row for row in rows("inquiries.csv")
                           if row["status"] == "Quoted_Pending" and int(row["days_pending"]) > 5])
    assert stalled_value > 185000, "the PRD's stalled quote value must be visible"
    assert spend == round(sum(money(row["spend_zar"]) for row in rows("marketing_spend.csv")), 2)


def test_money_and_dates_from_a_south_african_export():
    assert parse_money("R 1 250,00") == 1250.0
    assert parse_money("(R 1 420,50)") == -1420.5
    assert parse_money("24500") == 24500.0
    assert parse_money("") is None
    assert parse_date("31/12/2026").isoformat() == "2026-12-31"
    assert parse_date("31 Dec 2026").isoformat() == "2026-12-31"


def test_a_sage_job_card_maps_onto_the_job_table(tmp_path):
    export = tmp_path / "sage_jobs.csv"
    export.write_text(
        "Job Card No;Completed;Technician;Suburb;Job Type;Invoice Total;Materials;Hours;Labour;Fuel\n"
        "JC-9001;31/12/2026;Van 2 - Andile;Midrand;Burst Geyser;R 0,00;R 180,50;2;R 900,00;R 340,00\n"
        "JC-9002;30/12/2026;Van 1 - Sipho;Sandton;JoJo 5000L Backup;R 24 500,00;;7;R 3 150,00;R 180,00\n",
        encoding="utf-8",
    )
    frame, report = map_dataframe(read_table(export))

    assert report["target_table"] == "jobs_cost_profit"
    assert list(frame["job_id"]) == ["JC-9001", "JC-9002"]
    assert frame.loc[0, "invoice_amount_zar"] == 0.0
    assert frame.loc[0, "net_profit_zar"] == -1420.5
    assert frame.loc[1, "service_type"] == "JoJo_5000L_Backup"
    # The second job has no parts figure: unverified cost, not a free job.
    assert bool(frame.loc[1, "cost_missing"]) is True
    assert bool(frame.loc[0, "cost_missing"]) is False
