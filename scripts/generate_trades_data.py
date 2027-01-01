"""
Generate the synthetic Gauteng contractor set the trade app analyses.

Ninety days of job cards, enquiries and ad spend for a plumbing, electrical and
backup-water contractor, ending on one pinned date so the demo totals do not
move between deploys. The numbers are shaped to carry the three lessons the
app is built to show:

* a "no call-out fee" repair in Midrand or Centurion can lose money once two
  hours of labour, parts and fuel come off a R0 invoice;
* about a tenth of the job cards have no parts cost recorded, so their profit
  is unverified rather than good;
* JoJo tank and COC quotes above R185 000 sit unpaid for more than five days.

    python scripts/generate_trades_data.py --end-date 2026-12-31
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample"

SUBURBS = ["Sandton", "Midrand", "Centurion", "Fourways", "Kempton Park", "Benoni"]
OUTLYING = {"Midrand", "Centurion"}
SERVICES = ["Burst_Geyser", "Leaking_Tap", "Electrical_COC", "JoJo_5000L_Backup", "Solar_PV"]
CHANNELS = ["Google Ads", "Snupit_Credits", "Bark_Credits", "Estate_Flyers"]
TRACKED_CHANNELS = CHANNELS[:3]
VANS = ["Van 1 - Sipho", "Van 2 - Andile", "Van 3 - Pieter"]

LABOUR_RATE = 450
TRAVEL_FUEL = {"Sandton": 180, "Fourways": 220, "Kempton Park": 260,
               "Benoni": 300, "Midrand": 340, "Centurion": 380}
INVOICE = {
    "Burst_Geyser": (3200, 6800),
    "Leaking_Tap": (850, 2400),
    "Electrical_COC": (2600, 5400),
    "JoJo_5000L_Backup": (18500, 31000),
    "Solar_PV": (42000, 96000),
}
PARTS_RATIO = {
    "Burst_Geyser": (0.30, 0.42),
    "Leaking_Tap": (0.18, 0.28),
    "Electrical_COC": (0.12, 0.20),
    "JoJo_5000L_Backup": (0.55, 0.66),
    "Solar_PV": (0.62, 0.74),
}
HOURS = {
    "Burst_Geyser": (2.5, 4.0),
    "Leaking_Tap": (1.0, 2.0),
    "Electrical_COC": (3.0, 5.0),
    "JoJo_5000L_Backup": (6.0, 9.0),
    "Solar_PV": (10.0, 16.0),
}


def money(value: float) -> float:
    return round(value, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-date", default="2026-12-31")
    args = parser.parse_args()
    end = dt.date.fromisoformat(args.end_date)
    start = end - dt.timedelta(days=89)

    rng = random.Random(20261231)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- spend
    # Weekly spend per tracked channel and zone, plus one estate-flyer drop a
    # month: R4 200 spent over the window with no tracked enquiry at all.
    spend_rows = []
    for week in range(13):
        day = start + dt.timedelta(days=7 * week)
        for channel in TRACKED_CHANNELS:
            for zone in ("Sandton", "Midrand"):
                base = {"Google Ads": 3800, "Snupit_Credits": 2400, "Bark_Credits": 1900}[channel]
                spend_rows.append({
                    "date": day.isoformat(),
                    "suburb_zone": zone,
                    "channel": channel,
                    "campaign": f"{channel} - {zone}",
                    "spend_zar": money(base * rng.uniform(0.85, 1.15)),
                })
    for month in range(3):
        day = start + dt.timedelta(days=30 * month + 6)
        spend_rows.append({
            "date": day.isoformat(),
            "suburb_zone": "Sandton",
            "channel": "Estate_Flyers",
            "campaign": "Estate agent flyer drop",
            "spend_zar": 1400.0,
        })

    # ------------------------------------------------------------- enquiries
    inquiries = []
    day_cursor = start
    inquiry_no = 0
    while day_cursor <= end:
        per_day = rng.choices([0, 1, 2, 3], weights=[0.25, 0.4, 0.25, 0.10])[0]
        for _ in range(per_day):
            inquiry_no += 1
            service = rng.choices(SERVICES, weights=[0.28, 0.26, 0.18, 0.18, 0.10])[0]
            suburb = rng.choices(SUBURBS, weights=[0.26, 0.20, 0.18, 0.16, 0.12, 0.08])[0]
            channel = rng.choices(TRACKED_CHANNELS, weights=[0.48, 0.30, 0.22])[0]
            callout = "R499_Assessment" if service in ("JoJo_5000L_Backup", "Solar_PV", "Electrical_COC") else "0_NoCallout"
            low, high = INVOICE[service]
            quoted = money(rng.uniform(low, high))
            roll = rng.random()
            if roll < 0.52:
                status, pending = "Closed_Paid", 0
            elif roll < 0.80:
                status, pending = "Quoted_Pending", rng.randint(1, 14)
            else:
                status, pending = "Lost_Price", 0
            inquiries.append({
                "inquiry_id": f"INQ-{inquiry_no:04d}",
                "inquiry_date": day_cursor.isoformat(),
                "suburb": suburb,
                "channel": channel,
                "service_type": service,
                "callout_fee_charged": callout,
                "quoted_value_zar": quoted,
                "status": status,
                "days_pending": pending,
            })
        day_cursor += dt.timedelta(days=1)

    # The PRD's two big stalled quotes: JoJo and COC work above R185k, unpaid
    # for more than five days, so the stalled view has something real to show.
    for offset, (service, value, pending) in enumerate(
        [("JoJo_5000L_Backup", 118000.0, 9), ("Electrical_COC", 72000.0, 12)]
    ):
        inquiry_no += 1
        inquiries.append({
            "inquiry_id": f"INQ-{inquiry_no:04d}",
            "inquiry_date": (end - dt.timedelta(days=pending + offset)).isoformat(),
            "suburb": "Centurion" if offset else "Midrand",
            "channel": "Google Ads",
            "service_type": service,
            "callout_fee_charged": "R499_Assessment",
            "quoted_value_zar": value,
            "status": "Quoted_Pending",
            "days_pending": pending,
        })

    # ------------------------------------------------------------- job cards
    jobs = []
    job_no = 0
    for inquiry in inquiries:
        if inquiry["status"] != "Closed_Paid":
            continue
        job_no += 1
        service = inquiry["service_type"]
        suburb = inquiry["suburb"]
        no_callout = inquiry["callout_fee_charged"] == "0_NoCallout"
        outlying = suburb in OUTLYING

        hours = round(rng.uniform(*HOURS[service]), 1)
        labour = money(hours * LABOUR_RATE)
        fuel = money(TRAVEL_FUEL[suburb])
        parts = money(inquiry["quoted_value_zar"] * rng.uniform(*PARTS_RATIO[service]))

        # A no-callout repair in an outlying suburb: the owner waived the fee,
        # the drive is long and the job is small, so the invoice never covers
        # labour, parts and fuel.
        if no_callout and outlying:
            hours = 2.0
            labour = money(2.0 * LABOUR_RATE)
            parts = money(rng.uniform(120, 260))
            invoice = 0.0
        else:
            invoice = inquiry["quoted_value_zar"]

        # One job in ten has no parts cost recorded: its profit is unverified,
        # not good, and the views keep it out of the margin percentage.
        cost_missing = rng.random() < 0.10
        parts_value = "" if cost_missing else parts
        net = money(invoice - (0.0 if cost_missing else parts) - labour - fuel)

        jobs.append({
            "job_id": f"JOB-{job_no:04d}",
            "inquiry_id": inquiry["inquiry_id"],
            "completion_date": inquiry["inquiry_date"],
            "technician_van": rng.choice(VANS),
            "suburb": suburb,
            "service_type": service,
            "invoice_amount_zar": money(invoice),
            "parts_cost_zar": parts_value,
            "labour_hours": hours,
            "labour_cost_zar": labour,
            "travel_fuel_zar": fuel,
            "net_profit_zar": net,
            "cost_missing": cost_missing,
        })

    for name, rows in (
        ("marketing_spend.csv", spend_rows),
        ("inquiries.csv", inquiries),
        ("jobs_cost_profit.csv", jobs),
    ):
        path = OUT / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path.relative_to(ROOT)}: {len(rows)} rows")

    print(f"window: {start.isoformat()} to {end.isoformat()}")


if __name__ == "__main__":
    main()
