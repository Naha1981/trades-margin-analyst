"""
Normalise messy contractor exports into the three canonical trade tables.

Sage, Xero and a plain Excel job card each name their columns differently, write
money as ``R 1 250,00`` or ``(1 250.00)`` or ``1250``, and date as
``2026/12/31``, ``31/12/2026`` or ``31 Dec 2026``. This module reads any of them
and returns one of the three tables the DuckDB views expect:

* ``jobs_cost_profit``
* ``inquiries``
* ``marketing_spend``

Unknown columns are reported rather than dropped silently, a missing optional
column is filled with a documented default, and only a genuinely unusable file
raises.

Command line:
    python -m etl.column_mapper export.csv --table auto --out normalised.csv --report report.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys
import unicodedata

import pandas as pd

CANONICAL = {
    "jobs_cost_profit": [
        "job_id", "inquiry_id", "completion_date", "technician_van", "suburb",
        "service_type", "invoice_amount_zar", "parts_cost_zar", "labour_hours",
        "labour_cost_zar", "travel_fuel_zar", "net_profit_zar", "cost_missing",
    ],
    "inquiries": [
        "inquiry_id", "inquiry_date", "suburb", "channel", "service_type",
        "callout_fee_charged", "quoted_value_zar", "status", "days_pending",
    ],
    "marketing_spend": ["date", "suburb_zone", "channel", "campaign", "spend_zar"],
}

ALIASES = {
    "jobs_cost_profit": {
        "job_id": ["job id", "job no", "job number", "job card", "job card no", "job card number", "jobcard", "job", "reference", "ref", "invoice no"],
        "inquiry_id": ["inquiry id", "enquiry id", "lead id", "quote id", "quote no", "inquiry", "enquiry"],
        "completion_date": ["completion date", "completed", "completed date", "date completed", "job date", "invoice date", "date"],
        "technician_van": ["technician", "technician van", "van", "team", "assigned to", "resource"],
        "suburb": ["suburb", "area", "location", "site", "site suburb", "town"],
        "service_type": ["service type", "service", "job type", "category", "description", "item"],
        "invoice_amount_zar": ["invoice amount", "invoice total", "invoice", "amount", "total", "revenue", "invoiced", "selling price"],
        "parts_cost_zar": ["parts cost", "parts", "materials", "material cost", "cost of parts"],
        "labour_hours": ["labour hours", "labor hours", "hours", "hours worked", "time on site"],
        "labour_cost_zar": ["labour cost", "labor cost", "labour", "wages", "labour amount"],
        "travel_fuel_zar": ["travel fuel", "fuel", "travel", "travel cost", "mileage", "petrol"],
        "net_profit_zar": ["net profit", "profit", "gross profit", "margin"],
    },
    "inquiries": {
        "inquiry_id": ["inquiry id", "enquiry id", "lead id", "quote id", "inquiry", "enquiry", "reference"],
        "inquiry_date": ["inquiry date", "enquiry date", "date", "received", "date received", "created"],
        "suburb": ["suburb", "area", "location", "town"],
        "channel": ["channel", "source", "lead source", "medium", "platform", "campaign source"],
        "service_type": ["service type", "service", "job type", "category", "description"],
        "callout_fee_charged": ["callout fee", "call out fee", "callout", "assessment fee", "fee charged"],
        "quoted_value_zar": ["quoted value", "quote value", "quote", "quoted", "value", "amount", "estimate"],
        "status": ["status", "outcome", "stage", "state"],
        "days_pending": ["days pending", "age", "days old", "age days", "days"],
    },
    "marketing_spend": {
        "date": ["date", "month", "period", "week", "day"],
        "suburb_zone": ["suburb zone", "zone", "region", "area", "suburb"],
        "channel": ["channel", "platform", "source", "medium", "network"],
        "campaign": ["campaign", "campaign name", "ad set", "ad group", "description"],
        "spend_zar": ["spend", "cost", "amount", "total", "spend zar", "budget"],
    },
}

REQUIRED = {
    "jobs_cost_profit": ["completion_date", "invoice_amount_zar"],
    "inquiries": ["inquiry_date", "channel"],
    "marketing_spend": ["date", "channel", "spend_zar"],
}

DEFAULTS = {
    "jobs_cost_profit": {
        "job_id": None,                 # generated
        "inquiry_id": "",
        "technician_van": "Unassigned",
        "suburb": "Unattributed",
        "service_type": "Unspecified",
        "parts_cost_zar": None,
        "labour_hours": 0.0,
        "labour_cost_zar": 0.0,
        "travel_fuel_zar": 0.0,
        "net_profit_zar": None,         # derived
        "cost_missing": True,           # no parts column means unverified, never "free"
    },
    "inquiries": {
        "inquiry_id": None,
        "suburb": "Unattributed",
        "service_type": "Unspecified",
        "callout_fee_charged": "0_NoCallout",
        "quoted_value_zar": 0.0,
        "status": "Quoted_Pending",
        "days_pending": 0,
    },
    "marketing_spend": {"suburb_zone": "Unattributed", "campaign": ""},
}

CHANNEL_MAP = {
    "google": "Google Ads", "googleads": "Google Ads", "adwords": "Google Ads",
    "googleadwords": "Google Ads", "ppc": "Google Ads",
    "snupit": "Snupit_Credits", "snupitcredits": "Snupit_Credits",
    "bark": "Bark_Credits", "barkcredits": "Bark_Credits",
    "flyers": "Estate_Flyers", "estateflyers": "Estate_Flyers",
    "estateagentflyers": "Estate_Flyers", "pamphlets": "Estate_Flyers",
}

SERVICE_MAP = {
    "burstgeyser": "Burst_Geyser", "geyser": "Burst_Geyser", "geyserburst": "Burst_Geyser",
    "leakingtap": "Leaking_Tap", "tap": "Leaking_Tap", "leak": "Leaking_Tap",
    "electricalcoc": "Electrical_COC", "coc": "Electrical_COC", "certificateofcompliance": "Electrical_COC",
    "jojo": "JoJo_5000L_Backup", "jojo5000l": "JoJo_5000L_Backup", "watertank": "JoJo_5000L_Backup",
    "backupwater": "JoJo_5000L_Backup", "jojo5000lbackup": "JoJo_5000L_Backup", "jojotank": "JoJo_5000L_Backup",
    "solar": "Solar_PV", "solarpv": "Solar_PV", "solarpvsystem": "Solar_PV", "solarsystem": "Solar_PV",
    "pv": "Solar_PV", "inverter": "Solar_PV",
}

STATUS_MAP = {
    "closedpaid": "Closed_Paid", "paid": "Closed_Paid", "won": "Closed_Paid",
    "complete": "Closed_Paid", "completed": "Closed_Paid", "invoiced": "Closed_Paid",
    "quotedpending": "Quoted_Pending", "pending": "Quoted_Pending", "quoted": "Quoted_Pending",
    "open": "Quoted_Pending", "awaiting": "Quoted_Pending",
    "lostprice": "Lost_Price", "lost": "Lost_Price", "declined": "Lost_Price",
}

DATE_FORMATS = (
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y",
    "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y %H:%M", "%d %b %Y %H:%M", "%b %d, %Y", "%d.%m.%Y", "%Y%m%d",
)

MONEY_CLEAN = re.compile(r"[Rr\s\u00a0$]")


def key(value: str) -> str:
    """A header reduced to lowercase letters and digits only."""
    text = unicodedata.normalize("NFKD", str(value))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_money(value) -> float | None:
    """'R 1 250,00', '(1 250.00)', '1250' -> 1250.0 / -1250.0."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "-"}:
        return None
    negative = text.startswith("(") and text.endswith(")")
    text = MONEY_CLEAN.sub("", text).replace("(", "").replace(")", "")
    if "," in text and "." in text:
        # 1 250,00 -> comma is the decimal mark when it comes last
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        whole, _, fraction = text.partition(",")
        text = f"{whole.replace(',', '')}.{fraction}" if len(fraction) in (1, 2) else text.replace(",", "")
    text = text.replace(" ", "")
    try:
        number = float(text)
    except ValueError:
        return None
    return -number if negative else number


def parse_date(value) -> dt.date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    for fmt in DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    try:
        return pd.to_datetime(text, dayfirst=True).date()
    except Exception:
        return None


def read_table(path: str | pathlib.Path) -> pd.DataFrame:
    """Read a CSV or Excel export without guessing at its dtypes."""
    path = pathlib.Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        raw = path.read_bytes()
        text = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError(f"{path.name}: could not read the file as text")
        delimiter = ";" if text.count(";") > text.count(",") else ","
        header_row = 0
        for index, line in enumerate(text.splitlines()[:15]):
            if line.count(delimiter) >= 2:
                header_row = index
                break
        frame = pd.read_csv(
            pd.io.common.StringIO(text), sep=delimiter, skiprows=header_row,
            dtype=str, keep_default_na=False, engine="python", on_bad_lines="skip",
        )
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame.dropna(axis=0, how="all")


def map_columns(frame: pd.DataFrame, table: str | None = None) -> tuple[str, dict[str, str], list[str]]:
    """Which canonical table this export is, and which column feeds each field."""
    normalised = {column: key(column) for column in frame.columns}
    scores: dict[str, float] = {}
    for candidate, columns in ALIASES.items():
        matched = 0
        for aliases in columns.values():
            wanted = {key(alias) for alias in aliases}
            if any(name in wanted for name in normalised.values()):
                matched += 1
        required_hits = sum(
            1 for field in REQUIRED[candidate]
            if any(name in {key(alias) for alias in ALIASES[candidate][field]} for name in normalised.values())
        )
        scores[candidate] = matched + 2 * required_hits
    if table in (None, "auto"):
        table = max(scores, key=scores.get) if scores else None
    if table not in ALIASES:
        raise ValueError(f"could not recognise the export; scores were {scores}")
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for field, aliases in ALIASES[table].items():
        wanted = {key(alias) for alias in aliases}
        for column, name in normalised.items():
            if column in used:
                continue
            if name in wanted:
                mapping[field] = column
                used.add(column)
                break
    unmapped = [column for column in frame.columns if column not in used]
    return table, mapping, unmapped


def map_dataframe(frame: pd.DataFrame, table: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Return the canonical frame and a report of what was mapped and defaulted."""
    resolved, mapping, unmapped = map_columns(frame, table)
    out = pd.DataFrame(index=frame.index)
    for field in CANONICAL[resolved]:
        if field in mapping:
            out[field] = frame[mapping[field]]
        else:
            out[field] = DEFAULTS[resolved].get(field)

    defaulted = [field for field in CANONICAL[resolved] if field not in mapping]

    for field in CANONICAL[resolved]:
        if field.endswith("_date"):
            out[field] = out[field].map(parse_date)
        elif field.endswith("_zar") or field == "labour_hours":
            out[field] = out[field].map(parse_money)

    date_field = next((field for field in CANONICAL[resolved] if field.endswith("_date")), None)
    rows_in = len(out)
    if date_field:
        out = out[out[date_field].notna()]
    rows_out = len(out)

    if resolved == "inquiries":
        out["channel"] = out["channel"].map(lambda value: CHANNEL_MAP.get(key(value), value))
        out["service_type"] = out["service_type"].map(lambda value: SERVICE_MAP.get(key(value), value))
        out["status"] = out["status"].map(lambda value: STATUS_MAP.get(key(value), value))
        out["days_pending"] = out["days_pending"].fillna(0).astype(int)
    if resolved == "marketing_spend":
        out["channel"] = out["channel"].map(lambda value: CHANNEL_MAP.get(key(value), value))
    if resolved == "jobs_cost_profit":
        out["service_type"] = out["service_type"].map(lambda value: SERVICE_MAP.get(key(value), value))
        # A missing parts figure is unverified cost, not zero cost. An explicit
        # flag column is believed when the export has one; otherwise a blank
        # parts cell is what makes the profit unverified.
        missing_parts = out["parts_cost_zar"].isna()
        if "cost_missing" in mapping:
            flagged = out["cost_missing"].astype(str).str.lower().isin(["true", "1", "yes"])
            out["cost_missing"] = missing_parts | flagged
        else:
            out["cost_missing"] = missing_parts
        parts = out["parts_cost_zar"].fillna(0.0)
        labour = out["labour_cost_zar"].fillna(0.0)
        fuel = out["travel_fuel_zar"].fillna(0.0)
        derived = out["invoice_amount_zar"].fillna(0.0) - parts - labour - fuel
        out["net_profit_zar"] = out["net_profit_zar"].where(out["net_profit_zar"].notna(), derived)
        out["job_id"] = out["job_id"].where(out["job_id"].astype(str).str.strip() != "", None)
        out["job_id"] = [job or f"UP-{index + 1:04d}" for index, job in enumerate(out["job_id"])]
    if resolved == "inquiries":
        out["inquiry_id"] = out["inquiry_id"].where(out["inquiry_id"].astype(str).str.strip() != "", None)
        out["inquiry_id"] = [inq or f"INQ-UP-{index + 1:04d}" for index, inq in enumerate(out["inquiry_id"])]

    report = {
        "target_table": resolved,
        "mapped": {field: mapping[field] for field in mapping},
        "unmapped_source_columns": unmapped,
        "defaulted_columns": defaulted,
        "rows_in": rows_in,
        "rows_out": rows_out,
        "rows_dropped_no_date": rows_in - rows_out,
    }
    return out, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Map a contractor export onto a canonical trade table.")
    parser.add_argument("source")
    parser.add_argument("--table", default="auto")
    parser.add_argument("--out", default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    frame = read_table(args.source)
    mapped, report = map_dataframe(frame, args.table)
    if args.out:
        mapped.to_csv(args.out, index=False)
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
