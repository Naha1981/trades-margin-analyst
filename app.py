"""
Trade Margin & Dispatch Analyst - a real Lumen AI ExplorerUI app.

Run it:
    export GROQ_API_KEY=...        # free Groq tier
    panel serve app.py --port 5007

What it is
----------
A branded Panel app (panel-material-ui, cobalt and slate with red for a loss)
wrapped around ``lumen.ai.ExplorerUI``. Lumen writes the SQL and the Vega-Lite
charts itself against read-only DuckDB views; Python code execution is switched
off, so the only things the model can do are SQL and declarative chart specs.

Every number on screen comes from the DuckDB views in ``db/init_duckdb.py``,
never from the app: the sidebar cards, the four starter questions and any
follow-up the owner types all read the same views, so they cannot disagree.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import pathlib
import re
import shutil
import tempfile
import time

import duckdb
import pandas as pd
import panel as pn
import panel_material_ui as pmui
import param
from panel.custom import JSComponent

from lumen.ai import ExplorerUI
from lumen.ai.agents import ChatAgent, SQLAgent, VegaLiteAgent
from lumen.ai.llm import Google, Groq, Llm, OpenRouter
from lumen.sources.duckdb import DuckDBSource
from panel_splitjs import Split

from db.init_duckdb import DEFAULT_DATA_DIR, TABLES, build_database
from etl.column_mapper import ALIASES, map_dataframe, read_table

logger = logging.getLogger("trades.llm")

# A provider error can quote the request it failed on. A key never reaches the
# logs: anything that looks like one is replaced before it is written.
_SECRET_IN_TEXT = re.compile(r"(key=|AIza|sk-|gsk_)[A-Za-z0-9_\-]{6,}", re.I)


_TEXT_IN_DUMP = re.compile(r"text='((?:[^'\\]|\\.)*)'")


def text_of(output):
    """
    The words from a provider's reply.

    lumen's Google class hands back the raw GenAI response object on this
    install instead of its text - the startup self-test logged a
    GenerateContentResponse where every other provider returns a string - and a
    response object is not a plan and not a SELECT. So a reply is unwrapped
    here: candidates, parts, text. Anything already text is passed through.
    """
    if isinstance(output, str):
        text = output
    elif getattr(output, "choices", None):
        # An OpenAI-style reply (Groq, OpenRouter, any openai-compatible
        # provider): the words are in choices[0].message.content. Stringifying
        # the object puts "ChatCompletion(id=..., refusal=None, ...)" into the
        # SQL, and DuckDB rejects the tail as a syntax error.
        message = getattr(output.choices[0], "message", None)
        content = getattr(message, "content", None)
        return content if isinstance(content, str) else str(output)
    else:
        parts: list[str] = []
        for candidate in (getattr(output, "candidates", None) or []):
            content = getattr(candidate, "content", None)
            for part in (getattr(content, "parts", None) or []):
                parts.append(getattr(part, "text", "") or "")
        text = "".join(parts).strip() or str(output)
    head = text[:300]
    if head.startswith("sdk_http_response") or "candidates=[" in head:
        # The object was already stringified upstream; the words are still in
        # the text='...' fields of the dump.
        found = _TEXT_IN_DUMP.findall(text)
        if found:
            return "".join(found)
    return text


def scrubbed(exc: BaseException) -> str:
    """One line of a provider's failure, with anything key-shaped removed."""
    return _SECRET_IN_TEXT.sub(r"\1***", f"{type(exc).__name__}: {exc}")[:400]


ROOT = pathlib.Path(__file__).resolve().parent
EXAMPLES = ROOT / "data" / "examples"

pn.extension("tabulator", sizing_mode="stretch_width")

SUBURBS = ["All suburbs"]        # filled from the database when the app is built

SUGGESTIONS = [
    "Which 'No Call-Out Fee' jobs and suburbs actually lost money after parts, labour, and fuel?",
    "Compare Google Ads vs. Snupit vs. Bark on revenue collected vs. actual net profit.",
    "How much value is sitting in pending quotes over 5 days old for JoJo tanks and COCs?",
    "Should I cancel my Estate Flyers campaign if it shows zero tracked inquiries?",
]

# The rules the PRD asks for, appended to the prompt of every agent that can
# write an answer. They are the difference between a generic BI chatbot and this
# contractor's analyst.
HOUSE_RULES = """
{{ super() }}

HOUSE RULES FOR THIS APP (Trade Margin & Dispatch Analyst, South African contractors):
- Money is South African rand. Write every amount as R with a space as the thousands separator and no cents, for example R 12 450. Never use $ or USD or "R12,450.00".
- Revenue is not profit. Every answer that mentions money says which one it means: invoiced value (what the client was billed) or net profit (after parts, labour and fuel).
- A job with cost_missing = true has no parts cost recorded. Its profit is unverified, not good. Say so, and never add it into a margin percentage.
- A channel that spent money with no tracked enquiry is a measurement gap, not a proven bad channel. Estate Flyers in particular must not be cancelled before it is tested with its own phone number or tracking keyword.
- Never invent a table, a column or a number. If the data cannot answer, say what is missing instead of guessing.
- End every answer with exactly one line that starts with "Monday:" naming the single next action for the owner.
"""

class TradesSQLAgent(SQLAgent):
    """SQL agent that writes rand and respects the cohort split."""

    template_overrides = {"main": {"instructions": HOUSE_RULES}}


class TradesVegaLiteAgent(VegaLiteAgent):
    """Chart agent: Vega-Lite only, rand labels."""

    template_overrides = {"main": {"instructions": HOUSE_RULES}}


GAP_RULES = """
{{ super() }}

ANSWERING "WHAT IS MISSING OR UNATTRIBUTED" QUESTIONS:
- Answer only from the rows the SQL returned, normally v_data_gaps and v_channel_roas_vs_margin. Quote the gap names and counts exactly as they come back.
- Never name a column that is not in those views. If a figure you want was not returned, say it is not recorded rather than calling it null or inventing a name for it.
- If v_data_gaps lists no gap for what was asked, say plainly that the records do not show that gap, and name what they do show.
"""

# Any word the model writes with an underscore in it is a table, view or column
# name. If one of those is not in the schema below, the model made it up, and the
# answer is replaced with the one the app reads straight from the views.
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+")

# What the fourth starter question asks, and what the app answers itself.
GAP_QUESTION = re.compile(
    r"missing|unattributed|cannot prove|can't prove|before i cut|not recorded|tracking gap",
    re.IGNORECASE,
)


def invented_names(text: str, allowed: set[str]) -> list[str]:
    """Table, view or column names in ``text`` that do not exist in the schema."""
    found = {match for match in IDENTIFIER.findall(text or "")}
    return sorted(name for name in found if name.lower() not in allowed)



# --------------------------------------------------------------------------- #
# the one-query path: two model calls, no planner
# --------------------------------------------------------------------------- #
BUSY_LINE = (
    "**The assistant is busy right now.** The free model behind this chat has run out of "
    "quota for the moment, so it cannot answer a typed question. The four questions above "
    "still answer from your own numbers, the upload still recomputes every figure, and the "
    "chat will work again once the quota resets."
)

_SCHEMA_CACHE: dict[str, tuple[str, set[str]]] = {}

SQL_SYSTEM = """You write exactly one DuckDB query and nothing else.

Schema:
{schema}

Rules:
- One statement, starting with SELECT or WITH. Never INSERT, UPDATE, DELETE, CREATE, DROP, ATTACH, COPY, PRAGMA or INSTALL.
- Use only the tables, views and columns listed above. Never invent a name.
- Amounts are already rand. Do not divide or convert them.
- Aggregate when the question asks for a total or a comparison.
- For profit or loss, use the view built for it: v_suburb_profitability (net_profit_zar,
  loss_making_jobs), v_channel_roas_vs_margin (profit_after_spend_zar) or v_stalled_quotes.
  Prefer a view's own figure over recomputing one from the raw columns, and say which
  figure you used in the alias, for example net_profit_zar.
- When the question asks what lost money, made a loss or is unprofitable, filter to rows
  where that profit column is below zero. The least profitable row is not an answer to a
  loss question if its profit is positive.
- No trailing semicolon, no code fences, no explanation.
"""

NARRATE_SYSTEM = """You are the analyst for a South African plumbing, electrical, HVAC and backup-water contractor working the Gauteng suburbs.

You are given a question and the rows a query returned. Answer in two to four short sentences using those numbers and no others.

Rules:
- Rand is written like R 12 450, with no cents and no decimals.
- Say "invoiced" or "net profit" explicitly; never let one stand in for the other.
- If a row has cost_missing true, say its cost is unverified rather than counting it as profit.
- Never name a column or table that is not in the rows you were given.
- The rows you are given ARE the data. They are the result of a query that already ran. Never say the data is insufficient, never ask for a report or a file, and never tell the reader to go and find figures somewhere else: read the rows and answer from them.
- If the rows are empty, say the query returned no rows and name the filter that emptied it. Do not guess.
- End with one line that starts "Monday:" and names a single concrete action.
"""

FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|truncate|call)\b",
    re.IGNORECASE,
)


def cached_schema(db_path: pathlib.Path) -> tuple[str, set[str]]:
    """Read the schema once per session instead of on every model call."""
    key = str(db_path)
    if key not in _SCHEMA_CACHE:
        _SCHEMA_CACHE[key] = schema_text(pathlib.Path(db_path))
    return _SCHEMA_CACHE[key]


def safe_sql(text: str) -> str | None:
    """The single read-only statement in a model reply, or None."""
    raw = (text or "").strip()
    # A provider that returns its reply JSON-encoded hands back the two
    # characters backslash and n where a newline belongs, and DuckDB then fails
    # with 'syntax error at or near "\\"'. The model means a newline.
    if "\\n" in raw:
        raw = raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "    ")
    raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw).strip()
    # Check the whole reply first: "CREATE VIEW x AS SELECT 1" would otherwise
    # pass as soon as the SELECT inside it is found.
    if FORBIDDEN_SQL.search(raw):
        return None
    match = re.search(r"(?is)\b(select|with)\b.*", raw)
    if not match:
        return None
    sql = match.group(0).strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", sql):
        return None
    if FORBIDDEN_SQL.search(sql):
        return None
    return sql


def _run_sql(db_path: pathlib.Path, sql: str) -> tuple[list[str], list[tuple], str | None]:
    """Run one statement and return its columns, rows, and any error text."""
    con = duckdb.connect(str(db_path))
    try:
        result = con.execute(sql)
        columns = [d[0] for d in (result.description or [])]
        rows = result.fetchmany(200)
        return columns, rows, None
    except Exception as exc:
        return [], [], str(exc).strip().splitlines()[0][:300]
    finally:
        con.close()


def _cell(value, column: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)) and re.search(
        r"_zar$|_total$|profit|revenue|spend|cost|value|fee", column or ""
    ):
        return zar(value)
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:,.0f}".replace(",", " ")
    return str(value)


def rows_markdown(columns: list[str], rows: list[tuple], limit: int = 20,
                  narrow: bool = False) -> str:
    """
    A small table for the answer, or stacked rows on a phone.

    A markdown table in a 390px chat bubble squeezes every column: branch names
    break mid-word ("Centu rion") and the header row scrolls out of sight. Under
    600px the same rows are written one per block, each column named on its own
    line, so every name, every number and every label stays readable without a
    sideways scroll.
    """
    if not columns:
        return ""
    if narrow:
        return rows_stacked(columns, rows, limit)
    head = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = "\n".join(
        "| " + " | ".join(_cell(v, c) for v, c in zip(row, columns)) + " |" for row in rows[:limit]
    )
    return "\n".join([head, rule, body])


def label_of(column: str) -> str:
    """A column name a contractor reads: total_ad_spend -> Total ad spend."""
    name = re.sub(r"_zar\b", " (R)", column)
    name = name.replace("_", " ").strip()
    return name[:1].upper() + name[1:]


def rows_stacked(columns: list[str], rows: list[tuple], limit: int = 20) -> str:
    """One block per row, one named line per value: the phone version."""
    if len(columns) == 1:
        return "\n".join(
            f"- {label_of(columns[0])}: {_cell(row[0], columns[0])}" for row in rows[:limit]
        )
    blocks = []
    for row in rows[:limit]:
        lines = [f"**{_cell(row[0])}**"]
        lines.extend(
            f"- {label_of(column)}: {_cell(value, column)}"
            for column, value in zip(columns[1:], row[1:])
        )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# A narration that refuses is worse than no narration: the query already ran
# and the numbers are on screen, so "the data is insufficient" reads like a
# broken app. These are the shapes that refusal takes; when one appears the
# app keeps the numbers and drops the words.
REFUSAL = re.compile(
    r"insufficient|not enough (data|information)|no (relevant )?data|cannot (answer|determine|compute)"
    r"|unable to (answer|determine)|(data|information) (is|are) missing|request the latest"
    r"|(provide|share|upload) (the |a )?(latest |full |complete )?(report|data|figures|file)"
    r"|consult (the |your )?(accountant|accounting|finance)|from the accounting department",
    re.I,
)


def headline_facts(columns: list[str], rows: list[tuple], limit: int = 3) -> str:
    """
    The answer's first line, computed from the rows themselves.

    The model phrases the answer, but the number a client reads first must not
    depend on the model choosing to give it. Each of the first rows is written
    out with its label and its figures, in rand, straight from the result set.
    """
    if not columns or not rows:
        return ""
    label = columns[0]
    figures = [i for i, name in enumerate(columns) if i > 0]
    lines = []
    for row in rows[:limit]:
        parts = []
        for index in figures:
            name = columns[index]
            value = row[index]
            if value is None:
                continue
            if re.search(r"_zar$|_total$|profit|revenue|spend|value|cost", name) and isinstance(value, (int, float)):
                parts.append(f"{label_of(name).lower()} {zar(value)}")
            else:
                parts.append(f"{label_of(name).lower()} {_cell(value)}")
        if parts:
            lines.append(f"**{_cell(row[0])}** — " + ", ".join(parts))
        else:
            lines.append(f"**{_cell(row[0])}**")
    head = "\n".join(lines)
    if len(rows) > limit:
        head += f"\n\n({len(rows)} rows in total; the first {limit} are above, all of them are in the table.)"
    return head


async def one_query_answer(db_path: pathlib.Path, question: str,
                           narrow: bool = False) -> str | None:
    """
    Answer a typed question with two model calls: one SELECT, one narration.

    Lumen's coordinator plans, writes SQL, runs it and narrates in four or five
    calls, and a free tier runs out in the middle of that. This path asks for
    one query against the schema, runs it here, and asks for two to four
    sentences about the rows that came back. It is the fallback for a typed
    question, so a spent planner can never leave a client with "restate your
    request".
    """
    llm = build_llm()

    # The suburb filter offers what the job cards actually contain. This runs
    # outside the page session, where there is no ``state``, so it opens its
    # own connection - reading it off the session was what made every fallback
    # answer die with a NameError and leave the chat blank.
    try:
        con = duckdb.connect(str(db_path))
        try:
            SUBURBS[:] = ["All suburbs"] + [
                row[0] for row in con.execute(
                    "SELECT DISTINCT suburb FROM jobs_cost_profit ORDER BY suburb"
                ).fetchall()
            ]
        finally:
            con.close()
    except Exception as exc:  # pragma: no cover - data shape
        logger.warning("could not read the suburb list: %s", scrubbed(exc))
    if llm is None or not question.strip():
        return None
    schema, _allowed = cached_schema(db_path)
    system = SQL_SYSTEM.format(schema=schema)
    messages = [{"role": "user", "content": question}]

    columns: list[str] = []
    rows: list[tuple] = []
    error = "no query"
    for attempt in range(2):
        try:
            reply = await llm.invoke(messages, system=system)
        except Exception:
            return None
        # Groq hands back a ChatCompletion object, not a string. Stringifying it
        # puts the whole object in the "SQL" and the parser dies on the tail.
        reply_text = text_of(reply)
        sql = safe_sql(reply_text)
        if sql is None:
            error = "the reply was not a single SELECT statement"
            logger.warning("one-query: reply was not one SELECT: %s", reply_text[:200])
        else:
            columns, rows, error = _run_sql(db_path, sql)
            if error is None:
                logger.info("one-query: %d rows, %d columns", len(rows), len(columns))
                break
            logger.warning("one-query SQL failed (%s): %s", error, sql[:200])
        system = SQL_SYSTEM.format(schema=schema) + (
            f"\nThe previous attempt failed: {error}\nWrite a corrected query."
        )
    if error is not None:
        logger.warning("one-query gave up after two attempts: %s", error)
        return None

    table = rows_markdown(columns, rows, narrow=narrow)
    facts = headline_facts(columns, rows)
    payload = (
        f"Question: {question}\n\n"
        f"Rows returned ({len(rows)}):\n{table}"
    )
    try:
        narration = await llm.invoke([{"role": "user", "content": payload}], system=NARRATE_SYSTEM)
    except Exception:
        narration = ""
    text = text_of(narration).strip()
    # The numbers come first and come from the rows. The model's words follow,
    # and are dropped when they refuse the data that is already on screen - a
    # refusal under a correct table is worse than no commentary at all.
    if text and REFUSAL.search(text):
        logger.warning("dropped a narration that refused its own rows: %s", text[:120])
        text = ""
    if not columns:
        return None
    opening = facts or text or "The query returned no rows for that question."
    if not facts and not text:
        logger.warning("one-query: no narration, answering from the rows alone")
    body = f"{opening}\n\n{text}" if (facts and text) else opening
    # Say which free provider answered. Lumen stamps only the messages it
    # makes itself, and this answer is written here, so the line goes in the
    # text: every answer then says what produced it.
    answered_by = getattr(llm, "_resolved_model", None) or "the free model chain"
    return f"{body}\n\n{table}\n\n```sql\n{sql}\n```\n\n*Answered by {answered_by}*"


PLANNER_ERROR_CARD = re.compile(
    r"planner could not settle|could not settle on a plan|please restate your request",
    re.I,
)


def clear_planner_card(explorer, interface) -> None:
    """
    Take the planner's checklist card out of a chat that recovered.

    The coordinator streams a Card into the chat at the start of planning and
    writes its failure into that card's title - "Planner could not settle on a
    plan of action ... restate your request" - then raises. The two-call path
    answers the same question, so the card is hidden rather than left above a
    correct answer, where it reads as a fault. It is not a chat message, which
    is why filtering messages never caught it.
    """
    try:
        coordinator = getattr(explorer, "_coordinator", None)
        layout = getattr(coordinator, "steps_layout", None)
        if layout is None:
            return
        layout.visible = False
        # The streamed card keeps its own icon and timestamp in the chat, so the
        # message that carries it goes too, leaving nothing where it stood.
        kept = [obj for obj in list(interface.objects) if getattr(obj, "object", None) is not layout]
        if len(kept) != len(interface.objects):
            interface.objects = kept
    except Exception as exc:  # pragma: no cover - UI shape
        logger.warning("could not clear the planner card: %s", scrubbed(exc))


def stamp_last_answer(interface, llm) -> None:
    """
    Put the provider line under the last answer, whichever path wrote it.

    The two-call path stamps its own text, but an answer that came back through
    Lumen's planner is written by lumen, and its footer stamp only appears when
    the model was resolved before the message was made. So the last answer is
    stamped here too, once, whatever produced it.
    """
    label = (
        getattr(llm, "_resolved_model", None)
        or _LLM_CACHE.get("model")
        or "the free model chain"
    )
    try:
        for obj in reversed(list(interface.objects)):
            text = getattr(obj, "object", None)
            if not isinstance(text, str) or not text.strip():
                continue
            user = getattr(obj, "user", None)
            if user is not None and str(user) not in ("Lumen", "Assistant"):
                return
            if "Answered by" in text:
                return
            obj.object = f"{text.rstrip()}\n\n*Answered by {label}*"
            return
    except Exception as exc:  # pragma: no cover - UI shape
        logger.warning("could not stamp the answer: %s", scrubbed(exc))


def drop_planner_errors(interface) -> None:
    """
    Remove the planner's failure card from a chat that recovered.

    The coordinator writes "Planner could not settle on a plan of action"
    before it raises, and the two-call path then answers the same question
    correctly. Leaving that card above a good answer reads as a broken app, so
    it is taken out of the conversation instead of collapsed or greyed.
    """
    try:
        kept = [
            obj for obj in list(interface.objects)
            if not (
                isinstance(getattr(obj, "object", None), str)
                and PLANNER_ERROR_CARD.search(obj.object)
            )
        ]
        if len(kept) != len(interface.objects):
            interface.objects = kept
    except Exception as exc:  # pragma: no cover - UI shape
        logger.warning("could not drop the planner card: %s", scrubbed(exc))


class TradesChatAgent(ChatAgent):
    """
    Narrative agent with a guard.

    The model may phrase the answer, but it may not name a column that does not
    exist. The prompt carries the real schema; if the model still writes a name
    that is not in it, the streamed answer is swapped for the deterministic one
    the app renders from v_data_gaps, so an invented column can never reach the
    screen.
    """

    template_overrides = {"main": {"instructions": HOUSE_RULES + GAP_RULES}}

    allowed_names: set[str] = set()
    fallback_answer: str = ""

    async def respond(self, messages, context, step_title=None):
        interface = self.interface
        # Buffer the answer instead of streaming it, so an invented column name
        # is caught before anything is painted.
        self.interface = None
        try:
            message = await super().respond(messages, context, step_title)
        finally:
            self.interface = interface
        objects, outputs = message
        text = outputs.get("chat") or ""
        bad = invented_names(text, self.allowed_names)
        if bad:
            text = self.fallback_answer or text
            outputs["chat"] = text
        if interface is not None:
            width = getattr(self, "_max_width", None)
            shown = interface.send(text, user=self.user, **({"max_width": width} if width else {}))
            objects = [shown]
        elif objects:
            objects[0].object = text
        return objects, outputs


class ViewportProbe(JSComponent):
    """
    Report the browser's inner width to Python.

    Lumen's explorer is a horizontal split built inside a shadow root, so a
    stylesheet cannot restyle it into a stacked phone layout. The width is read
    here instead, before the explorer is built, and the app then builds a
    vertical split for a phone. Nothing is guessed from the user agent.
    """

    width = param.Integer(default=0, doc="Browser window inner width in CSS pixels.")

    _esm = """
export function render({ model, el }) {
  el.style.display = "none";
  const report = () => { model.width = window.innerWidth; };
  report();
  window.addEventListener("resize", () => report());
}
"""


class TradesExplorer(ExplorerUI):
    """
    Lumen's explorer, with the chat/output split built the way this screen needs it.

    Lumen builds a horizontal split (chat beside the table) inside a shadow root,
    which a stylesheet cannot restyle. On a phone that leaves the answer in a
    sliver of a column, so for a narrow screen the same two panes are built as a
    vertical split: the answer full width, the SQL and table underneath it.
    """

    narrow = param.Boolean(default=False, doc="Build the split vertically for a phone.")

    db_path = param.String(default="", doc="The session database the app answers starter questions from.")

    gap_answer = param.String(default="", doc="""
        The gap answer the app renders itself, used when a question asks what the
        records cannot prove.""")

    async def _chat_invoke(self, messages, user, instance):
        """
        Answer "what is missing" questions from the views, not from the model.

        The fourth starter question is the one a model gets wrong: it invents a
        column (a run asked for an ``ltv`` column that does not exist and the
        plan died on invalid SQL). Its answer has to be exact, so the app answers
        it from v_data_gaps and v_channel_roas_vs_margin and never sends it to the model.
        Every other question goes through Lumen as normal.
        """
        text = messages if isinstance(messages, str) else ""
        if self.db_path:
            answer = starter_answer(pathlib.Path(self.db_path), text, narrow=self.narrow)
            if answer:
                instance.send(answer, user="Lumen", respond=False)
                return
        if self.gap_answer and GAP_QUESTION.search(text):
            instance.send(self.gap_answer, user="Lumen", respond=False)
            return
        # The coordinator writes "Planner could not settle ... restate your
        # request" and then raises. That card is an internal fault report, not
        # an answer, and the two-call path answers the same question below it.
        # It is stopped at the door rather than removed afterwards: a message
        # that was never sent cannot flash up, and timing cannot let it through.
        original_send = instance.send

        def send_without_fault_cards(value, **kwargs):
            text = value if isinstance(value, str) else getattr(value, "object", "")
            if isinstance(text, str) and PLANNER_ERROR_CARD.search(text):
                logger.warning("dropped an internal error card: %s", text[:80])
                return None
            return original_send(value, **kwargs)

        instance.send = send_without_fault_cards
        try:
            result = await super()._chat_invoke(messages, user, instance)
        except Exception as exc:
            instance.send = original_send
            logger.warning("planner path failed: %s", scrubbed(exc))
            # Lumen's planner or its provider gave up. Answer the question the
            # short way - one SELECT, one narration - rather than showing a
            # refusal that reads like a broken app.
            # The fault card comes out first, before the retry runs: it must
            # never sit above the answer while a second attempt is still on its
            # way, which is exactly what a two-minute wait looked like.
            clear_planner_card(self, instance)
            drop_planner_errors(instance)
            answer = (
                await one_query_answer(pathlib.Path(self.db_path), text, narrow=self.narrow)
                if self.db_path else None
            )
            if not answer:
                clear_planner_card(self, instance)
                drop_planner_errors(instance)
            instance.send(answer or BUSY_LINE, user="Lumen", respond=False)
            return
        else:
            instance.send = original_send
            stamp_last_answer(instance, self.llm)
            return result

    def _render_main(self):
        main = super()._render_main()
        if self.narrow:
            self._split = Split(
                self.interface,
                self._output,
                orientation="vertical",
                collapsed=None,
                expanded_sizes=(58, 42),
                collapse_threshold=15,
                show_buttons=True,
                # A vertical split needs a height to divide; on a phone the page
                # scrolls, with the answer on top and the table beneath it.
                height=1080,
                sizing_mode="stretch_width",
            )
        return main


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def zar(value: float | int | None, cents: bool = False) -> str:
    """Format a number the way a South African contractor writes it: R 12 450."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "R 0"
    if cents:
        return f"R {value:,.2f}".replace(",", " ")
    return f"R {round(value):,}".replace(",", " ")


GROQ_CANDIDATES = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")

# A probe has to look like the traffic it is predicting. A one-token ping is
# answered by models that then fail a real request, which is how the app once
# chose a provider that could not answer a single question.
PROBE_PROMPT = "Reply with the single word: ready"


def _groq_answers(api_key: str, model: str) -> bool:
    """
    One tiny request: does this model actually answer on this key right now?

    A 200 is not enough. A reasoning model can spend the whole output budget on
    its thoughts and come back with empty content, which passes a status check
    and then fails a real call, so the probe requires words back.
    """
    import requests

    try:
        probe = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "max_tokens": 128,
                  "messages": [{"role": "user", "content": PROBE_PROMPT}]},
            timeout=15,
        )
    except Exception:  # pragma: no cover - network
        return False
    if probe.status_code != 200:
        return False
    try:
        choices = probe.json().get("choices") or []
        content = (choices[0].get("message") or {}).get("content") or ""
    except Exception:  # pragma: no cover - unexpected body
        return False
    return bool(str(content).strip())


def _model_for_free_tier(api_key: str) -> str | None:
    """
    Pick a Groq model that answers right now, largest free model first.

    A model can be listed and still be out of quota: Groq's free tier caps
    requests per day per model, so ``gpt-oss-120b`` returns 429 while
    ``gpt-oss-20b`` is still fine. Listing alone is therefore not enough - each
    candidate is probed with one tiny request and the first that answers wins.
    That is what keeps the questions on the PRD's provider instead of silently
    falling through to the slower backup.
    """
    preferred = os.environ.get("GROQ_MODEL")
    if preferred:
        return preferred
    for candidate in GROQ_CANDIDATES:
        if _groq_answers(api_key, candidate):
            return candidate
    return None


_LLM_CACHE: dict[str, object] = {}


OPENROUTER_FREE_MODELS = (
    "z-ai/glm-5.3:free",
    "~recursive/flint-latest:free",
    "nvidia/nemotron-3.5-lightning:free",
)


def _openrouter_answers(api_key: str, model: str) -> bool:
    """One tiny request against OpenRouter: does this free model answer now?"""
    import requests

    try:
        probe = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "max_tokens": 64,
                  "messages": [{"role": "user", "content": PROBE_PROMPT}]},
            timeout=15,
        )
    except Exception:  # pragma: no cover - network
        return False
    if probe.status_code != 200:
        return False
    try:
        choices = probe.json().get("choices") or []
        content = (choices[0].get("message") or {}).get("content") or ""
    except Exception:  # pragma: no cover - unexpected body
        return False
    return bool(str(content).strip())


def _openrouter_model(api_key: str) -> str | None:
    """
    Pick a free OpenRouter model that still answers.

    OpenRouter's free tier changes weekly: models get deprecated (404) or rate
    limited (429) without notice, so the chain is probed rather than hardcoded.
    """
    preferred = os.environ.get("OPENROUTER_MODEL")
    candidates = (preferred,) + OPENROUTER_FREE_MODELS if preferred else OPENROUTER_FREE_MODELS
    for candidate in candidates:
        if candidate and _openrouter_answers(api_key, candidate):
            return candidate
    return None


# Probed on 1 Jan 2027 against this key: gemini-3.8-flash answers but its free
# tier is 20 requests a day per model and was spent, 3.6-flash returns 503, and
# gemini-3.1-flash-lite answers every time. Lumen sends thinking_budget=0, which
# the *-flash-lite-latest aliases and 3.5-flash-lite reject with a 400, so only
# models that take that setting are listed. Lite first: it is the one with room
# left on a free key, and the flash models are fallbacks for when it caps.
GOOGLE_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)


def _google_answers(api_key: str, model: str) -> bool:
    """
    One tiny request against Google AI Studio: does this model answer now?

    The probe looks like the traffic it predicts: lumen sends
    ``thinking_budget=0``, so the probe sends it too, and a model that rejects
    that setting fails here instead of on a client's question. A 200 alone is
    not enough either - a thinking model can spend the whole output budget on
    thoughts and return a candidate with no text, which passes a status check
    and then fails the real call. So the probe asks for a word and requires one
    back.
    """
    import requests

    try:
        probe = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": api_key},
            json={"contents": [{"parts": [{"text": PROBE_PROMPT}]}],
                  "generationConfig": {"maxOutputTokens": 64,
                                       "thinkingConfig": {"thinkingBudget": 0}}},
            timeout=15,
        )
    except Exception:  # pragma: no cover - network
        return False
    if probe.status_code != 200:
        return False
    try:
        candidates = probe.json().get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or []
    except Exception:  # pragma: no cover - unexpected body
        return False
    return any((part.get("text") or "").strip() for part in parts)


def _google_chain(api_key: str) -> list[tuple[str, object, object]]:
    """
    One chain entry per Google model, the ones answering now first.

    A free Google key caps each model separately, so a cap on one model has to
    move the question to the next model rather than end it. The order is fixed
    and nothing is probed here: a probe is a live request with a timeout, and
    running four of them while the page is being built is what left the chat
    dead on a cold start. The failover demotes a capped model on the first
    question instead, and the reprobe puts it back once its cap resets.
    """
    preferred = os.environ.get("GOOGLE_MODEL")
    candidates = list(dict.fromkeys(([preferred] if preferred else []) + list(GOOGLE_MODELS)))
    chain: list[tuple[str, object, object]] = []
    for model in candidates:
        try:
            llm = Google(api_key=api_key, model_kwargs={"default": {"model": model}})
        except Exception:  # pragma: no cover - provider library
            continue
        chain.append((
            f"google:{model}",
            llm,
            lambda key=api_key, name=model: _google_answers(key, name),
        ))
    return chain



# Errors a different provider cannot fix: a bug in our own code, not the model.
HOPELESS_ERRORS = (
    AttributeError, ImportError, KeyError, MemoryError, NameError,
    NotImplementedError, SyntaxError, TypeError,
)

# A demoted provider is probed again after this long, so a daily cap that
# resets puts the fast provider back in front without a restart.
REPROBE_SECONDS = 600

# How many times one provider is tried for a rate limit, and how long to wait.
RATE_LIMIT_ATTEMPTS = 2
RATE_LIMIT_BACKOFF = 2.0


RATE_LIMIT = re.compile(r"429|rate limit|rate_limit|quota|too many requests|resource_exhausted", re.I)


def is_rate_limit(exc: BaseException) -> bool:
    """Is this provider telling us to slow down rather than to go away?"""
    if getattr(exc, "status_code", None) == 429:
        return True
    return bool(RATE_LIMIT.search(f"{type(exc).__name__}: {exc}"))


def worth_another_provider(exc: BaseException) -> bool:
    """
    Could a different provider answer where this one just failed?

    A rate limit, a timeout, a dropped connection, a rejected key, a model that
    was retired or an empty structured answer are all things another provider
    gets past. A TypeError or a KeyError is our own bug and is raised as it is.
    """
    return not isinstance(exc, HOPELESS_ERRORS)


class FailoverLlm(Llm):
    """
    The free provider chain, with a failover that happens inside a question.

    Each entry is a whole provider - Groq, Google AI Studio, OpenRouter - on a
    free key from his vault. A startup probe orders them, but a probe only
    proves a provider answered a second ago: Groq's free tier can run out
    between one question and the next. So every call is attempted on the
    provider that answered last, and a 429, a timeout, a dropped connection or
    a rejected key moves that same call to the next provider instead of ending
    the question. The provider that answered is written to ``_resolved_model``,
    which is the name Lumen stamps under the answer, and to the default model in
    ``model_kwargs``, so nothing downstream reports a provider that did not run.
    """

    display_name = param.String(default="Free model chain", constant=True)

    def __init__(self, providers, **params):
        """``providers`` is ``[(label, llm, probe), ...]`` in preference order."""
        params.setdefault("model_kwargs", {"default": {"model": providers[0][0]}})
        super().__init__(**params)
        self._providers = list(providers)
        self._order = list(range(len(self._providers)))
        self._failed_at: dict[int, float] = {}

    # -- ordering -----------------------------------------------------------
    def _chain(self) -> list[tuple[int, str, object, object]]:
        return [(index, *self._providers[index]) for index in list(self._order)]

    def _promote(self, index: int) -> None:
        if index in self._order:
            self._order.remove(index)
        self._order.insert(0, index)

    def _demote(self, index: int) -> None:
        if index in self._order:
            self._order.remove(index)
        self._order.append(index)
        self._failed_at[index] = time.monotonic()

    def _record(self, index: int) -> None:
        """Name the provider that answered, in the stamp and in model_kwargs."""
        label, llm, _probe = self._providers[index]
        model = getattr(llm, "_resolved_model", None) or label.split(":", 1)[-1]
        # The stamp names the provider too: "openai/gpt-oss-120b" reads as
        # OpenAI when it was Groq that answered, and "gemini-3.1-flash-lite"
        # does not say Google. model_kwargs keeps the bare model name, because
        # that is what the provider client is sent.
        self._resolved_model = label
        self.model_kwargs = {"default": {"model": model}}

    async def _reprobe(self) -> None:
        """Put a demoted provider back in front once it answers a probe again."""
        now = time.monotonic()
        for index in list(self._order[1:]):
            # Only a provider that has actually failed is due a probe. Using a
            # default timestamp here would make every provider look overdue on
            # a machine that has been up for more than ten minutes.
            failed_at = self._failed_at.get(index)
            if failed_at is None or now - failed_at < REPROBE_SECONDS:
                continue
            _label, _llm, probe = self._providers[index]
            try:
                back = bool(await asyncio.to_thread(probe))
            except Exception:  # pragma: no cover - probe is a network call
                back = False
            if back:
                self._failed_at.pop(index, None)
                self._promote(index)

    @staticmethod
    def _spec_for(llm, model_spec):
        """A model key the provider actually has; anything else is its default."""
        if isinstance(model_spec, dict):
            return "default"
        return model_spec if model_spec in getattr(llm, "model_kwargs", {}) else "default"

    def _exhausted(self, last: BaseException | None) -> RuntimeError:
        names = ", ".join(label for _i, label, _l, _p in self._chain())
        error = RuntimeError(
            f"Every free provider failed on this question ({names}). "
            f"The last error was: {last}"
        )
        error.__cause__ = last
        return error

    # -- the two call paths -------------------------------------------------
    async def invoke(
        self,
        messages,
        system: str = "",
        response_model=None,
        allow_partial: bool = False,
        model_spec="default",
        tools=None,
        submit_tool=None,
        **input_kwargs,
    ):
        await self._reprobe()
        last: BaseException | None = None
        for index, _label, llm, _probe in self._chain():
            for attempt in range(RATE_LIMIT_ATTEMPTS):
                try:
                    output = await llm.invoke(
                        messages,
                        system=system,
                        response_model=response_model,
                        allow_partial=allow_partial,
                        model_spec=self._spec_for(llm, model_spec),
                        tools=tools,
                        submit_tool=submit_tool,
                        **input_kwargs,
                    )
                except Exception as exc:
                    if not worth_another_provider(exc):
                        raise
                    logger.warning("provider %s failed: %s", _label, scrubbed(exc))
                    # A per-minute limit clears in seconds; a daily cap does not.
                    # One short wait is worth it before spending another
                    # provider's quota on the same question.
                    if is_rate_limit(exc) and attempt + 1 < RATE_LIMIT_ATTEMPTS:
                        await asyncio.sleep(RATE_LIMIT_BACKOFF * (attempt + 1))
                        continue
                    self._demote(index)
                    last = exc
                    break
                self._record(index)
                self._promote(index)
                return text_of(output)
        raise self._exhausted(last)

    async def stream(
        self,
        messages,
        system: str = "",
        response_model=None,
        field=None,
        model_spec="default",
        tools=None,
        **kwargs,
    ):
        """
        Stream from one provider, buffered so a failure cannot mix two answers.

        A half-streamed plan cannot be resumed on another provider: the consumer
        has already painted the first provider's words. So each provider's
        chunks are held until that provider finishes, and only then handed on.
        The plan therefore arrives whole instead of in pieces, which is the
        price of never showing a checklist built from two different models.
        """
        await self._reprobe()
        last: BaseException | None = None
        for index, _label, llm, _probe in self._chain():
            for attempt in range(RATE_LIMIT_ATTEMPTS):
                chunks = []
                try:
                    async for chunk in llm.stream(
                        messages=messages,
                        system=system,
                        response_model=response_model,
                        field=field,
                        model_spec=self._spec_for(llm, model_spec),
                        tools=tools,
                        **kwargs,
                    ):
                        chunks.append(chunk)
                except Exception as exc:
                    if not worth_another_provider(exc):
                        raise
                    logger.warning("provider %s failed: %s", _label, scrubbed(exc))
                    if is_rate_limit(exc) and attempt + 1 < RATE_LIMIT_ATTEMPTS:
                        await asyncio.sleep(RATE_LIMIT_BACKOFF * (attempt + 1))
                        continue
                    self._demote(index)
                    last = exc
                    break
                self._record(index)
                self._promote(index)
                for chunk in chunks:
                    yield chunk if isinstance(chunk, str) else text_of(chunk)
                return
        # A provider can answer a plain call and still fail a streamed one, and
        # lumen's planner streams its plan. Ending the question there would send
        # a working app to the busy line, so the same call is made once without
        # streaming and its answer is handed over in one piece.
        try:
            output = await self.invoke(
                messages, system=system, response_model=response_model,
                model_spec=model_spec, tools=tools,
            )
        except Exception as exc:
            raise self._exhausted(last or exc) from exc
        yield text_of(output)


async def _self_test_async(providers) -> None:
    """
    Ask every provider one plain question and log what came back.

    The chain swallows each provider's failure so a question can fail over, and
    that also hides why. This runs once per process, in its own thread, so the
    startup logs say which provider answered and what the ones that did not
    actually said.
    """
    for label, llm, _probe in providers:
        try:
            out = await llm.invoke(
                [{"role": "user", "content": "Reply with the single word: ready"}], system=""
            )
            logger.warning("self-test %s -> %r", label, None if out is None else str(out)[:200])
        except Exception as exc:
            logger.warning("self-test %s -> %s", label, scrubbed(exc))


def _start_self_test(providers) -> None:
    """Run the provider self-test off the request path, once per process."""
    import threading

    def run() -> None:
        try:
            asyncio.run(_self_test_async(providers))
        except Exception as exc:  # pragma: no cover - diagnostics only
            logger.warning("self-test crashed: %s", scrubbed(exc))

    threading.Thread(target=run, name="llm-self-test", daemon=True).start()


def build_llm():
    """
    The free model chain: Groq, then Google AI Studio, then OpenRouter.

    The chain is built from the keys alone, with no live request: every
    provider that has a key goes in, in the order that answered last. Probing
    at build time blocked the server loop for a minute or more on a cold start,
    which made the chat look dead and restarted the free instance. The first
    question now pays that cost, and the failover demotes a capped provider
    from there on. Every key comes from his vault; nothing here signs up for
    anything and nothing costs money.
    """
    if "llm" in _LLM_CACHE:
        return _LLM_CACHE["llm"]

    providers: list[tuple[str, object, object]] = []

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        # No probe here: GROQ_MODEL if it is set, else the largest free model.
        # A capped model demotes itself on the first question it fails.
        model = os.environ.get("GROQ_MODEL") or GROQ_CANDIDATES[0]
        try:
            providers.append((
                f"groq:{model}",
                Groq(api_key=groq_key, model_kwargs={"default": {"model": model}}),
                lambda key=groq_key, name=model: _groq_answers(key, name),
            ))
        except Exception:  # pragma: no cover - provider library
            pass

    google_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if google_key:
        providers.extend(_google_chain(google_key))

    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        model = os.environ.get("OPENROUTER_MODEL") or OPENROUTER_FREE_MODELS[0]
        try:
            providers.append((
                f"openrouter:{model}",
                OpenRouter(api_key=openrouter_key, model_kwargs={"default": {"model": model}}),
                lambda key=openrouter_key, name=model: _openrouter_answers(key, name),
            ))
        except Exception:  # pragma: no cover - provider library
            pass

    if not providers:
        return None

    logger.warning("free model chain: %s", ", ".join(label for label, _l, _p in providers))
    chain = FailoverLlm(providers)
    _LLM_CACHE["model"] = providers[0][0]
    _LLM_CACHE["llm"] = chain
    return chain


def build_source(db_path: pathlib.Path) -> DuckDBSource:
    """Point Lumen at the analytical views and the three base tables."""
    tables = [
        "jobs_cost_profit", "inquiries", "marketing_spend",
        "v_suburb_profitability", "v_channel_roas_vs_margin", "v_stalled_quotes",
        "v_kpi", "v_data_gaps",
    ]
    return DuckDBSource(uri=str(db_path), read_only=False, tables=tables)


def data_gap_context(db_path: pathlib.Path) -> dict:
    """
    Hand Lumen the gap rows as context.

    The "should I cancel the flyers" question is the one a model gets wrong when
    it has to go looking: it invents column names, or it calls a channel with no
    tracking a bad channel. The rows of v_data_gaps and v_channel_roas_vs_margin
    are cheap to compute, so they are passed in as context for every question.
    """
    con = duckdb.connect(str(db_path))
    try:
        gaps = con.execute("SELECT gap, records, value_zar FROM v_data_gaps").fetchall()
        channels = con.execute(
            "SELECT channel, spend_zar, inquiries, revenue_zar, net_profit_zar, "
            "profit_after_spend_zar, tracking_flag "
            "FROM v_channel_roas_vs_margin ORDER BY profit_after_spend_zar"
        ).fetchall()
    finally:
        con.close()
    gap_text = "\n".join(
        f"- {gap}: {records} records, value R {value:,.0f}" if value is not None else f"- {gap}: {records} records"
        for gap, records, value in gaps
    )
    channel_text = "\n".join(
        f"- {channel} ({flag}): spend R {spend:,.0f}, {leads} enquiries, revenue R {revenue:,.0f}, "
        f"net profit R {profit:,.0f}, after spend R {after:,.0f}"
        for channel, spend, leads, revenue, profit, after, flag in channels
    )
    return {
        "contractor_data_gaps": f"Rows of v_data_gaps (what the records cannot show):\n{gap_text}",
        "contractor_channel_margin": f"Rows of v_channel_roas_vs_margin (spend against true net profit):\n{channel_text}",
    }


def schema_text(db_path: pathlib.Path) -> tuple[str, set[str]]:
    """
    The exact tables, views and columns, read from the database itself.

    This is handed to the agents in their prompt so the model is copying real
    names instead of guessing at them, and it is the allow-list the guard in
    TradesChatAgent checks an answer against.
    """
    # Same configuration as the session connection (read-write): DuckDB refuses
    # two connections to one file that disagree on read-only.
    con = duckdb.connect(str(db_path))
    try:
        rows = con.execute("""
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'main'
            ORDER BY table_name, ordinal_position
        """).fetchall()
    finally:
        con.close()
    columns: dict[str, list[str]] = {}
    allowed: set[str] = set()
    for table, column in rows:
        columns.setdefault(table, []).append(column)
        allowed.add(table.lower())
        allowed.add(column.lower())
    lines = "\n".join(f"- {table}({', '.join(cols)})" for table, cols in sorted(columns.items()))
    return (
        "\nTHE ONLY TABLES, VIEWS AND COLUMNS THAT EXIST "
        "(copy these names exactly; a name not on this list does not exist):\n" + lines,
        allowed,
    )


# --------------------------------------------------------------------------- #
# the four starter questions, answered by the app itself
# --------------------------------------------------------------------------- #
# The four buttons are the first thing a stranger clicks, so they must not
# depend on a planner that can refuse or a model that can invent. Each one is
# answered from the same views the dashboard uses, in the same words a person
# would use, and the open chat box stays the model's job.
STARTER_PATTERNS = (
    (re.compile(r"no.?call.?out|call.?out fee", re.IGNORECASE), "no_callout_losses"),
    (re.compile(r"google ads vs|snupit|bark|revenue collected", re.IGNORECASE), "channels"),
    (re.compile(r"pending quotes|jojo|coc|sitting in pending", re.IGNORECASE), "stalled"),
    (re.compile(r"estate flyers|flyer|cancel", re.IGNORECASE), "flyers"),
)


def _answer_block(heading: str, intro: str, columns: list[str], rows: list[tuple],
                  narrow: bool, footer: str = "") -> str:
    """One starter answer: the heading, the reason, the rows, the next action."""
    table = rows_stacked(columns, rows) if narrow else rows_markdown(columns, rows)
    parts = [f"### {heading}", intro]
    if table:
        parts.append(table)
    if footer:
        parts.append(footer)
    return "\n\n".join(part for part in parts if part)


def _starter_no_callout(con, narrow: bool) -> str:
    rows = con.execute("""
        SELECT j.suburb,
               COUNT(*) AS jobs,
               ROUND(SUM(j.net_profit_zar), 2) AS net_profit_zar,
               ROUND(MIN(j.net_profit_zar), 2) AS worst_job_zar
        FROM jobs_cost_profit j
        JOIN inquiries i USING (inquiry_id)
        WHERE i.callout_fee_charged = '0_NoCallout' AND j.net_profit_zar < 0
        GROUP BY j.suburb
        ORDER BY net_profit_zar ASC
    """).fetchall()
    if not rows:
        return _answer_block(
            "No-callout jobs that lost money",
            "No job card in this window lost money on a waived call-out fee.",
            [], [], narrow,
        )
    total = round(sum(row[2] for row in rows), 2)
    worst = min(rows, key=lambda row: row[2])
    return _answer_block(
        "No-callout jobs that lost money",
        f"{sum(row[1] for row in rows)} jobs invoiced at R 0 lost {zar(abs(total))} once two hours of "
        f"labour, parts and fuel came off. The worst is {worst[0]} at {zar(worst[2])} on a single job.",
        ["suburb", "jobs", "net_profit_zar", "worst_job_zar"],
        rows, narrow,
        "Monday: charge the R499 assessment in Midrand and Centurion, or stop sending a van there "
        "for a call-out that is free.",
    )


def _starter_channels(con, narrow: bool) -> str:
    rows = con.execute("""
        SELECT channel, spend_zar, inquiries, revenue_zar, net_profit_zar, profit_after_spend_zar
        FROM v_channel_roas_vs_margin
        ORDER BY profit_after_spend_zar DESC
    """).fetchall()
    best = rows[0] if rows else None
    footer = (
        f"Monday: put the next rand of ad spend behind {best[0]}, the only channel whose net profit "
        f"still beats its spend ({zar(best[5])} after spend)."
        if best and best[5] and best[5] > 0
        else "Monday: cut the channel with the worst net profit after spend before adding any new budget."
    )
    return _answer_block(
        "Revenue collected vs. true net profit, by channel",
        "Invoiced revenue is what the client was billed. Net profit is what is left after parts, "
        "labour and fuel. Spend comes off that, and only then is a channel worth what it costs.",
        ["channel", "spend_zar", "inquiries", "revenue_zar", "net_profit_zar", "profit_after_spend_zar"],
        rows, narrow, footer,
    )


def _starter_stalled(con, narrow: bool) -> str:
    rows = con.execute("""
        SELECT inquiry_id, suburb, service_type, quoted_value_zar, days_pending
        FROM v_stalled_quotes
        WHERE service_type IN ('JoJo_5000L_Backup', 'Electrical_COC')
        ORDER BY quoted_value_zar DESC
    """).fetchall()
    total = round(sum(row[3] for row in rows), 2)
    return _answer_block(
        "Pending quotes over 5 days: JoJo tanks and COCs",
        f"{len(rows)} quotes worth {zar(total)} are still pending after five days. The biggest is "
        f"{zar(rows[0][3]) if rows else zar(0)} in {rows[0][1] if rows else 'no suburb'}.",
        ["inquiry_id", "suburb", "service_type", "quoted_value_zar", "days_pending"],
        rows, narrow,
        "Monday: call the three biggest of these today. A quote older than five days is a job "
        "somebody else is quoting for.",
    )


def _starter_flyers(con, narrow: bool) -> str:
    rows = con.execute("""
        SELECT channel, spend_zar, inquiries, revenue_zar, net_profit_zar, tracking_flag
        FROM v_channel_roas_vs_margin
        WHERE channel = 'Estate_Flyers'
    """).fetchall()
    gaps = con.execute(
        "SELECT gap, records, value_zar FROM v_data_gaps "
        "WHERE gap LIKE 'channels that spent%'"
    ).fetchall()
    spend = rows[0][1] if rows else 0
    return _answer_block(
        "Should the estate flyers be cancelled?",
        f"The flyers spent {zar(spend)} and produced no tracked enquiry at all. That is a "
        "measurement gap, not proof the flyers failed: nothing in this data can tell a flyer "
        "lead from a referral, because the flyer has no phone number or keyword of its own.",
        ["channel", "spend_zar", "inquiries", "revenue_zar", "net_profit_zar", "tracking_flag"],
        rows, narrow,
        "Monday: put a unique phone number or WhatsApp keyword on the flyer and run it for four "
        "weeks before deciding. Cancelling now would cut a channel nobody has measured.",
    )


def starter_answer(db_path: pathlib.Path, text: str, narrow: bool = False) -> str | None:
    """
    Answer a starter question from the views, or return None for a typed question.

    The four buttons are the first thing a stranger clicks, so they must not
    depend on a planner that can refuse or a model that can invent a column.
    """
    question = text or ""
    kind = None
    for pattern, name in STARTER_PATTERNS:
        if pattern.search(question):
            kind = name
            break
    if kind is None:
        return None
    con = duckdb.connect(str(db_path))
    try:
        if kind == "no_callout_losses":
            return _starter_no_callout(con, narrow)
        if kind == "channels":
            return _starter_channels(con, narrow)
        if kind == "stalled":
            return _starter_stalled(con, narrow)
        return _starter_flyers(con, narrow)
    finally:
        con.close()


def gaps_markdown(db_path: pathlib.Path) -> str:
    """The gaps answer the chat falls back to, read straight from v_data_gaps."""
    con = duckdb.connect(str(db_path))
    try:
        rows = con.execute("SELECT gap, records, value_zar FROM v_data_gaps").fetchall()
        flyers = con.execute(
            "SELECT spend_zar FROM v_channel_roas_vs_margin WHERE channel = 'Estate_Flyers'"
        ).fetchone()
    finally:
        con.close()
    table = rows_markdown(["gap", "records", "value_zar"], rows)
    spend = flyers[0] if flyers else 0
    return (
        "### What these records cannot prove\n\n" + table +
        f"\n\nThe estate flyers spent {zar(spend)} with no tracked enquiry, which is a tracking gap "
        "rather than a failed channel: nothing on the flyer carries a number or keyword that could "
        "be traced back.\n\nMonday: give the flyer its own phone number and run it four weeks "
        "before cutting it."
    )


KPI_CSS = """
<style>
:root { --cobalt:#1D4ED8; --ink:#0F172A; --alabaster:#F8FAFC; --muted:#475569; --line:#E2E8F0; }
body { background: var(--alabaster); }
.ms-hero { padding: 4px 0 10px 0; }
.ms-eyebrow { font-size: 11.5px; letter-spacing: .14em; text-transform: uppercase; color: var(--cobalt); font-weight: 700; }
.ms-title { font-size: 26px; line-height: 1.15; color: var(--ink); font-weight: 700; margin: 2px 0 4px 0; }
.ms-sub { font-size: 13.5px; color: var(--muted); margin: 0; }
.ms-rule { height: 3px; width: 54px; background: var(--cobalt); border-radius: 3px; margin: 8px 0 2px 0; }
.ms-badge { display:inline-block; font-size:11px; letter-spacing:.08em; text-transform:uppercase;
            font-weight:700; padding:3px 9px; border-radius:999px; margin-top:8px; }
.ms-badge-sample { background:#F6E7E9; color:#DC2626; border:1px solid #E7C6CB; }
.ms-badge-own { background:#E8F2EC; color:#215C3F; border:1px solid #C4DFCE; }
.ms-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:6px 0 12px 0; }
.ms-kpi { background:#fff; border:1px solid var(--line); border-radius:16px; padding:12px 13px 11px 13px; }
.ms-kpi-label { font-size:11px; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.ms-kpi-value { font-size:clamp(24px,7vw,34px); font-weight:700; color:var(--ink); line-height:1.1; margin-top:3px; }
.ms-kpi-note { font-size:11.5px; color:var(--muted); margin-top:4px; line-height:1.3; }
.ms-kpi-accent { border-left:3px solid var(--cobalt); }
/* The explorer is a stretch_both Row: without a floor it collapses to nothing
   when another card sits under it in the same column (which is exactly what a
   phone does). Give it a floor so the chat always has room. */
.lumen-host { min-height: 620px; }
.ms-gaps { background:#fff; border:1px solid var(--line); border-radius:16px; padding:14px 14px 12px 14px; margin-top:14px; }
.ms-gap-title { font-size:17px; font-weight:700; color:var(--ink); margin:2px 0 8px 0; }
.ms-note { font-size:12px; color:var(--muted); line-height:1.45; }
.ms-map { width:100%; border-collapse:collapse; font-size:12px; }
.ms-map th { text-align:left; font-size:10.5px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); border-bottom:1px solid var(--line); padding:4px 6px; }
.ms-map td { padding:4px 6px; border-bottom:1px solid #F1ECE7; }
.ms-map td.ok { color:#215C3F; font-weight:600; }
/* Lumen's own navigation drawer opens after the first answer and, at phone
   width, takes 280px of a 390px screen. Below 900px we hide that drawer so the
   answer and its chart get the full width; the app's own branch/upload drawer
   is behind the hamburger and is unaffected. */
@media (max-width: 899px) {
  .ms-nav-drawer, .lumen-host .MuiDrawer-paper { display: none !important; }
  /* NOTE: a rule stacking every flex row inside the explorer was tried and
     removed: it collapsed Lumen's own splash so the starter questions could not
     be tapped on a phone. Lumen's chat/chart split still needs a real fix. */
}
@media (min-width: 900px) { .ms-kpis-main { display:none; } }
@media (max-width: 899px) { .ms-kpis-side { display:none; } }
.ms-kpi-loss .ms-kpi-value, .ms-kpi-value.ms-kpi-loss { color:#DC2626; }
</style>
"""

def build_explorer(db_path: pathlib.Path, llm, narrow: bool = False):
    """
    The real Lumen AI ExplorerUI, with the contractor's four starter questions.

    ``narrow`` builds the chat/output split as a vertical one, so on a phone the
    answer runs full width with the SQL and table beneath it instead of in a
    forty-pixel column beside them.
    """
    schema, allowed = schema_text(db_path)
    fallback = gaps_markdown(db_path)

    class ClinicSQLAgent(TradesSQLAgent):
        template_overrides = {"main": {"instructions": HOUSE_RULES + schema}}

    class ClinicVegaLiteAgent(TradesVegaLiteAgent):
        template_overrides = {"main": {"instructions": HOUSE_RULES + schema}}

    class ClinicChatAgent(TradesChatAgent):
        template_overrides = {"main": {"instructions": HOUSE_RULES + GAP_RULES + schema}}
        allowed_names = allowed
        fallback_answer = fallback

    explorer_class = TradesExplorer
    ui = explorer_class(
        data=build_source(db_path),
        llm=llm,
        title="Ask your own job cards",
        suggestions=SUGGESTIONS,
        code_execution="disabled",       # SQL and Vega-Lite only, never Python exec
        agents=[ClinicSQLAgent(), ClinicVegaLiteAgent(), ClinicChatAgent()],
        narrow=narrow,
        gap_answer=fallback,
        db_path=str(db_path),
    )
    pane = ui.__panel__()
    drawer = getattr(ui, "_nav_drawer", None)
    if drawer is not None:
        try:
            drawer.css_classes = list(drawer.css_classes or []) + ["ms-nav-drawer"]
        except Exception:
            pass
    return pane


def kpi_values(con: duckdb.DuckDBPyConnection, suburb: str) -> dict:
    """The four sidebar cards, filtered to the chosen suburb."""
    where = "" if suburb == "All suburbs" else f"WHERE suburb = {suburb!r}"
    invoiced, net, losses, unverified = con.execute(f"""
        SELECT ROUND(SUM(invoice_amount_zar), 2), ROUND(SUM(net_profit_zar), 2),
               SUM(CASE WHEN net_profit_zar < 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN cost_missing THEN 1 ELSE 0 END)
        FROM jobs_cost_profit {where}
    """).fetchone()
    stalled_where = "" if suburb == "All suburbs" else f"WHERE suburb = {suburb!r}"
    stalled, stalled_value = con.execute(f"""
        SELECT COUNT(*), ROUND(COALESCE(SUM(quoted_value_zar), 0), 2)
        FROM v_stalled_quotes {stalled_where}
    """).fetchone()
    return {
        "invoiced_zar": invoiced or 0,
        "net_profit_zar": net or 0,
        "loss_making_jobs": int(losses or 0),
        "unverified_cost_jobs": int(unverified or 0),
        "stalled_quotes": int(stalled or 0),
        "stalled_value_zar": stalled_value or 0,
    }


def gaps_html(db_path: pathlib.Path) -> str:
    """
    "What the records cannot prove", read straight from v_data_gaps.

    Deliberately not left to the model: the fourth starter question asks whether
    to cancel a channel, and the answer has to be exact.
    """
    con = duckdb.connect(str(db_path))
    try:
        gaps = con.execute("SELECT gap, records, value_zar FROM v_data_gaps").fetchall()
        flyers = con.execute(
            "SELECT spend_zar, inquiries FROM v_channel_roas_vs_margin WHERE channel = 'Estate_Flyers'"
        ).fetchone()
    finally:
        con.close()
    rows = "".join(
        f"<tr><td>{gap}</td><td style='text-align:right'>{records}</td>"
        f"<td style='text-align:right'>{zar(value) if value else '&mdash;'}</td></tr>"
        for gap, records, value in gaps
    )
    spend, leads = flyers if flyers else (0, 0)
    return f"""
<div class="ms-gaps">
  <div class="ms-eyebrow">Before you cut a budget</div>
  <div class="ms-gap-title">What these records cannot prove</div>
  <table class="ms-map"><thead><tr><th>Gap</th><th style="text-align:right">Records</th>
  <th style="text-align:right">Value</th></tr></thead><tbody>{rows}</tbody></table>
  <div class="ms-note" style="margin-top:8px">
    The estate flyers spent {zar(spend)} with {int(leads or 0)} tracked enquiries. That is a
    tracking gap, not a failed channel: nothing on the flyer carries a number or keyword that
    could be traced back, so it cannot be judged until it does.
  </div>
</div>"""


def kpi_cards(values: dict, suburb: str) -> str:
    """The four live KPI cards, rendered as one HTML block."""
    note = "all suburbs" if suburb == "All suburbs" else suburb
    cards = [
        ("Invoiced", zar(values["invoiced_zar"]), f"90 days, {note}", True),
        ("True net profit", zar(values["net_profit_zar"]), "after parts, labour, fuel", True),
        ("Loss-making jobs", f"{int(values['loss_making_jobs'])}", "negative net profit", False),
        ("Stalled quotes &gt;5d", f"{int(values['stalled_quotes'])}",
         f"worth {zar(values['stalled_value_zar'])}", False),
    ]
    inner = "".join(
        f'<div class="ms-kpi{" ms-kpi-accent" if accent else ""}">'
        f'<div class="ms-kpi-label">{label}</div>'
        f'<div class="ms-kpi-value{" ms-kpi-loss" if label == "Loss-making jobs" else ""}">{value}</div>'
        f'<div class="ms-kpi-note">{note_line}</div></div>'
        for label, value, note_line, accent in cards
    )
    return f'<div class="ms-kpis">{inner}</div>'


def mapping_table(report: dict, filename: str) -> str:
    """Show exactly which source column fed which canonical column."""
    rows = []
    for canonical, source in report["mapped"].items():
        rows.append(f'<tr><td>{source}</td><td class="ok">{canonical}</td></tr>')
    for column in report["unmapped_source_columns"]:
        rows.append(f'<tr><td>{column}</td><td style="color:#DC2626">ignored (not needed)</td></tr>')
    defaulted = ", ".join(report["defaulted_columns"]) or "none"
    return f"""
<div class="ms-note">
  <strong>{filename}</strong> was read as a <strong>{report['target_table']}</strong> export:
  {report['rows_out']} usable rows out of {report['rows_in']}
  ({report['rows_dropped_no_date']} row(s) had no readable date and were skipped).
  Columns filled with a documented default: {defaulted}.
</div>
<table class="ms-map"><thead><tr><th>In your file</th><th>Used as</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


# --------------------------------------------------------------------------- #
# the app
# --------------------------------------------------------------------------- #
BASE_DB_PATH = pathlib.Path(tempfile.gettempdir()) / "trades-base" / "trades.duckdb"


def base_database() -> pathlib.Path:
    """
    Build the sample database once per server process, at a stable path.

    Lumen enriches every table with the model and caches the result against the
    source URI. A fresh temporary file per session means the cache never hits,
    so every visitor pays ten model calls before they can type - which is what
    made the first question take minutes. One stable path per process means the
    first visitor pays that cost and everyone after them gets it from cache.

    Uploads never touch this file: the moment someone loads their own export the
    session switches to its own copy (see handle_upload).
    """
    if not BASE_DB_PATH.exists():
        BASE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        build_database(BASE_DB_PATH, DEFAULT_DATA_DIR)
    return BASE_DB_PATH


def create_app():
    session_dir = pathlib.Path(tempfile.mkdtemp(prefix="trades-session-"))
    data_dir = session_dir / "data"
    data_dir.mkdir()
    for table in TABLES:
        shutil.copyfile(DEFAULT_DATA_DIR / f"{table}.csv", data_dir / f"{table}.csv")
    db_path = base_database()

    state = {
        "db_path": db_path,
        "data_dir": data_dir,
        "con": duckdb.connect(str(db_path)),   # same config Lumen opens: never mix read-only and read-write
        "suburb": "All suburbs",
        "provenance": {table: ("SAMPLE DATA" if True else "") for table in TABLES},
        "uploads": {},
        "filename": None,
        "narrow": False,
    }

    llm = build_llm()

    # ---- header
    def header() -> str:
        if state["uploads"]:
            badge = (
                f'<span class="ms-badge ms-badge-own">your export: '
                f'{", ".join(sorted(state["uploads"].values()))}</span>'
            )
        else:
            badge = '<span class="ms-badge ms-badge-sample">sample data — synthetic, not real job cards</span>'
        return f"""
<div class="ms-hero">
  <div class="ms-eyebrow">Gauteng · plumbing · electrical · HVAC · backup water</div>
  <div class="ms-title">Trade Margin &amp; Dispatch Analyst</div>
  <p class="ms-sub">Which jobs made money after parts, labour and fuel, and which only looked busy.</p>
  <div class="ms-rule"></div>
  {badge}
</div>"""

    header_pane = pn.pane.HTML(header(), sizing_mode="stretch_width")
    kpi_main = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["ms-kpis-main"])
    kpi_side = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["ms-kpis-side"])

    def refresh_kpis():
        values = kpi_values(state["con"], state["suburb"])
        cards = kpi_cards(values, state["suburb"])
        kpi_main.object = cards
        kpi_side.object = cards

    # ---- sidebar controls
    suburb_select = pn.widgets.Select(
        name="Suburb", options=SUBURBS, value="All suburbs", sizing_mode="stretch_width",
    )
    upload = pn.widgets.FileInput(accept=".csv", sizing_mode="stretch_width")
    upload_status = pn.pane.HTML("", sizing_mode="stretch_width")
    provenance_pane = pn.pane.HTML("", sizing_mode="stretch_width")

    def data_window() -> str:
        """The date range actually in the session database, whatever its source."""
        try:
            first, last = state["con"].execute(
                "SELECT MIN(completion_date), MAX(completion_date) FROM jobs_cost_profit"
            ).fetchone()
        except Exception:
            return ""
        if not first or not last:
            return ""
        return f"{first:%d %b %Y} to {last:%d %b %Y}"

    def refresh_provenance():
        # Every row says where its numbers came from and over what window. The
        # sample set is pinned at build time, so the window never drifts; the
        # moment a file is loaded each table switches to the client's own file
        # name and that file's own dates, so sample numbers can never be
        # mistaken for the clinic's.
        window = data_window()
        lines = []
        for table in TABLES:
            source = state["uploads"].get(table)
            if source:
                label = f"<strong>your file:</strong> {source}" + (f", {window}" if window else "")
            else:
                label = "sample data (synthetic)" + (f", {window}" if window else "")
            lines.append(f"<tr><td>{table}</td><td>{label}</td></tr>")
        provenance_pane.object = (
            '<table class="ms-map"><thead><tr><th>Table</th><th>Where it came from</th></tr></thead>'
            f"<tbody>{''.join(lines)}</tbody></table>"
        )

    # ---- the Lumen app
    # The explorer is built once the browser has told us how wide the screen is:
    # a phone gets the vertical split, everything else the normal side-by-side
    # one. A stylesheet cannot do this, because Lumen's split lives in a shadow
    # root, so the layout is chosen here on the server instead.
    probe = ViewportProbe()
    explorer_holder = pn.Column(sizing_mode="stretch_width", css_classes=["lumen-host"])
    built = {"done": False}

    def build_ui(width: int) -> None:
        if built["done"]:
            return
        built["done"] = True
        narrow = 0 < width < 900
        state["narrow"] = narrow
        if narrow:
            explorer_holder.css_classes = ["lumen-host", "lumen-host-narrow"]
        if llm is None:
            explorer_holder[:] = [
                pmui.Alert(
                    object=(
                        "No model key is configured, so the plain-English questions are off. "
                        "The dashboard, the views and the CSV upload still work. "
                        "Set GROQ_API_KEY (free tier) and restart to switch the questions back on."
                    ),
                    severity="warning", sizing_mode="stretch_width",
                )
            ]
        else:
            explorer_holder[:] = [build_explorer(state["db_path"], llm, narrow=narrow)]

    def on_width(event) -> None:
        if event.new:
            build_ui(int(event.new))

    probe.param.watch(on_width, "width")
    explorer_holder[:] = [
        pn.pane.HTML('<div class="ms-note">Loading the analyst…</div>', sizing_mode="stretch_width")
    ]

    def build_if_probe_silent() -> None:
        # If the width never arrives (scripts blocked), build the desktop layout
        # rather than leaving a spinner on the page for ever.
        if not built["done"]:
            build_ui(1280)

    pn.state.onload(lambda: pn.state.add_periodic_callback(build_if_probe_silent, 4000, count=1))

    # ---- upload handling
    def handle_upload(event):
        if not event.new:
            return
        name = getattr(upload, "filename", None) or "upload.csv"
        temp = session_dir / f"upload-{name}"
        temp.write_bytes(event.new)
        try:
            frame, report = map_dataframe(read_table(temp))
        except ValueError as exc:
            upload_status.object = (
                f'<div class="ms-note" style="color:#DC2626"><strong>{name}</strong> could not be read: '
                f"{exc}. Nothing was changed.</div>"
            )
            return

        target = report["target_table"]
        frame.to_csv(state["data_dir"] / f"{target}.csv", index=False)
        # From here on this session reads its own database: the shared one is
        # never written to, so one visitor's export cannot reach another's.
        session_db = session_dir / "trades-upload.duckdb"
        build_database(session_db, state["data_dir"])
        state["db_path"] = session_db
        state["con"].close()
        state["con"] = duckdb.connect(str(session_db))
        state["uploads"][target] = name

        upload_status.object = mapping_table(report, name)
        header_pane.object = header()
        refresh_provenance()
        refresh_kpis()

        if llm is not None and built["done"]:
            explorer_holder[:] = [build_explorer(state["db_path"], llm, narrow=state["narrow"])]

    def load_example(event):
        example = EXAMPLES / "sage_job_cards_export.csv"
        upload.filename = example.name
        handle_upload(type("E", (), {"new": example.read_bytes()})())

    upload.param.watch(handle_upload, "value")
    example_button = pmui.Button(
        label="Try a Sage job card export", variant="outlined", size="small",
        sizing_mode="stretch_width",
    )
    example_button.on_click(load_example)

    def handle_suburb(event):
        state["suburb"] = event.new
        refresh_kpis()

    suburb_select.param.watch(handle_suburb, "value")

    refresh_kpis()
    refresh_provenance()

    sidebar = [
        pn.pane.HTML('<div class="ms-eyebrow">Contractor</div>', sizing_mode="stretch_width"),
        suburb_select,
        kpi_side,
        pn.pane.HTML('<div class="ms-eyebrow" style="margin-top:10px">Your own export</div>',
                     sizing_mode="stretch_width"),
        upload,
        example_button,
        upload_status,
        pn.pane.HTML(
            '<div class="ms-note">Any Sage, Xero or Excel job card export: the column mapper reads the '
            'headers, the dates and the rand amounts, then tells you exactly what it did.</div>',
            sizing_mode="stretch_width",
        ),
        pn.pane.HTML('<div class="ms-eyebrow" style="margin-top:10px">Data provenance</div>',
                     sizing_mode="stretch_width"),
        provenance_pane,
        pn.pane.HTML(
            '<div class="ms-note" style="margin-top:10px">Net profit is invoiced value minus parts, '
            'labour and fuel. It is not cash in the bank: it carries no rent, salaries or vehicle '
            'instalments. A channel with no spend line is a tracking gap, not a free channel.</div>',
            sizing_mode="stretch_width",
        ),
    ]

    main = [
        pn.pane.HTML(KPI_CSS, sizing_mode="stretch_width"),
        probe,
        header_pane,
        kpi_main,
        explorer_holder,
        pn.pane.HTML(gaps_html(db_path), sizing_mode="stretch_width"),
    ]

    page = pmui.Page(
        title="Trade Margin & Dispatch Analyst",
        sidebar=sidebar,
        main=main,
        sidebar_open=False,
        sidebar_width=310,
        theme_config={
            "palette": {
                "primary": {"main": "#1D4ED8"},
                "background": {"default": "#F8FAFC", "paper": "#FFFFFF"},
                "text": {"primary": "#0F172A", "secondary": "#475569"},
            },
        },
    )
    return page


pn.extension(raw_css=[KPI_CSS.replace("<style>", "").replace("</style>", "")])
create_app().servable(title="Trade Margin & Dispatch Analyst")
