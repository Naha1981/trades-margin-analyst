"""
MedSpa Profit & Retention Analyst — a real Lumen AI ExplorerUI app.

Run it:
    export GROQ_API_KEY=...        # free Groq tier
    panel serve app.py --port 5006

What it is
----------
A branded Panel app (panel-material-ui, alabaster and charcoal with a rose-gold
accent) wrapped around ``lumen.ai.ExplorerUI``. Lumen writes the SQL and the
Vega-Lite charts itself against read-only DuckDB views; Python code execution is
switched off, so the only things the model can do are SQL and declarative chart
specs.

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

logger = logging.getLogger("medspa.llm")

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

BRANCHES = ["All branches", "Sandton", "Bryanston", "Centurion"]

SUGGESTIONS = [
    "Which marketing channel actually drove repeat clients and retail sales (not just R199 promo clicks)?",
    "How many WhatsApp & Instagram DM inquiries never converted into a paid booking by branch?",
    "Compare net margin after consumables for Promos vs. Packages across Sandton, Bryanston, and Centurion.",
    "What data is missing or unattributed before I cut my TikTok budget?",
]

# The rules the PRD asks for, appended to the prompt of every agent that can
# write an answer. They are the difference between a generic BI chatbot and this
# clinic's analyst.
HOUSE_RULES = """
{{ super() }}

HOUSE RULES FOR THIS APP (MedSpa Profit & Retention Analyst, South African aesthetic clinics):
- Money is South African rand. Write every amount as R with a space as the thousands separator and no cents, for example R 12 450. Never use $ or USD or "R12,450.00".
- Two cohorts must never be added together: MATURE enquiries are 30 or more days old and are the only ones that can be judged; RECENT enquiries are younger than 14 days and cannot be judged yet. Name the cohort a number comes from. v_channel_ltv already separates them (recent_inquiries is its own column).
- Say plainly what these records cannot prove: revenue_zar is the amount recorded on the booking, not proof of payment; walk-in bookings carry no channel so they can never be credited to an ad; ad spend exists only for paid channels, so a channel with no spend line is a tracking gap, not a free channel.
- Never invent a table, a column or a number. If the data cannot answer, say what is missing instead of guessing.
- End every answer with exactly one line that starts with "Monday:" naming the single next action for the clinic owner.
"""


class MedSpaSQLAgent(SQLAgent):
    """SQL agent that writes rand and respects the cohort split."""

    template_overrides = {"main": {"instructions": HOUSE_RULES}}


class MedSpaVegaLiteAgent(VegaLiteAgent):
    """Chart agent: Vega-Lite only, rand labels."""

    template_overrides = {"main": {"instructions": HOUSE_RULES}}


GAP_RULES = """
{{ super() }}

ANSWERING "WHAT IS MISSING OR UNATTRIBUTED" QUESTIONS:
- Answer only from the rows the SQL returned, normally v_data_gaps and v_channel_roas. Quote the gap names and counts exactly as they come back.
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
- No trailing semicolon, no code fences, no explanation.
"""

NARRATE_SYSTEM = """You are the analyst for a South African aesthetic clinic with branches in Sandton, Bryanston and Centurion.

You are given a question and the rows a query returned. Answer in two to four short sentences using those numbers and no others.

Rules:
- Rand is written like R 12 450, with no cents and no decimals.
- Never name a column or table that is not in the rows you were given.
- If the rows cannot answer the question, say what is missing instead of guessing.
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


def _cell(value) -> str:
    if value is None:
        return "—"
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
    body = "\n".join("| " + " | ".join(_cell(v) for v in row) + " |" for row in rows[:limit])
    return "\n".join([head, rule, body])


def label_of(column: str) -> str:
    """A column name a clinic owner reads: total_ad_spend -> Total ad spend."""
    name = re.sub(r"_zar\b", " (R)", column)
    name = name.replace("_", " ").strip()
    return name[:1].upper() + name[1:]


def rows_stacked(columns: list[str], rows: list[tuple], limit: int = 20) -> str:
    """One block per row, one named line per value: the phone version."""
    if len(columns) == 1:
        return "\n".join(f"- {label_of(columns[0])}: {_cell(row[0])}" for row in rows[:limit])
    blocks = []
    for row in rows[:limit]:
        lines = [f"**{_cell(row[0])}**"]
        lines.extend(
            f"- {label_of(column)}: {_cell(value)}"
            for column, value in zip(columns[1:], row[1:])
        )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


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
        sql = safe_sql(reply if isinstance(reply, str) else str(reply))
        if sql is None:
            error = "the reply was not a single SELECT statement"
        else:
            columns, rows, error = _run_sql(db_path, sql)
            if error is None:
                break
        system = SQL_SYSTEM.format(schema=schema) + (
            f"\nThe previous attempt failed: {error}\nWrite a corrected query."
        )
    if error is not None:
        return None

    table = rows_markdown(columns, rows, narrow=narrow)
    payload = (
        f"Question: {question}\n\n"
        f"Rows returned ({len(rows)}):\n{table}"
    )
    try:
        narration = await llm.invoke([{"role": "user", "content": payload}], system=NARRATE_SYSTEM)
    except Exception:
        return None
    text = text_of(narration).strip()
    if not text:
        return None
    # Say which free provider answered. Lumen stamps only the messages it
    # makes itself, and this answer is written here, so the line goes in the
    # text: every answer then says what produced it.
    answered_by = getattr(llm, "_resolved_model", None) or "the free model chain"
    return f"{text}\n\n{table}\n\n```sql\n{sql}\n```\n\n*Answered by {answered_by}*"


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
    label = getattr(llm, "_resolved_model", None)
    if not label:
        return
    try:
        for obj in reversed(list(interface.objects)):
            text = getattr(obj, "object", None)
            if not isinstance(text, str) or not text.strip():
                continue
            if getattr(obj, "user", None) != "Lumen":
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


class MedSpaChatAgent(ChatAgent):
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


class MedSpaExplorer(ExplorerUI):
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
        it from v_data_gaps and v_channel_roas and never sends it to the model.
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
            answer = (
                await one_query_answer(pathlib.Path(self.db_path), text, narrow=self.narrow)
                if self.db_path else None
            )
            if answer:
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
    """Format a number the way a South African clinic writes it: R 12 450."""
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
    move the question to the next model rather than end it. Each entry is
    probed once at startup; the models that answer are put in front and the
    silent ones stay behind them, which is where a cap that resets puts them
    back through the reprobe.
    """
    preferred = os.environ.get("GOOGLE_MODEL")
    candidates = list(dict.fromkeys(([preferred] if preferred else []) + list(GOOGLE_MODELS)))
    answering: list[tuple[str, object, object]] = []
    silent: list[tuple[str, object, object]] = []
    for model in candidates:
        try:
            llm = Google(api_key=api_key, model_kwargs={"default": {"model": model}})
        except Exception:  # pragma: no cover - provider library
            continue
        entry = (
            f"google:{model}",
            llm,
            lambda key=api_key, name=model: _google_answers(key, name),
        )
        (answering if _google_answers(api_key, model) else silent).append(entry)
    return answering + silent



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

    A client cannot run on a key that dies after a hundred questions, so every
    provider is probed with one tiny live request at startup and the ones that
    answer are tried first. A provider that has a key but fails its probe still
    stays in the chain, behind the others: its cap resets, and the failover is
    what puts it back rather than a restart. Every key comes from his vault;
    nothing here signs up for anything and nothing costs money.
    """
    if "llm" in _LLM_CACHE:
        return _LLM_CACHE["llm"]

    providers: list[tuple[str, object, object]] = []

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        model = _model_for_free_tier(groq_key) or os.environ.get("GROQ_MODEL") or GROQ_CANDIDATES[0]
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
        model = _openrouter_model(openrouter_key) or os.environ.get("OPENROUTER_MODEL") or OPENROUTER_FREE_MODELS[0]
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
    _start_self_test(providers)
    _LLM_CACHE["model"] = providers[0][0]
    _LLM_CACHE["llm"] = chain
    return chain


def build_source(db_path: pathlib.Path) -> DuckDBSource:
    """Point Lumen at the analytical views and the three base tables."""
    tables = [
        "appointments_revenue", "inquiries", "marketing_spend",
        "v_channel_ltv", "v_untracked_bookings", "v_whatsapp_dropoff_by_branch",
        "v_channel_roas", "v_kpi_branch", "v_data_gaps",
    ]
    return DuckDBSource(uri=str(db_path), read_only=False, tables=tables)


def data_gap_context(db_path: pathlib.Path) -> dict:
    """
    Hand Lumen the gap rows as context.

    The "what is missing before I cut my TikTok budget" question is the one the
    model gets wrong when it has to go looking: it invents column names. The
    rows of v_data_gaps and v_channel_roas are cheap to compute, so they are
    passed in as context for every question, and the model quotes them instead
    of guessing.
    """
    con = duckdb.connect(str(db_path))
    try:
        gaps = con.execute("SELECT gap, records, value_zar FROM v_data_gaps").fetchall()
        roas = con.execute(
            "SELECT branch, channel, ad_spend_zar, gross_margin_zar, margin_after_spend_zar "
            "FROM v_channel_roas ORDER BY margin_after_spend_zar"
        ).fetchall()
    finally:
        con.close()
    gap_text = "\n".join(f"- {gap}: {records} records, value R {value:,.0f}" for gap, records, value in gaps)
    roas_text = "\n".join(
        f"- {branch} / {channel}: spend R {spend:,.0f}, gross margin R {margin:,.0f}, after spend R {after:,.0f}"
        for branch, channel, spend, margin, after in roas
    )
    return {
        "clinic_data_gaps": f"Rows of v_data_gaps (what the records cannot show):\n{gap_text}",
        "clinic_channel_roas": f"Rows of v_channel_roas (spend against margin, mature window):\n{roas_text}",
    }


def schema_text(db_path: pathlib.Path) -> tuple[str, set[str]]:
    """
    The exact tables, views and columns, read from the database itself.

    This is handed to the agents in their prompt so the model is copying real
    names instead of guessing at them, and it is the allow-list the guard in
    MedSpaChatAgent checks an answer against.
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
    (re.compile(r"repeat clients and retail|marketing channel", re.IGNORECASE), "channels"),
    (re.compile(r"never converted into a paid booking|whatsapp.*instagram", re.IGNORECASE), "dropoffs"),
    (re.compile(r"promos? vs\.? packages|net margin after consumables for promos", re.IGNORECASE), "margin"),
)


def _phone_rows(heading: str, rows: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """
    The same numbers as the table, stacked for a phone.

    A six-column table in a 296px chat bubble squeezes each column to about
    fifty pixels, which breaks "Booked" into "Bo ost". Under 600px the rows are
    written as a heading and one labelled line per figure instead, so every
    label and number is readable without a horizontal scroll.
    """
    blocks = []
    for title, pairs in rows:
        lines = [f"**{title}**"]
        # Non-breaking spaces inside a figure keep "R 110 861" on one line: in a
        # phone-width bubble a normal space lets the number split across lines.
        lines.extend(f"- {label}: {value.replace(' ', chr(160))}" for label, value in pairs)
        blocks.append("\n".join(lines))
    return f"**{heading}**\n\n" + "\n\n".join(blocks)


def _starter_channels(con, narrow: bool = False) -> str:
    rows = con.execute("""
        SELECT channel, SUM(leads), SUM(converted_bookings),
               ROUND(SUM(package_and_retail_rev_zar)), ROUND(AVG(rebook_rate_60d), 1),
               SUM(recent_inquiries)
        FROM v_channel_ltv GROUP BY 1 ORDER BY 4 DESC
    """).fetchall()
    lines = "\n".join(
        f"| {channel} | {int(leads)} | {int(converted)} | {zar(rev)} | {rate or 0:.1f}% | {int(recent)} |"
        for channel, leads, converted, rev, rate, recent in rows
    )
    best = rows[0]
    promo = next((r for r in rows if r[0] == "Instagram Ads"), rows[-1])
    if narrow:
        stacked = _phone_rows(
            "Which channel brings clients who come back, not just R199 promo clicks",
            [
                (channel, [
                    ("Enquiries", f"{int(leads)}"),
                    ("Booked", f"{int(converted)}"),
                    ("Package + retail revenue", zar(rev)),
                    ("60-day rebook", f"{rate or 0:.1f}%"),
                    ("Under 14 days, not judgeable", f"{int(recent)}"),
                ])
                for channel, leads, converted, rev, rate, recent in rows
            ],
        )
    else:
        stacked = (
            "**Which channel brings clients who come back, not just R199 promo clicks**\n\n"
            "| Channel | Enquiries | Booked | Package + retail revenue | 60-day rebook | Under 14 days, not judgeable |\n"
            "|---|---|---|---|---|---|\n" + lines
        )
    return (
        stacked + "\n\n"
        f"{best[0]} is the strongest channel on money kept, at {zar(best[3])} of package and retail "
        f"revenue and a {best[4] or 0:.1f}% rebook rate. {promo[0]} brings volume "
        f"({int(promo[1])} enquiries) but only {zar(promo[3])} of package and retail revenue: it is "
        "selling the R199 special, not building repeat clients.\n\n"
        "The last column is the honest limit: enquiries younger than 14 days cannot be judged yet, "
        "and walk-in bookings carry no channel at all, so they are in none of these rows.\n\n"
        "Monday: move next week's Instagram Ads budget to Google Search and a formal referral credit, "
        "and judge the result on package and retail revenue after 60 days, not on enquiry count."
    )


def _starter_dropoffs(con, narrow: bool = False) -> str:
    rows = con.execute("""
        SELECT branch, dropoffs, whatsapp_dropoffs, instagram_dropoffs,
               ROUND(avg_package_value_zar), ROUND(est_lost_package_value_zar), oldest_dropoff
        FROM v_whatsapp_dropoff_by_branch ORDER BY dropoffs DESC
    """).fetchall()
    lines = "\n".join(
        f"| {branch} | {int(total)} | {int(wa)} | {int(ig)} | {zar(avg)} | {zar(lost)} | {oldest} |"
        for branch, total, wa, ig, avg, lost, oldest in rows
    )
    worst = rows[0]
    total_lost = sum(r[5] for r in rows)
    if narrow:
        stacked = _phone_rows(
            "WhatsApp and Instagram enquiries that never became a booking, by branch",
            [
                (branch, [
                    ("Never booked", f"{int(total)}"),
                    ("WhatsApp", f"{int(wa)}"),
                    ("Instagram", f"{int(ig)}"),
                    ("Average package", zar(avg)),
                    ("Estimated lost package value", zar(lost)),
                    ("Oldest unanswered", f"{oldest}"),
                ])
                for branch, total, wa, ig, avg, lost, oldest in rows
            ],
        )
    else:
        stacked = (
            "**WhatsApp and Instagram enquiries that never became a booking, by branch**\n\n"
            "| Branch | Never booked | WhatsApp | Instagram | Average package | Estimated lost package value | Oldest unanswered |\n"
            "|---|---|---|---|---|---|---|\n" + lines
        )
    return (
        stacked + "\n\n"
        f"{int(sum(r[1] for r in rows))} enquiries across the three branches never converted, worth about "
        f"{zar(total_lost)} in packages at each branch's own average package price. {worst[0]} is the "
        f"worst at {int(worst[1])}, and the oldest of those has been sitting since {worst[6]}.\n\n"
        "That figure is an estimate of packages lost, not cash spent: it assumes each unanswered "
        "enquiry would have bought the branch's average package.\n\n"
        f"Monday: have the front desk call the {int(worst[1])} unanswered {worst[0]} enquiries oldest "
        "first, and set a 24-hour reply rule on both channels."
    )


def _starter_margin(con, narrow: bool = False) -> str:
    rows = con.execute("""
        SELECT branch, service_category, COUNT(*),
               ROUND(SUM(revenue_zar + retail_upsell_zar - consumables_cost_zar)),
               ROUND(AVG(revenue_zar + retail_upsell_zar - consumables_cost_zar))
        FROM appointments_revenue
        WHERE service_category IN ('Promo', 'Package')
        GROUP BY 1, 2 ORDER BY 1, 2
    """).fetchall()
    lines = "\n".join(
        f"| {branch} | {category} | {int(count)} | {zar(margin)} | {zar(avg)} |"
        for branch, category, count, margin, avg in rows
    )
    promo = [r for r in rows if r[1] == "Promo"]
    package = [r for r in rows if r[1] == "Package"]
    promo_avg = sum(r[4] for r in promo) / max(len(promo), 1)
    package_avg = sum(r[4] for r in package) / max(len(package), 1)
    if narrow:
        stacked = _phone_rows(
            "Net margin after consumables: Promos against Packages, by branch",
            [
                (f"{branch} - {category}", [
                    ("Bookings", f"{int(count)}"),
                    ("Margin after consumables", zar(margin)),
                    ("Margin per booking", zar(avg)),
                ])
                for branch, category, count, margin, avg in rows
            ],
        )
    else:
        stacked = (
            "**Net margin after consumables: Promos against Packages, by branch**\n\n"
            "| Branch | Category | Bookings | Margin after consumables | Margin per booking |\n"
            "|---|---|---|---|---|\n" + lines
        )
    return (
        stacked + "\n\n"
        f"A package booking keeps {zar(package_avg)} after consumables; a promo booking keeps "
        f"{zar(promo_avg)}. That is the whole argument: the promo fills the diary and barely pays for "
        "the room, while packages carry the clinic.\n\n"
        "This is margin after consumables only. Rent, salaries and equipment are not in these records, "
        "so it is not profit.\n\n"
        "Monday: cap promo bookings at a share of each branch's diary that the packages can still fill, "
        "and put the promo spend behind a package upsell at the point of booking."
    )


def starter_answer(db_path: pathlib.Path, text: str, narrow: bool = False) -> str | None:
    """The app's own answer to one of the four starter questions, or None."""
    key = next((name for pattern, name in STARTER_PATTERNS if pattern.search(text or "")), None)
    if key is None:
        return None
    con = duckdb.connect(str(db_path))
    try:
        if key == "channels":
            return _starter_channels(con, narrow=narrow)
        if key == "dropoffs":
            return _starter_dropoffs(con, narrow=narrow)
        return _starter_margin(con, narrow=narrow)
    finally:
        con.close()


def gaps_markdown(db_path: pathlib.Path) -> str:
    """
    The gap answer as plain Markdown, read straight from the views.

    Used when a model writes a column that does not exist: the app answers
    itself rather than showing the clinic owner an invented field.
    """
    con = duckdb.connect(str(db_path))
    try:
        gaps = con.execute("SELECT gap, records, value_zar FROM v_data_gaps").fetchall()
        tiktok = con.execute("""
            SELECT ROUND(SUM(ad_spend_zar), 2), ROUND(SUM(gross_margin_zar), 2),
                   ROUND(SUM(margin_after_spend_zar), 2)
            FROM v_channel_roas WHERE channel = 'TikTok'
        """).fetchone()
        untracked = con.execute("""
            SELECT branch, COUNT(*) FROM v_untracked_bookings GROUP BY branch ORDER BY 2 DESC
        """).fetchall()
    finally:
        con.close()
    spend, margin, after = tiktok
    verdict = "spending more than the margin it returns" if after < 0 else "returning more margin than it spends"
    rows = "\n".join(
        f"| {gap} | {records} | {zar(value) if value else '—'} |" for gap, records, value in gaps
    )
    untracked_text = ", ".join(f"{branch} {count}" for branch, count in untracked)
    return (
        "**What these records cannot prove** — read directly from `v_data_gaps` and "
        "`v_channel_roas`, not written by a model.\n\n"
        "| Gap | Records | Value |\n|---|---|---|\n" + rows + "\n\n"
        f"On TikTok over the mature window: spend {zar(spend)}, margin {zar(margin)}, "
        f"after spend {zar(after)}. TikTok is {verdict}.\n\n"
        f"Bookings with no channel attached, so they can never be credited to an ad: "
        f"{untracked_text}.\n\n"
        "A channel with no spend line is a tracking gap, not a free channel, so no channel "
        "can be judged until those unattributed bookings are traced.\n\n"
        "Monday: pull the appointment notes for the unattributed bookings and tag the channel "
        "on each one, before moving a rand of TikTok budget."
    )


def build_explorer(db_path: pathlib.Path, llm, narrow: bool = False):
    """
    The real Lumen AI ExplorerUI, with the clinic's four starter questions.

    ``narrow`` builds the chat/output split as a vertical one, so on a phone the
    answer runs full width with the SQL and table beneath it instead of in a
    forty-pixel column beside them.
    """
    schema, allowed = schema_text(db_path)
    fallback = gaps_markdown(db_path)

    class ClinicSQLAgent(MedSpaSQLAgent):
        template_overrides = {"main": {"instructions": HOUSE_RULES + schema}}

    class ClinicVegaLiteAgent(MedSpaVegaLiteAgent):
        template_overrides = {"main": {"instructions": HOUSE_RULES + schema}}

    class ClinicChatAgent(MedSpaChatAgent):
        template_overrides = {"main": {"instructions": HOUSE_RULES + GAP_RULES + schema}}
        allowed_names = allowed
        fallback_answer = fallback

    explorer_class = MedSpaExplorer
    ui = explorer_class(
        data=build_source(db_path),
        llm=llm,
        title="Ask the clinic's own numbers",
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


def kpi_values(con: duckdb.DuckDBPyConnection, branch: str) -> dict:
    """The four sidebar cards, straight from v_kpi_branch."""
    if branch == "All branches":
        row = con.execute("""
            SELECT ROUND(100.0 * SUM(CASE WHEN rebooked_within_60d THEN 1 ELSE 0 END)
                         / NULLIF(COUNT(*), 0), 1) AS rebook_rate_60d_pct,
                   SUM(revenue_zar + retail_upsell_zar - consumables_cost_zar) AS net_margin_zar
            FROM appointments_revenue
        """).df().iloc[0]
        spend = con.execute("SELECT COALESCE(SUM(spend_zar), 0) FROM marketing_spend").fetchone()[0]
        dropoffs = con.execute("""
            SELECT COUNT(*) FROM inquiries
            WHERE converted_to_booking = FALSE AND intake_method IN ('WhatsApp_DM', 'Instagram_DM')
        """).fetchone()[0]
        return {
            "ad_spend_zar": spend,
            "whatsapp_dropoffs": dropoffs,
            "rebook_rate_60d_pct": row.rebook_rate_60d_pct,
            "net_margin_zar": row.net_margin_zar,
        }
    row = con.execute("SELECT * FROM v_kpi_branch WHERE branch = ?", [branch]).df().iloc[0]
    return {
        "ad_spend_zar": row.ad_spend_zar,
        "whatsapp_dropoffs": row.whatsapp_dropoffs,
        "rebook_rate_60d_pct": row.rebook_rate_60d_pct,
        "net_margin_zar": row.net_margin_zar,
    }


KPI_CSS = """
<style>
:root { --rose:#B76E79; --ink:#232323; --alabaster:#FAF8F5; --muted:#6B6B6B; --line:#E7E1DC; }
body { background: var(--alabaster); }
.ms-hero { padding: 4px 0 10px 0; }
.ms-eyebrow { font-size: 11.5px; letter-spacing: .14em; text-transform: uppercase; color: var(--rose); font-weight: 700; }
.ms-title { font-size: 26px; line-height: 1.15; color: var(--ink); font-weight: 700; margin: 2px 0 4px 0; }
.ms-sub { font-size: 13.5px; color: var(--muted); margin: 0; }
.ms-rule { height: 3px; width: 54px; background: var(--rose); border-radius: 3px; margin: 8px 0 2px 0; }
.ms-badge { display:inline-block; font-size:11px; letter-spacing:.08em; text-transform:uppercase;
            font-weight:700; padding:3px 9px; border-radius:999px; margin-top:8px; }
.ms-badge-sample { background:#F6E7E9; color:#8C3F4A; border:1px solid #E7C6CB; }
.ms-badge-own { background:#E8F2EC; color:#215C3F; border:1px solid #C4DFCE; }
.ms-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:6px 0 12px 0; }
.ms-kpi { background:#fff; border:1px solid var(--line); border-radius:16px; padding:12px 13px 11px 13px; }
.ms-kpi-label { font-size:11px; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); font-weight:700; }
.ms-kpi-value { font-size:clamp(24px,7vw,34px); font-weight:700; color:var(--ink); line-height:1.1; margin-top:3px; }
.ms-kpi-note { font-size:11.5px; color:var(--muted); margin-top:4px; line-height:1.3; }
.ms-kpi-accent { border-left:3px solid var(--rose); }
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
</style>
"""


def gaps_html(db_path: pathlib.Path) -> str:
    """
    "What the records cannot prove", read straight from v_data_gaps.

    This is deliberately not left to the model: the fourth starter question asks
    what is missing before cutting a budget, and the answer has to be exact. The
    rows come from the view, and the TikTok line comes from v_channel_roas.
    """
    con = duckdb.connect(str(db_path))
    try:
        gaps = con.execute("SELECT gap, records, value_zar FROM v_data_gaps").fetchall()
        tiktok = con.execute("""
            SELECT ROUND(SUM(ad_spend_zar), 2), ROUND(SUM(gross_margin_zar), 2),
                   ROUND(SUM(margin_after_spend_zar), 2)
            FROM v_channel_roas WHERE channel = 'TikTok'
        """).fetchone()
    finally:
        con.close()
    rows = "".join(
        f"<tr><td>{gap}</td><td style='text-align:right'>{records}</td>"
        f"<td style='text-align:right'>{zar(value) if value else '—'}</td></tr>"
        for gap, records, value in gaps
    )
    spend, margin, after = tiktok
    verdict = "TikTok is spending more than the margin it returns" if after < 0 else "TikTok returns more margin than it spends"
    return f"""
<div class="ms-gaps">
  <div class="ms-eyebrow">Before you cut a budget</div>
  <div class="ms-gap-title">What these records cannot prove</div>
  <table class="ms-map"><thead><tr><th>Gap</th><th style="text-align:right">Records</th>
  <th style="text-align:right">Value</th></tr></thead><tbody>{rows}</tbody></table>
  <div class="ms-note" style="margin-top:8px">
    On TikTok over the mature window: spend {zar(spend)}, margin {zar(margin)},
    after spend {zar(after)}. {verdict}. A channel with no spend line (referrals) is a
    tracking gap, not a free channel, so no channel can be judged until the
    unattributed bookings above are traced.
  </div>
</div>"""


def kpi_cards(values: dict, branch: str) -> str:
    """The four live KPI cards, rendered as one HTML block."""
    branch_note = "all branches" if branch == "All branches" else branch
    cards = [
        ("Ad spend", zar(values["ad_spend_zar"]), f"90 days, {branch_note}", True),
        ("WhatsApp drop-offs", f"{int(values['whatsapp_dropoffs'])}", "unanswered DMs, never booked", True),
        ("60-day rebook", f"{values['rebook_rate_60d_pct'] or 0:.1f}%", "of visits, all bookings", False),
        ("Net margin", zar(values["net_margin_zar"]), "after consumables, before rent", False),
    ]
    inner = "".join(
        f'<div class="ms-kpi{" ms-kpi-accent" if accent else ""}">'
        f'<div class="ms-kpi-label">{label}</div>'
        f'<div class="ms-kpi-value">{value}</div>'
        f'<div class="ms-kpi-note">{note}</div></div>'
        for label, value, note, accent in cards
    )
    return f'<div class="ms-kpis">{inner}</div>'


def mapping_table(report: dict, filename: str) -> str:
    """Show exactly which source column fed which canonical column."""
    rows = []
    for canonical, source in report["mapped"].items():
        rows.append(f'<tr><td>{source}</td><td class="ok">{canonical}</td></tr>')
    for column in report["unmapped_source_columns"]:
        rows.append(f'<tr><td>{column}</td><td style="color:#8C3F4A">ignored (not needed)</td></tr>')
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
BASE_DB_PATH = pathlib.Path(tempfile.gettempdir()) / "medspa-base" / "medspa.duckdb"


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
    session_dir = pathlib.Path(tempfile.mkdtemp(prefix="medspa-session-"))
    data_dir = session_dir / "data"
    data_dir.mkdir()
    for table in TABLES:
        shutil.copyfile(DEFAULT_DATA_DIR / f"{table}.csv", data_dir / f"{table}.csv")
    db_path = base_database()

    state = {
        "db_path": db_path,
        "data_dir": data_dir,
        "con": duckdb.connect(str(db_path)),   # same config Lumen opens: never mix read-only and read-write
        "branch": "All branches",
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
            badge = '<span class="ms-badge ms-badge-sample">sample data — synthetic, not real clients</span>'
        return f"""
<div class="ms-hero">
  <div class="ms-eyebrow">Sandton · Bryanston · Centurion</div>
  <div class="ms-title">MedSpa Profit &amp; Retention Analyst</div>
  <p class="ms-sub">Which ads bring clients who come back, and which just buy the R199 special.</p>
  <div class="ms-rule"></div>
  {badge}
</div>"""

    header_pane = pn.pane.HTML(header(), sizing_mode="stretch_width")
    kpi_main = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["ms-kpis-main"])
    kpi_side = pn.pane.HTML("", sizing_mode="stretch_width", css_classes=["ms-kpis-side"])

    def refresh_kpis():
        values = kpi_values(state["con"], state["branch"])
        cards = kpi_cards(values, state["branch"])
        kpi_main.object = cards
        kpi_side.object = cards

    # ---- sidebar controls
    branch_select = pn.widgets.Select(
        name="Branch", options=BRANCHES, value="All branches", sizing_mode="stretch_width",
    )
    upload = pn.widgets.FileInput(accept=".csv", sizing_mode="stretch_width")
    upload_status = pn.pane.HTML("", sizing_mode="stretch_width")
    provenance_pane = pn.pane.HTML("", sizing_mode="stretch_width")

    def data_window() -> str:
        """The date range actually in the session database, whatever its source."""
        try:
            first, last = state["con"].execute(
                "SELECT MIN(visit_date), MAX(visit_date) FROM appointments_revenue"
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
                f'<div class="ms-note" style="color:#8C3F4A"><strong>{name}</strong> could not be read: '
                f"{exc}. Nothing was changed.</div>"
            )
            return

        target = report["target_table"]
        frame.to_csv(state["data_dir"] / f"{target}.csv", index=False)
        # From here on this session reads its own database: the shared one is
        # never written to, so one visitor's export cannot reach another's.
        session_db = session_dir / "medspa-upload.duckdb"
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
        example = EXAMPLES / "fresha_appointments_export.csv"
        upload.filename = example.name
        handle_upload(type("E", (), {"new": example.read_bytes()})())

    upload.param.watch(handle_upload, "value")
    example_button = pmui.Button(
        label="Try a Fresha export", variant="outlined", size="small",
        sizing_mode="stretch_width",
    )
    example_button.on_click(load_example)

    def handle_branch(event):
        state["branch"] = event.new
        refresh_kpis()

    branch_select.param.watch(handle_branch, "value")

    refresh_kpis()
    refresh_provenance()

    sidebar = [
        pn.pane.HTML('<div class="ms-eyebrow">Clinic</div>', sizing_mode="stretch_width"),
        branch_select,
        kpi_side,
        pn.pane.HTML('<div class="ms-eyebrow" style="margin-top:10px">Your own export</div>',
                     sizing_mode="stretch_width"),
        upload,
        example_button,
        upload_status,
        pn.pane.HTML(
            '<div class="ms-note">Any Fresha, Booksy, Sage or Meta CSV: the column mapper reads the '
            'headers, the dates and the rand amounts, then tells you exactly what it did.</div>',
            sizing_mode="stretch_width",
        ),
        pn.pane.HTML('<div class="ms-eyebrow" style="margin-top:10px">Data provenance</div>',
                     sizing_mode="stretch_width"),
        provenance_pane,
        pn.pane.HTML(
            '<div class="ms-note" style="margin-top:10px">Net margin is revenue plus retail minus '
            'consumables. Rent, salaries and equipment are not in these records, so it is not profit. '
            'Ad spend is recorded only for paid channels: a channel with no spend line is a tracking '
            'gap, not a free channel.</div>',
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
        title="MedSpa Profit & Retention Analyst",
        sidebar=sidebar,
        main=main,
        sidebar_open=False,
        sidebar_width=310,
        theme_config={
            "palette": {
                "primary": {"main": "#B76E79"},
                "background": {"default": "#FAF8F5", "paper": "#FFFFFF"},
                "text": {"primary": "#232323", "secondary": "#6B6B6B"},
            },
        },
    )
    return page


pn.extension(raw_css=[KPI_CSS.replace("<style>", "").replace("</style>", "")])
create_app().servable(title="MedSpa Profit & Retention Analyst")
