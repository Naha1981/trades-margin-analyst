# Trade Margin & Dispatch Analyst

A Lumen AI ExplorerUI app on Panel for Gauteng plumbing, electrical, HVAC and
backup-water contractors. It answers the question a job-card system never does:
which work made money after parts, labour and fuel, and which only looked busy.

Built from PRD 2 in his 31 Dec 2026 brief. Sample data is synthetic.

**Status:** live and proven signed out at 390x844 on
https://trades-margin-analyst.onrender.com/app (free Render instance, so the
first visit can take about 90 seconds to wake it). Proven there: the four KPI
cards read from the views; the starter questions answer from the views and stack
their rows on a phone; a Sage job-card export uploads, maps its columns and
recomputes every KPI from the file. A typed question is proven to run its SQL
and print the number, the SQL and the rows; the model that phrases it is on a
free tier that runs out, and the app then says so plainly instead of inventing
an answer.

## What it does

- Four starter questions answered from the app's own DuckDB views, no model call.
- A typed question goes to a free model, which writes one SELECT; the app runs it
  and narrates the rows. Guarded so the model cannot invent a column. The first
  line of the answer is computed from the rows themselves, so the number a client
  reads first never depends on the model choosing to give it, and a narration
  that refuses the data it was handed ("insufficient information") is dropped
  rather than printed under a correct table. The answer ends with the SQL and the
  rows, stacked on a phone, and the provider that produced it.
- CSV upload of a Sage / Xero / Excel job card export, with a column map showing
  which source column fed which field.
- Phone layout: one column at 390px, rows stacked with their column names.

## The three views that carry the guardrails

- `v_suburb_profitability` - jobs, invoiced value, cost, true net profit and the
  count of jobs whose parts cost was never recorded. Those jobs' money is counted
  but their margin is not, so an unverified cost can never read as profit.
- `v_channel_roas_vs_margin` - spend, leads, revenue and net profit per channel,
  with `0_tracked_leads` on a channel that spent money and produced no enquiry
  (the estate flyers). Do not cancel it until it has been tested with its own
  tracking number: a channel with no tracking is a measurement gap, not a bad
  channel.
- `v_stalled_quotes` - quotes still pending after five days, biggest first.

## Run it

```
python scripts/generate_trades_data.py --end-date 2026-12-31
python db/init_duckdb.py
pytest tests/
```

## The free ceiling, plainly

The chat runs on free tiers, and a free tier is a small daily allowance:

- Google AI Studio: about 20 requests a day per flash model on this key
  (gemini-3.8-flash and gemini-3.7-flash share one allowance);
  gemini-3.1-flash-lite is the model that answers today.
- Groq: 100 requests a day per model.
- OpenRouter: no free call on the current key, so it sits last in the chain.

One typed question costs two to five model calls, so this demo supports a handful
of questions a day, not a queue of clients. Nothing here is paid and no card is
on file. The four starter questions cost no model calls at all.

Two limits worth stating plainly, because both were seen on the live app:

- When every free provider is capped, a typed question answers with "the
  assistant is busy right now" and the starter questions and the upload keep
  working. It does not fail silently and it does not make a number up.
- Lumen's own planner does not work with these providers on this version: it
  raises `'str' object has no attribute 'chain_of_thought'` and the app falls
  back to the two-call path (one SELECT, one narration) for every typed
  question. The fallback is the path that is proven; the planner is not.
- The model's reply arrives as a provider object, not text, and with escaped
  newlines in it. Both are read properly here (`text_of`, and unescaping in
  `safe_sql`); stringifying the object was what made DuckDB reject a valid query
  with `syntax error at or near "\"`.
