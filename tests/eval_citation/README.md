# End-to-end citation question set (T84)

Thirty knowledge questions per locale (`en`, `tr`; the Turkish file is test data for the i18n
layer, D-125) with the same ids in both. The set measures the whole knowledge path of a real
stack, not retrieval alone: the router must send the question to `search_knowledge`, vehicle-mcp
must retrieve the right passage, `chat/knowledge.py` must keep it above the relevance floor, and
the `/chat` response must list it in `sources`. The retrieval-only counterpart is
`vehicle-mcp/tests/retrieval_eval/`.

## What is in it

| Stratum | Items | `cite` |
|---|---:|---|
| fault knowledge (how/what/why about one catalog fault, rider wording, Turkish slang such as "kaçırma", "konjektör", "furş") | 20 | fault id(s) |
| platform docs (CL250 electrical baseline, speed-wobble detector) | 4 | `#<section>` |
| out of library (general knowledge, cooking, finance, a car) | 6 | `[]` |

Every item carries `cite`, the list of acceptable sources (any one counts). A fault id must equal
the source id; `#<section>` must end the section part of a `docs#...` source id, so the same
section of any document counts. An empty list expects no source at all: a cited passage for an
out-of-library question is a false citation. Answerable items accept only `search_knowledge`;
out-of-library items also accept no tool.

The questions were written for this set from the displayable fault catalog (31 entries, defs
v0.36.0) and `vehicle-defs/docs/ideas/`. None of them appears in the dev set, the held-out set or
the vehicle-mcp retrieval eval.

## Metrics (`scores.citation` of the eval JSON, also in `--summary-md`)

- `recall_at_1` / `recall_at_3`: share of answerable items whose expected source is the first /
  among the (at most three) cited sources. An item routed elsewhere, or answered with "nothing in
  the library", is a miss.
- `mrr`: mean reciprocal rank of the expected source.
- `routed_to_knowledge`: answerable items the router sent to `search_knowledge`. Separates a
  routing miss from a retrieval miss, except when no passage passes the floor and `/chat` falls back
  to a general answer: the response then names no tool, so that retrieval miss counts as unrouted.
- `no_source`: answerable items that came back without any source (floor or routing).
- `false_citations` / `out_of_library`: out-of-library items that still cited a source.
- `misses`: ids whose expected source was not cited.

## How to run

Needs a running vehicle-server with the chat extra and a vehicle-mcp that has a built knowledge
index (`vehicle-mcp-index build`, see vehicle-mcp's `tests/retrieval_eval/README.md`; the e5 model
is downloaded on the first build):

```bash
uv run vehicle-server chat-eval --base-url http://127.0.0.1:8000 \
  --token-file ~/.vehicle-token --locale tr \
  --spec tests/eval_citation/spec.json --suite-name citation \
  --out /tmp/citation-tr.json --summary-md /tmp/citation-tr.md
```

Run once with the default retrieval settings and once with
`VEHICLE_MCP_RAG_LOCALE_OVERRIDES=1` on the vehicle-mcp side to compare the opt-in Turkish
settings end to end. Put the variable in the command,
`VEHICLE_MCP_COMMAND="env VEHICLE_MCP_RAG_LOCALE_OVERRIDES=1 vehicle-mcp"`: exported only for
vehicle-server it may not reach the subprocess, and both runs would silently measure the defaults.

## Honest limits

- Thirty items per locale: about +/- 15 points at 95 %; read it as a direction, not a score.
- The same author (Claude) wrote the router tables, the catalog wording and these questions, so
  it is an optimistic bound. Real rider questions remain the stronger check.
- Do not tune the router or the retrieval on this set. Add new items to a new set instead.
