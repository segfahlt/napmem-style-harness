# Labelling captured episodes and records

After a session is captured and derived (episodes assembled, nodes/relationships
extracted), labelling is how you judge that output — it turns raw extraction into
*training signal*. Every label is append-only (raw events are never edited, the
original record is never mutated — a correction *supersedes* it), so nothing is
lost and the history stays auditable.

There are four ways to label. They all go through the same code
(`napmem.derived.labels`), so a label applied anywhere is identical on disk — mix
and match freely.

## 1. The local web page (bulk labelling) — `napmem labels serve`

The fastest way to click through a lot of targets in a browser.

```bash
napmem labels serve                 # serves http://127.0.0.1:8765/ and opens a browser
napmem labels serve --port 9000      # pick a different port
napmem labels serve --no-browser     # don't auto-open
```

- Bound to **localhost only** — it's a single-user local tool, nothing is exposed
  to the network, no auth needed.
- Stdlib HTTP server, no extra dependencies.
- Episode cards: good / bad / 1-5 / skip. Record cards: confirm / wrong (reject) /
  outdated (retire) / edit… / skip.
- Header shows "N labelled · M pending".
- Stop with Ctrl-C.

Endpoints it exposes (for scripting): `GET /api/targets` (pending targets as
JSON), `GET /api/summary` (`{labelled, pending}`), `POST /api/label` with
`{"id", "verdict", "corrected_text"?, "note"?, "rating"?}`.

## 2. The TUI review screen — `/label` in `nsh`

Inside a `nsh` session (the full-screen TUI), type `/label` to step through
pending targets one at a time with one keystroke each. `/label` exists only in
the TUI: in line mode (`napmem chat`) it is not a command and would be sent to
the model as an ordinary message.

- `n` / `p` — next / previous
- episodes: `g` good, `b` bad, `1`-`5` rate
- records: `c` confirm, `x` reject (wrong), `r` retire (outdated), `e` edit
  (type the corrected text)
- `q` — quit

## 3. The CLI (one target at a time)

```bash
# episodes
napmem labels episode <episode_id> --good
napmem labels episode <episode_id> --bad
napmem labels episode <episode_id> --rate 4 --note "solid reasoning"

# records (nodes / relationships)
napmem labels record <derived_id> --confirm
napmem labels record <derived_id> --reject          # wrong (extractor error)
napmem labels record <derived_id> --retire          # outdated (reality drifted)
napmem labels record <derived_id> --correct "the corrected text"
```

## 4. Export → external tool → import (JSONL)

Use any external tool (Argilla, Label Studio, a spreadsheet, your editor), then
bring the labels back:

```bash
napmem labels export -o labels.jsonl            # everything current
napmem labels export --pending -o todo.jsonl     # only unlabelled targets
napmem labels export --type node -o nodes.jsonl  # just nodes

# ... edit labels.jsonl anywhere ...
napmem labels import labels.jsonl
```

- **Export line**: `{id, kind, episode, content, source_snippet, classification, labels}`
- **Import line**: `{id, verdict?, corrected_text?, note?, rating?}` — at least one
  label field. Idempotent (re-importing the same file is a no-op; latest wins).
- Unknown ids and malformed lines are counted and reported, never fatal.

## What the labels mean

| Target | Verdict | Meaning |
|--------|---------|---------|
| episode | good / bad | overall quality (maps to 5 / 1) |
| episode | confirm / reject | keep / discard the episode |
| episode | rate 1-5 | finer-grained quality |
| record | confirm | the extraction is right — keep it |
| record | reject | **wrong** — the extractor made a mistake (train on this) |
| record | retire | **outdated** — it was right, reality moved on (not the model's fault) |
| record | correct | fix the text (supersedes the record, keeps its type) |

`reject` vs `retire` both take the record out of the current set, but they record
a different reason — "wrong" and "outdated" are different lessons for training.

## Where labels live

As events/records in the same provenance graph (annotations on events, or
superseding records). `napmem labels export --pending` and the server's summary
are rebuilt from that log, so a round-trip is resumable and re-runnable. See
`docs/training.md` for how labelled data feeds dataset compilation and training.
