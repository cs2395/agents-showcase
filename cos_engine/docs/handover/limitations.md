# Known limitations and failure modes

| # | Limitation | How you'd notice | What to do |
|---|---|---|---|
| 1 | **Misses some open items** (finds 4 of 6 on the real eval chat), especially end-of-deal "what must the customer decide next" and very old unanswered price asks | CEO says "you missed X" | Add the case to the answer key, re-run `run_open_loops_eval.py`, tune the reader prompt; never ship a prompt change that lowers the 14-check score |
| 2 | **Unofficial WhatsApp bridge** (linked device, not Meta's Business API) | Session shows Disconnected; no new rows in `cos_activity` | Re-link by QR; keep one linked-device slot free (WhatsApp allows 4); WhatsApp can temporarily block new links after repeated attempts, so wait a few hours |
| 3 | **Per-message capture has no context**: a "yes" or "done" alone means little | Duplicate or stale items | The closure check and editor agent remove most; the dedupe step drops repeats |
| 4 | **Answers only from the chat**, never from the web or model memory | "Not in the chat" for things discussed by phone | Expected by design; the CEO can add a note to the chat |
| 5 | **Model provider outage** | `llm_retry` events in the trace, then an error | Calls retry 429/5xx/timeouts at 1s, 2s, 4s; after that the run fails loudly, never silently; switch `COS_MODEL` to a backup model |
| 6 | **Daily spend cap reached** | Bot replies "budget limit reached" | Cap resets at midnight UTC; raise only with owner OK |
| 7 | **Free-tier database pauses** when idle | Writes fail after a quiet week | Unpause in the Supabase dashboard; move to paid tier before a second customer |
| 8 | **Voice transcription errors** on names and numbers | Wrong word on the confirm screen | The confirm screen is the guard: CEO edits or re-records before sending |
| 9 | **One tenant per deployment** today | — | Tenant filter is enforced in search and MCP tools; multi-tenant hosting needs the per-customer Hermes install |
