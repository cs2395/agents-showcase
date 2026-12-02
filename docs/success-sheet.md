# Success sheet (template filled for the made-up customers)

Agreed with the customer before go-live. Every number here is measured by a script in `evals/`.

## Chief of Staff (CEO's WhatsApp groups)

| Measure | Target | How it is measured | Latest |
|---|---|---|---|
| Open items found | ≥ 8 of 9 in the answer key | `evals/run_cos_eval.py`, 3 runs | 9/9 (parallel), 8/9 (single agent) |
| Settled items wrongly shown | ≤ 1 | same | 1 (AC2, judgment call) |
| Digest length | 8–15 items | items shown | 8–10 |
| Cost per digest | < 1¢ | tracing | ~0.1¢ |

**What the agent may do alone:** read groups, build the digest, draft replies.
**What needs the CEO's tap:** sending any message. Nothing is sent without a confirm.

## Support agent (company help center)

| Measure | Target | How it is measured | Latest |
|---|---|---|---|
| Resolution rate | ≥ 80% (3-run average) | `evals/run_docs_eval.py`, 20 tickets | 82% (75–85%) |
| Answers without a source | 0 | Pydantic rule: no citation ⇒ must escalate | 0 |
| Quotes that are not in the source | 0 | citation check | 0–1 per run |
| Out-of-scope tickets escalated | 4 of 4 | answer key T17–T20 | 3–4 of 4 |
| Cost per ticket | < 0.1¢ | tracing | ~0.05¢ |
| p95 latency per AI call | < 5 s | tracing | 2.8 s |

**What the agent may do alone:** answer from the help center, with citations.
**What goes to a human:** anything not in the docs, refund exceptions, ownership changes, legal or compliance terms (BAA/HIPAA). It files a ticket via `create_ticket`.
