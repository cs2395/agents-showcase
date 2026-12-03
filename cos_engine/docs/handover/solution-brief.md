# Solution brief (1-page PRD): WhatsApp Chief of Staff

## Problem
A CEO runs the business across busy WhatsApp groups. Promises, questions and asks get buried, so balls get dropped: customers wait, and the CEO forgets what they owe and who owes them.

## Users
| User | Need |
|---|---|
| **CEO (owner)** | One short list of what's still open, and a fast way to reply |
| **Customers / team in the groups** | Answers and follow-ups without chasing |
| **Operator (FDE / IT)** | Runs it, sees cost and errors, fixes it fast |

## What it does
| Step | How |
|---|---|
| 1. Capture | WhatsApp linked-device bridge → webhook → n8n → Postgres (`cos_activity`, one row per message, `tenant_id` per customer) |
| 2. Find open loops | Parallel reader agents → closure check per item (RAG over later messages) → dedupe → editor agent |
| 3. Digest | Numbered list to the CEO on Telegram, 4x/day: "Waiting on you" / "Waiting on others" |
| 4. Reply | CEO dictates a voice reply per item → transcript on a confirm screen → **nothing sends without a tap** |
| 5. Ask the chat | "What did X say about Y?" → answer citing the exact message (`msg#N`) or "Not in the chat" |

## Success metrics (KPIs)
| KPI | Definition | Target | Now (real chat) |
|---|---|---|---|
| Open items found | Real open items in the right heading, out of 6 hand-labelled | ≥5/6 | 4/6 |
| Settled items hidden | Already-resolved items correctly left out, out of 8 | 8/8 | 8/8 |
| Extra items | Items shown that are not real open loops | ≤2 | 0 |
| Cited answer hit rate | Questions where a correct source message is cited, out of 20 | ≥16/20 | 16/20 |
| Jobs completed | Digest items closed per week + median time-to-close | rising | tracked from pilot start |
| Cost | Model spend per customer per day | ≤$0.20 | ~$0.01–0.05 |

## Non-goals (v1)
- No auto-sending: AI-drafted replies are v2, after the demo.
- No posting into customer groups by the bot.
- No financial or health data sent to models that may train on it (`data_collection: deny`).

## Cost
| Item | Monthly |
|---|---|
| WhatsApp bridge (per number) | ~$6 |
| Models via OpenRouter (hard daily cap) | ≤$6 per customer |
| Hosting (Railway service + n8n, shared) | ~$5–10 |
| **Total per customer** | **~$17–22** |

## Risks
See [limitations.md](limitations.md). Biggest: WhatsApp linked-device bridges are unofficial (account bans are rare but possible), and one open item type (end-of-deal "what's next") is still missed.
