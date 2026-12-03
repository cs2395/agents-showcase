# Runbook: deploy, monitor, debug

Secrets live in Doppler only, never in the repo, `.env` files or chat.

## Components
| Part | Where it runs | What breaks if it's down |
|---|---|---|
| WhatsApp bridge session | Bridge provider (linked device) | No new messages captured |
| Capture workflow | n8n (Railway) | No new rows |
| `cos_activity` table | Supabase Postgres, RLS on, `tenant_id` per customer | Nothing stored or read |
| CoS agent + digest cron | Hermes service on Railway (always-on + volume) | No digest, no replies |
| Models | OpenRouter, `data_collection: deny`, daily hard cap | Agent errors after retries |

## Deploy a new customer
| # | Step | Check |
|---|---|---|
| 1 | Run the Hermes 1-command install with the customer's `tenant_id` | Service healthy on Railway |
| 2 | Add the customer's secrets in Doppler (bridge key, webhook secret, bot token) | Names present, values never printed |
| 3 | Create the bridge session, point its webhook at the n8n capture URL, link by QR | Session shows Connected |
| 4 | Replay 1 past message through the webhook under a test tenant | 1 row written, then deleted |
| 5 | Run the eval: `python3 evals/cos_engine/run_open_loops_eval.py --gold gold.json --runs 3` | Score ≥ last release |
| 6 | Turn on the digest cron | First digest arrives |

## Daily health checks
| Check | Healthy |
|---|---|
| Rows in `cos_activity` today | >0 on a business day |
| Bridge session status | Connected |
| OpenRouter spend vs cap | Below cap |
| Digest delivered at each slot | Yes |

## Debug playbook
| Symptom | Likely cause | Fix |
|---|---|---|
| No new rows | Bridge disconnected, or webhook URL/secret mismatch | Re-link QR; check the webhook URL and secret in the bridge dashboard |
| Rows but no digest | Cron paused, or budget cap hit | Check the cron list on the Hermes service; check spend |
| Digest full of old items | Replayed history written under the live tenant | Move those rows to a hold tenant |
| Agent errors | Model outage or bad key | Look for `llm_retry` events; switch `COS_MODEL`; rotate the key in Doppler |
| n8n crash loop after redeploy | Encryption key changed | Set `N8N_ENCRYPTION_KEY` explicitly as a service variable |

## Roll back
Railway keeps past deployments: Service → Deployments → pick the last good one → Redeploy. Prompt and skill changes are files on the volume: keep a dated copy before editing.

## Rotate a key
Create the new key at the provider → update it in Doppler → redeploy the service → revoke the old key → confirm one digest runs.
