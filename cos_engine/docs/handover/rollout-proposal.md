# CEO rollout proposal + pricing / ROI

A 1-page proposal for a CEO who runs their business on WhatsApp. All hours-saved figures are **assumptions to confirm in the pilot**, not measured results.

## Rollout (4 weeks)
| Week | What happens | Exit check |
|---|---|---|
| 0 | Discovery call: which groups matter, what "dropped ball" means to this CEO, consent from group admins | Signed scope + consent |
| 1 | Link the WhatsApp bridge, back-test on 30 days of history, hand-label 6–10 real open items | Eval: ≥5/6 found, 0 settled items shown |
| 2 | Shadow mode: digest goes to the CEO only, CEO marks each item right/wrong | ≥80% of items marked useful |
| 3 | Voice replies on (confirm screen, nothing auto-sends) | CEO closes items from the digest |
| 4 | Review: jobs completed, time-to-close, cost; decide go/no-go | Go = paid plan starts |

## Pricing
| Plan | Price | Includes |
|---|---|---|
| **Pilot** | $0 for 4 weeks (or $199 one-off setup) | Setup, back-test, weekly review call |
| **CEO plan** | $149/mo | 1 WhatsApp number, up to 10 groups, 4 digests/day, voice replies, ask-the-chat |
| **Team plan** | $99/mo per extra exec | Same, per added number |

**Unit cost** (see [solution-brief.md](solution-brief.md)): ~$17–22/mo per customer, so gross margin is ~85% at $149.

**Price anchors** (public, checked Oct–Nov 2026): managed Hermes agent offers ~$97/mo; WhatsApp assistant tools ~$25/mo. The $149 plan is justified only if the pilot shows the time saved below.

## ROI (assumptions, to measure in the pilot)
| Input | Assumption |
|---|---|
| Time a CEO spends re-reading groups to find open asks | 30 min/day |
| Share of that the digest replaces | 60% |
| CEO time value | $150/h |
| **Time saved** | ~18 min/day ≈ 6.5 h/month |
| **Value** | ≈ $975/month vs $149 price → **~6.5x** |

Plus the harder-to-price win: fewer customers left waiting (tracked as items closed and median time-to-close).

## What we measure (from day 1)
| Metric | Source |
|---|---|
| Items surfaced / marked useful | Digest taps |
| Items closed + median time-to-close | `cos_activity` status changes |
| Cost per day | OpenRouter usage per tenant |
| Misses reported by CEO | Added to the answer key; re-run eval |
