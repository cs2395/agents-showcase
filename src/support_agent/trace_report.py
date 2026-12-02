"""Summarise trace files: calls, cost, latency (p50/p95) per agent. Writes traces/report.html."""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0


def main(paths: list[str]) -> None:
    rows = [json.loads(l) for p in paths for l in Path(p).read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[(r["label"], r["agent"], r["model"])].append(r)
    lines = ["| Run | Agent | Model | AI calls | Tokens in/out | Cost | p50 s | p95 s |", "|---|---|---|---|---|---|---|---|"]
    html = ["<table><tr><th>Run</th><th>Agent</th><th>Model</th><th>AI calls</th><th>Tokens in/out</th><th>Cost</th><th>p50 s</th><th>p95 s</th></tr>"]
    for (label, agent, model), rs in sorted(by.items()):
        s = [r["seconds"] for r in rs]
        cells = [label, agent, model, len(rs), f'{sum(r["input_tokens"] for r in rs):,}/{sum(r["output_tokens"] for r in rs):,}',
                 f'${sum(r["cost_usd"] for r in rs):.4f}', f"{statistics.median(s):.1f}", f"{pct(s, .95):.1f}"]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
        html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    html.append("</table>")
    total = sum(r["cost_usd"] for r in rows)
    print("\n".join(lines) + f"\n\nTotal: {len(rows)} AI calls, ${total:.4f}")
    out = Path(paths[0]).parent / "report.html"
    out.write_text("<!doctype html><meta charset=utf-8><title>Trace report</title><style>body{font:14px system-ui;margin:24px}"
                   "td,th{border:1px solid #ccc;padding:4px 8px}</style><h1>Trace report</h1>"
                   f"<p>{len(rows)} AI calls, total ${total:.4f}</p>" + "".join(html))


if __name__ == "__main__":
    main(sys.argv[1:])
