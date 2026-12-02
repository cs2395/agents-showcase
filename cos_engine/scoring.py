"""Score CoS open-loops output against a hand-labelled answer key (same scorer as the earlier CoS evals).

Answer key items: open ones must appear under the right heading; settled (closed) ones must NOT appear.
"14 checks" on the real chat = 6 real open items in the right heading + 8 settled items not shown.
Matching = word overlap (>= 0.5 of the shorter side) between the key's what/quote/who and the agent's line.
"""
import re
import unicodedata

LABELS = {"WAITING ON YOU": "Waiting on you", "WAITING ON OTHERS": "Waiting on others", "TO-DOS": "To-dos",
          "NOBODY ANSWERED": "Nobody answered", "\u2014": "\u2014"}


def label(bucket):
    return LABELS.get(bucket, bucket)


# --- Matching ----------------------------------------------------------------
STOP = set("the a an and or of to for in on at is was be been with that this it i you he she they we him her them my your his".split())

def tokens(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return {w for w in re.findall(r"[a-z0-9$£€]+", s) if w not in STOP and len(w) > 2}

def overlap(a, b):
    """Jaccard-ish score weighted toward the shorter side, so a long agent line still matches a short label."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))

MATCH_THRESHOLD = 0.5

# --- Scoring -----------------------------------------------------------------
def score(gold, actual):
    """gold: list of labelled items. actual: parsed agent output. Returns checks + totals."""
    checks, used = [], set()
    for g in gold:
        needle = " ".join(filter(None, [g.get("what", ""), g.get("quote", ""), g.get("who", "")]))
        best, best_score = None, 0.0
        for i, a in enumerate(actual):
            if i in used:
                continue
            s = overlap(needle, a["text"])
            if s > best_score:
                best, best_score = i, s
        found = best is not None and best_score >= MATCH_THRESHOLD
        match = actual[best] if found else None
        if found:
            used.add(best)

        right_bucket = found and match["bucket"] == g["bucket"].upper()
        if g.get("closed"):
            # A resolved loop must NOT appear. Listing it is noise in the owner's digest.
            passed = not found
            kind = "must not appear (already settled in the chat)"
        else:
            passed = right_bucket
            kind = f"must appear under {label(g['bucket'])}"
        checks.append({
            "id": g.get("id", ""), "kind": kind, "what": g.get("what", ""),
            "quote": g.get("quote", ""), "who": g.get("who", ""),
            "expected_bucket": g["bucket"].upper() if not g.get("closed") else "—",
            "actual": match["text"] if match else "(not listed)",
            "actual_bucket": match["bucket"] if match else "—",
            "confidence": round(best_score, 2), "passed": passed,
            "found": found, "right_bucket": right_bucket,
        })

    invented = [a for i, a in enumerate(actual) if i not in used]
    return checks, invented


def summary(checks, invented):
    op = [c for c in checks if c["expected_bucket"] != "\u2014"]
    cl = [c for c in checks if c["expected_bucket"] == "\u2014"]
    return {"passed": sum(c["passed"] for c in checks), "total": len(checks),
            "found": sum(c["found"] for c in op), "right_bucket": sum(c["right_bucket"] for c in op),
            "open_items": len(op), "settled_hidden": sum(c["passed"] for c in cl), "settled_items": len(cl),
            "extra": len(invented), "fails": [c["id"] for c in checks if not c["passed"]]}
