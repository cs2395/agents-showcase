"""Load a WhatsApp group history (one JSON message per line) into numbered messages.

Message numbers (msg#N) are the line number in the history file, so every answer and eval label
can cite one exact, checkable message. Participant names/sides come from a separate JSON file
({"<sender id>": {"name": "...", "side": "owner" | "other"}}), kept outside git like the chat itself.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Message:
    n: int            # line number in the history file -> cited as msg#n
    ts: str           # ISO timestamp
    who: str          # display name
    side: str         # "owner" (CEO + team) or "other"
    text: str
    tenant: str       # which customer owns this chat; search never crosses tenants

    @property
    def id(self) -> str:
        return f"msg#{self.n}"

    def line(self) -> str:
        return f"{self.n}. [{self.ts[:10]}] {self.who}: {self.text}"


def load_history(path: str | Path | None = None, participants: str | Path | dict | None = None,
                 tenant: str | None = None) -> list[Message]:
    path = path or os.environ["COS_CHAT_HISTORY"]
    participants = participants or os.environ.get("COS_PARTICIPANTS")
    names = participants if isinstance(participants, dict) else (json.loads(Path(participants).read_text()) if participants else {})
    tenant = tenant or os.getenv("COS_TENANT", "default")
    out: list[Message] = []
    for n, raw in enumerate(Path(path).read_text().splitlines(), 1):
        if not raw.strip():
            continue
        r = json.loads(raw)
        if r.get("type") == "system":
            continue
        p = names.get(r.get("who", ""), {})
        text = (r.get("text") or "").strip()
        for sid, info in names.items():           # "@<id>" mentions -> "@Name"
            text = text.replace(f"@{sid}", f"@{info['name']}")
        out.append(Message(n=n, ts=r.get("ts", ""), who=p.get("name", r.get("who", "?")),
                           side=p.get("side", "other"), text=text, tenant=tenant))
    return out


def transcript(msgs: list[Message]) -> str:
    return "\n".join(m.line() for m in msgs)
