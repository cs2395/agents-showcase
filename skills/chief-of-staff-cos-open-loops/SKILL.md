---
name: chief-of-staff-cos-open-loops
description: Read an exported work chat (WhatsApp, Telegram, Slack or similar) and give the owner their to-dos and dropped balls (who is waiting on them, who they are waiting on) in Open Loops format
version: 0.1.0
author: Velo (Nodem.ai)
license: Commercial
---
# CoS Open Loops
Acts like a human Chief of Staff reading one work chat for a busy owner.
Produces a short list they can act on in under a minute. No commentary.
## When to Use
- The user sends or names an exported chat file (e.g. .txt from WhatsApp "Export chat", or a Telegram or Slack export) and asks for to-dos, open loops, or "what's waiting on me".
- The user asks "what do I owe people in <group>?" or "who hasn't answered me?".
## Inputs
- chat_file: path to the exported .txt (e.g. ~/demo/team-chat.txt)
- owner: the owner's display name exactly as it appears in the export (e.g. "Alex - CEO")
- today: today's date. Default: system date.
## Procedure
1. Read chat_file. For each message get sender, time and text (WhatsApp lines look like [MM/DD/YY, HH:MM:SS] Name: text; other exports use their own format); lines without a timestamp continue the previous message. Ignore system lines (joined, left, changed icon, "<Media omitted>", "This message was deleted").
2. Focus on the last 30 days.
3. Four buckets: WAITING ON YOU, WAITING ON OTHERS, TO-DOS, NOBODY ANSWERED.
4. Drop closed items (later message answers/delivers/confirms done).
5. Each item: who, what (one line), when (relative), source quote (max 12 words).
6. Urgency: tag each item DUE TODAY (needed today, overdue, or someone said "today/asap/urgent/now"), NEXT 3 DAYS (a date or day within 3 days, or "this week/tomorrow"), or LATER. Use today's date to resolve relative days. If no date is stated, judge from context (customer or money waiting = sooner) and never invent a deadline.
7. Rank inside each group: oldest first, then money/deadline/customer waiting.
8. Number items 1, 2, 3... down the whole list.
9. If owner replies "N done"/"N defer <day>"/"N drop", update list.
## Output format
Group by urgency, not by type. Each line starts with who owes whom, in plain words.
*<Owner first name>, open loops: <group name>* (<weekday> <time>)
🔴 *TODAY*
1. You owe <Who>: <what> (asked <when>)
🟡 *NEXT 3 DAYS*
2. <Who> owes you: <what> (due <day>)
*LATER*
3. To-do: <what>
4. No answer yet: <Who> asked <question> (<when>)
Next: reply "1 done" or "2 defer Fri".
Leave out empty groups. Keep under 20 lines. No codes, counts or index lists.
## Pitfalls
- No invented items — every item must trace to a quote.
- Do not treat greetings/thanks/emojis as requests.
- Chat contains customer data — do not send anywhere except model run and owner.
