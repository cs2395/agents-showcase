"""Live A2A demo: start the CoS "Ask the chat" agent as an A2A server, then the Meeting Prep agent
discovers its Agent Card and asks it questions over HTTP to write a pre-meeting brief.

  COS_CHAT_HISTORY=... COS_PARTICIPANTS=... python3 evals/cos_engine/demo_a2a_meeting_prep.py --person <name> --out brief.json
"""
import argparse, asyncio, json, socket, sys, threading, time
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cos_engine.a2a_link import build_app, meeting_prep_brief  # noqa: E402
from cos_engine.ask import answer                                # noqa: E402
from cos_engine.chat import load_history                         # noqa: E402
from cos_engine.llm import LLM                                   # noqa: E402
from cos_engine.retrieval import ChatIndex, LLMReranker          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--meeting", default="Call with {person} tomorrow about the order")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    msgs = load_history(); index = ChatIndex(msgs)
    cos_llm, prep_llm = LLM(), LLM()             # two agents, tracked separately

    async def cos_answer(q):
        return json.dumps(await asyncio.to_thread(answer, q, index, cos_llm, "the CEO", None, 6, LLMReranker(cos_llm)))

    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    base = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(build_app(base, cos_answer), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    t0 = time.time()
    out = asyncio.run(meeting_prep_brief(a.person, a.meeting.format(person=a.person), base, prep_llm))
    out.update(seconds=round(time.time() - t0, 1), cos_usage=cos_llm.usage, meeting_prep_usage=prep_llm.usage)
    server.should_exit = True
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(out["brief"]); print("\n", out["seconds"], "s", cos_llm.usage, prep_llm.usage)


if __name__ == "__main__":
    main()
