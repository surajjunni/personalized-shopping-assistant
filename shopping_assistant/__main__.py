"""Chat in the terminal: python -m shopping_assistant"""
import argparse
import json
import os

from .pipeline import Session, build_assistant
from .providers import LLMConfigError


def main() -> None:
    ap = argparse.ArgumentParser(prog="shopping_assistant")
    ap.add_argument("--user", default="demo", help="whose preferences to use")
    ap.add_argument("--db", default="shop.db")
    ap.add_argument("--llm", default=os.environ.get("SHOPPING_LLM", "ollama"),
                    help='"ollama" (default), "ollama:<model>", "openai:<model>", "anthropic[:<model>]", or "rules" for no LLM')
    ap.add_argument("--write", action="store_true", help="let the LLM write the intro and reasons too (slower)")
    ap.add_argument("--neural", action="store_true", help="neural embeddings and reranker (downloads two small models on first use)")
    ap.add_argument("--trace", action="store_true", help="print what the pipeline did")
    args = ap.parse_args()
    try:
        bot = build_assistant(args.db, llm=args.llm, write=args.write, neural=args.neural)
    except LLMConfigError as e:
        raise SystemExit(f"LLM setup problem: {e}")
    session = Session(args.user)
    print("Tell me what you're shopping for. Commands: /new (new session), /erase (delete everything saved about you), /quit")
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == "/quit":
            break
        if message == "/new":
            session = Session(args.user)
            print("New session. Saved preferences still apply.")
        elif message == "/erase":
            if input(f"Permanently delete everything saved for '{args.user}'? Type yes: ").strip() == "yes":
                print(f"Deleted {bot.memory.erase_user(args.user)} records.")
                session = Session(args.user)
        elif message:
            try:
                reply = bot.handle(session, message)
            except LLMConfigError as e:
                raise SystemExit(f"LLM setup problem: {e}")
            print(reply.text)
            if why := reply.trace.get("extractor_fallback"):
                print(f"[LLM unavailable ({why}); basic parsing used for this turn]")
            if args.trace:
                print(json.dumps(reply.trace, indent=1, default=str))


if __name__ == "__main__":
    main()
