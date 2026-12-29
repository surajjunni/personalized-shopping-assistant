"""Chat in the terminal: python -m shopping_assistant"""
import argparse
import json
import os

from .pipeline import Assistant, Session, build_assistant
from .providers import LLMConfigError


def start(prog: str, web: bool = False) -> tuple[argparse.Namespace, Assistant]:
    """Options and startup shared by the terminal and the web page."""
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument("--user", default="demo", help="whose preferences to use")
    ap.add_argument("--db", default="shop.db")
    ap.add_argument("--llm", default=os.environ.get("SHOPPING_LLM", "ollama"),
                    help='"ollama" (default), "ollama:<model>", "openai:<model>", "anthropic[:<model>]", or "rules" for no LLM')
    ap.add_argument("--write", action="store_true", help="let the LLM write the intro and reasons too (slower)")
    ap.add_argument("--basic-search", action="store_true", help="skip neural embeddings: faster first start, weaker results")
    ap.add_argument("--rerank", action="store_true", help="add a neural reranker: slightly better results, about 0.3 s slower per search")
    if not web:
        ap.add_argument("--trace", action="store_true", help="print what the pipeline did")
    else:
        ap.add_argument("--port", type=int, default=8765)
        ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = ap.parse_args()
    if not args.basic_search:
        print("Preparing neural search (the first start downloads a 67 MB model and embeds the catalog, about 1 minute per 4,000 products)...")
    try:
        bot = build_assistant(args.db, llm=args.llm, write=args.write, neural=not args.basic_search, rerank_model=args.rerank)
    except LLMConfigError as e:
        raise SystemExit(f"LLM setup problem: {e}")
    return args, bot


def main() -> None:
    args, bot = start("shopping_assistant")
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
