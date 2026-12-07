"""Ask the Zastor assistant a question from the command line.

    python scripts/ask.py "What is the capital of France?"
    python scripts/ask.py "..." --allow-fallback                  # this question may go to the fallback model
    python scripts/ask.py "..." --search-private --private-index data/private/index.json

By default the answer comes from the indexed sources only and nothing leaves this machine. The fallback is
used only if ZASTOR_FALLBACK is set in your .env AND you pass --allow-fallback. Private passages are only
sent to the fallback with --allow-private-to-fallback as well. The answer is text: nothing is run.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zastor.assistant import Assistant  # noqa: E402
from zastor.config import Settings  # noqa: E402
from zastor.fallback import make_provider  # noqa: E402
from zastor.rag import Index, merge  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--index", default="data/open/index.json")
    p.add_argument("--private-index", default="data/private/index.json")
    p.add_argument("--search-private", action="store_true")
    p.add_argument("--allow-fallback", action="store_true")
    p.add_argument("--allow-private-to-fallback", action="store_true")
    p.add_argument("--threshold", type=float, default=0.6)
    args = p.parse_args()

    settings = Settings()
    for w in settings.warnings:
        print("warning:", w, file=sys.stderr)
    indexes = []
    if os.path.exists(args.index):
        indexes.append(Index.load(args.index))
    if args.search_private:
        if not os.path.exists(args.private_index):
            sys.exit(f"{args.private_index} not found (python scripts/build_index.py --private)")
        indexes.append(Index.load(args.private_index))
    if not indexes:
        sys.exit(f"{args.index} not found: build it first (python scripts/build_index.py)")
    try:
        provider = make_provider(settings)
    except ValueError as e:
        sys.exit(str(e))
    assistant = Assistant(merge(*indexes), provider=provider, threshold=args.threshold)
    answer = assistant.ask(args.question, search_private=args.search_private, allow_fallback=args.allow_fallback,
                           allow_private_to_fallback=args.allow_private_to_fallback)
    print(answer.describe())
    print(f"\n[from: {answer.source} | confidence {answer.confidence:.2f} | {answer.reason}]")
    if answer.sent_to_fallback:
        print(f"[sent to {answer.sent_to_fallback['provider']}: the question and {answer.sent_to_fallback['passages']} "
              f"passage(s), {answer.sent_to_fallback['private_passages']} private]")


if __name__ == "__main__":
    main()
