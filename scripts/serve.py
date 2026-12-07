"""Run the local Zima API (127.0.0.1 only) and, if configured, the Telegram bot.

    ZASTOR_TOKEN=... python scripts/serve.py --index data/open/index.json [--telegram]

Secrets come from the environment or an untracked .env: ZASTOR_TOKEN, TELEGRAM_BOT_TOKEN, TELEGRAM_OWNER_ID.
The server refuses a non-loopback address. Nothing here runs commands.
"""

import argparse
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zastor.assistant import Assistant  # noqa: E402
from zastor.config import Settings  # noqa: E402
from zastor.fallback import make_provider  # noqa: E402
from zastor.rag import Index, merge  # noqa: E402
from zastor.server import ZimaAPI, make_server  # noqa: E402
from zastor.telegram import TelegramBot  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", default="data/open/index.json")
    p.add_argument("--private-index", default="data/private/index.json")
    p.add_argument("--allow-private", action="store_true", help="let requests search private notes")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--telegram", action="store_true")
    args = p.parse_args()
    s = Settings()
    for w in s.warnings:
        print("warning:", w, file=sys.stderr)
    indexes = [Index.load(args.index)] if os.path.exists(args.index) else []
    if args.allow_private and os.path.exists(args.private_index):
        indexes.append(Index.load(args.private_index))
    if not indexes:
        sys.exit("no index found: python scripts/build_index.py")
    api = ZimaAPI(Assistant(merge(*indexes), provider=make_provider(s)), allow_private=args.allow_private,
                  open_hosts=s.open_hosts)
    try:
        server = make_server(api, s.zima_token, args.host, args.port)
    except ValueError as e:
        sys.exit(str(e))
    if args.telegram:
        bot = TelegramBot(s.telegram_token, s.telegram_owner_id, api)
        def loop():
            while True:
                try:
                    bot.poll_once()
                except RuntimeError as e:
                    print(e, file=sys.stderr)
        threading.Thread(target=loop, daemon=True).start()
    print(f"Zima API on http://{args.host}:{args.port} (this computer only)")
    server.serve_forever()


if __name__ == "__main__":
    main()
