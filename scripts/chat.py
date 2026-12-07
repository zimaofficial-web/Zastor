"""Chat with Zima in the terminal. Start the API first:  python scripts/serve.py

    python scripts/chat.py [--port 8765]

The token comes from ZASTOR_TOKEN in your environment or the untracked .env. Nothing is sent anywhere but
127.0.0.1; the outside model is used only for a question you start with /outside.
"""

import argparse
import os
import sys
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zastor.chat import ChatError, Client, run  # noqa: E402
from zastor.config import Settings  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    s = Settings()
    for w in s.warnings:
        print("warning:", w, file=sys.stderr)
    try:
        client = Client(s.zima_token, args.port)
    except ChatError as e:
        sys.exit(str(e))
    run(client, opener=webbrowser.open)


if __name__ == "__main__":
    main()
