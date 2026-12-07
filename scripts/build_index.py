"""Build the search index (RAG) from the corpus.

    python scripts/build_index.py --data data                 # data/open/index.json
    python scripts/build_index.py --data data --private       # ALSO data/private/index.json (separate file)

The open and private indexes are separate files and are never merged on disk. Both stay under data/, which
Git ignores.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zastor.data import Corpus  # noqa: E402
from zastor.rag import Index  # noqa: E402


def split_title(text):
    """("Title", body) for the "Title\\n\\nbody" documents that scripts/fetch_wikipedia.py writes; else ("", text)."""
    head, sep, body = text.partition("\n\n")
    if sep and body.strip() and "\n" not in head and len(head) <= 120:
        return head.strip(), body.strip()
    return "", text


def build(corpus, private, max_chars, overlap):
    index = Index()
    for record in corpus.documents(private=private):
        title, body = split_title(record["text"])
        index.add_document(record["id"], body, source=record["source"], license=record["license"],
                           lang=record["lang"], title=title, private=private, max_chars=max_chars, overlap=overlap)
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--private", action="store_true", help="also build the private index (separate file)")
    p.add_argument("--max-chars", type=int, default=700)
    p.add_argument("--overlap", type=int, default=120)
    args = p.parse_args()
    corpus = Corpus(args.data)
    for private in ((False, True) if args.private else (False,)):
        index = build(corpus, private, args.max_chars, args.overlap)
        path = os.path.join(args.data, "private" if private else "open", "index.json")
        if not len(index):
            print(f"{'private' if private else 'open'}: no documents, nothing written")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        index.save(path)
        print(f"{'private' if private else 'open'}: {len(index):,} passages -> {path}")


if __name__ == "__main__":
    main()
