"""Fetch a small sample of Wikipedia introductions into the open corpus (CC-BY-SA 4.0).

    python scripts/fetch_wikipedia.py --lang en --articles 2000
    python scripts/fetch_wikipedia.py --lang fr --articles 2000

Uses the public MediaWiki API: random articles, introduction text only, 20 per request, one request per
second, with a descriptive User-Agent. This is for a small sample (a baseline, a notebook). For bulk data
use the official dumps instead of hammering the API.

Wikipedia text is CC-BY-SA: the corpus records it as such, and the data card may have to carry the same
licence (see docs/DATA.md). Run it where the network allows en/fr.wikipedia.org (your computer, Kaggle,
Colab). NOTE: tested only against recorded API answers, not against the live service.
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zastor.data import Corpus  # noqa: E402

USER_AGENT = "ZastorResearch/0.1 (https://github.com/zimaofficial-web/Zastor; small open-data baseline)"
MIN_CHARS = 200
SKIP_MARKERS = ("may refer to", "peut désigner", "peut faire référence")      # disambiguation pages


def api_url(lang, limit=20):
    params = {
        "action": "query", "format": "json", "formatversion": "2", "generator": "random",
        "grnnamespace": "0", "grnlimit": str(limit), "prop": "extracts", "exintro": "1", "explaintext": "1",
        "exlimit": str(limit), "maxlag": "5",
    }
    return f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)


def parse_pages(payload):
    """(title, text) pairs from an API answer; drops short pages and disambiguation pages."""
    pages = (payload.get("query") or {}).get("pages") or []
    for page in pages:
        title, text = page.get("title", ""), (page.get("extract") or "").strip()
        if len(text) < MIN_CHARS or any(m in text[:300].lower() for m in SKIP_MARKERS):
            continue
        yield title, f"{title}\n\n{text}"


def http_get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch(corpus, lang, articles, get=http_get, pause=1.0, log=print, sleep=time.sleep):
    added = 0
    while added < articles:
        payload = get(api_url(lang))
        if "error" in payload:                     # e.g. the servers are lagging: wait and retry
            log(f"API said: {payload['error'].get('code')}; waiting")
            sleep(max(pause, 5))
            continue
        for _, text in parse_pages(payload):
            if corpus.add(text, source=f"wikipedia-{lang}", license="cc-by-sa-4.0", lang=lang) == "added":
                added += 1
        log(f"{added}/{articles} added")
        sleep(pause)
    return added


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", choices=("en", "fr"), required=True)
    p.add_argument("--articles", type=int, default=1000)
    p.add_argument("--data", default="data")
    args = p.parse_args()
    fetch(Corpus(args.data), args.lang, args.articles)
    print(json.dumps(Corpus(args.data).report(), indent=2))


if __name__ == "__main__":
    main()
