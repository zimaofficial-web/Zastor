"""The data pipeline: every document carries its source and licence, and open and private data never mix.

    corpus = Corpus("data")                      # data/open/docs.jsonl and data/private/docs.jsonl
    corpus.add(text, source="wikipedia-fr", license="cc-by-sa-4.0", lang="fr")   -> "added"
    corpus.add(text, source="my-notes", license="private", lang="en", private=True)

Rules enforced here (see docs/DATA.md):
  * the open corpus only accepts licences on the allow-list; unknown licences are refused;
  * private documents go to their own folder and can never be written to the open corpus;
  * text that contains something shaped like a credential is refused, in both corpora;
  * exact duplicates are dropped; texts are NFC-normalised; very short texts are dropped.
The data folder is ignored by Git. Private data and weights trained on it are never published.
"""

import hashlib
import json
import os
import unicodedata
from collections import Counter

from .secrets import find_secrets

# Licences whose text we may train on and mention in a public model card. Share-alike ones are kept
# separate in the report because they can oblige the model's data card to carry the same licence.
OPEN_LICENSES = {
    "cc0-1.0", "public-domain", "cc-by-4.0", "cc-by-3.0", "odc-by", "mit", "apache-2.0", "bsd-3-clause",
    "cc-by-sa-4.0", "cc-by-sa-3.0",
}
SHARE_ALIKE = {"cc-by-sa-4.0", "cc-by-sa-3.0"}
PRIVATE_LICENSE = "private"
# Text written by a model is never added to a corpus: not by the fallback, not by Zastor itself.
MODEL_OUTPUT_LICENSES = {"fallback", "model-output", "ai-generated", "llm-output", "synthetic"}

LANGUAGES = ("en", "fr")
MIN_CHARS = 20


def normalize(text):
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").strip()


def doc_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def is_heldout(ident, percent=5):
    """True for about `percent`% of documents, chosen by a hash of the id: the same documents every time,
    whatever the order they were added in, and both languages end up in the held-out set."""
    return int(ident, 16) % 100 < percent


class Corpus:
    def __init__(self, root, languages=LANGUAGES):
        self.root = root
        self.languages = tuple(languages)
        self._seen = {False: set(), True: set()}
        for private in (False, True):
            for record in self._read(private):
                self._seen[private].add(record["id"])

    def _path(self, private):
        return os.path.join(self.root, "private" if private else "open", "docs.jsonl")

    def _read(self, private):
        path = self._path(private)
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def add(self, text, *, source, license, lang, private=False):
        """Add one document. Returns "added" or the reason it was refused."""
        license = license.strip().lower()
        if license in MODEL_OUTPUT_LICENSES or source.strip().lower().startswith(("fallback", "model-output")):
            return "model_output_not_allowed"
        if private:
            if license != PRIVATE_LICENSE:
                return "private_needs_private_license"
        elif license == PRIVATE_LICENSE:
            return "private_in_open_corpus"       # the two corpora never mix
        elif license not in OPEN_LICENSES:
            return "unknown_license"
        if lang not in self.languages:
            return "unsupported_language"
        text = normalize(text)
        if len(text) < MIN_CHARS:
            return "too_short"
        if find_secrets(text):
            return "contains_secret"
        ident = doc_id(text)
        if ident in self._seen[private] or ident in self._seen[not private]:
            return "duplicate"
        path = self._path(private)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        record = {"id": ident, "source": source, "license": license, "lang": lang, "text": text}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._seen[private].add(ident)
        return "added"

    def documents(self, private=False):
        return self._read(private)

    def texts(self, private=False):
        for record in self._read(private):
            yield record["text"]

    def report(self, private=False):
        """Counts per licence, source and language: the start of the data card."""
        licenses, sources, langs, chars = Counter(), Counter(), Counter(), 0
        for record in self._read(private):
            licenses[record["license"]] += 1
            sources[record["source"]] += 1
            langs[record["lang"]] += 1
            chars += len(record["text"])
        return {
            "documents": sum(licenses.values()),
            "characters": chars,
            "by_license": dict(licenses),
            "by_source": dict(sources),
            "by_language": dict(langs),
            "share_alike_documents": sum(n for lic, n in licenses.items() if lic in SHARE_ALIKE),
        }
