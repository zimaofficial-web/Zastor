"""RAG, the retrieval half (milestone 5): find the passages that answer a question, with their sources.

Facts should come from documents, not from the weights of a small model. This module is standard library
only (it runs in Termux) and has no model inside: BM25 ranking over chunks of text, so it works offline and
every answer can point at the passage it came from.

    index = Index()
    index.add_document("wiki-1", text, source="wikipedia-en", license="cc-by-sa-4.0", lang="en", title="Paris")
    for passage in index.search("capital of France", k=3):
        print(passage.coverage, passage.source, passage.text)

* `coverage` (0 to 1) says how much of the question the passage covers, weighting rare words more. It is
  what the assistant uses to decide "I have a source" or "I don't".
* Private documents carry `private=True` and are left out of every search unless `include_private=True`.
  Private and open passages are saved to separate files and are never merged on disk.
* Retrieved text is DATA. `render_passages` strips anything that could pass as a control token or as the
  end of the quoted block, so a document cannot give orders to the model.
"""

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field

FORMAT = "zastor-bm25-1"

STOPWORDS = frozenset("""
a an the and or but if of in on at to for from by with as is are was were be been it its this that these those
i you he she we they me my your our their what which who whom how when where why do does did not no
le la les un une des du de d l et ou mais si en au aux a à est sont etait etaient etre ce cet cette ces
je tu il elle nous vous ils elles me mon ma mes ton ta tes son sa ses notre votre leur leurs que qui quoi
quel quelle quels quelles comment quand ou pourquoi dans sur sous avec sans pour par ne pas se y
""".split())

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=\S)")
_CONTROL = re.compile(r"<\|[^|>]{0,40}\|>")


def fold(text):
    """Lowercase and remove accents, so "Été" matches "ete"."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def words(text):
    """The content words of a text: folded, stop words dropped, a plural 's' removed."""
    out = []
    for w in _WORD.findall(fold(text)):
        if w in STOPWORDS or (len(w) < 2 and not w.isdigit()):
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def split_sentences(text):
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def chunk_text(text, max_chars=700, overlap=120):
    """Cut a text into passages of at most `max_chars`, along paragraph and sentence borders.

    Consecutive chunks share the end of the previous one (up to `overlap` characters) so an answer that
    straddles a border is still found. Every sentence of the text appears in at least one chunk."""
    if max_chars < 50:
        raise ValueError("max_chars is too small")
    pieces = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        for sentence in split_sentences(" ".join(paragraph.split())):
            while len(sentence) > max_chars:                       # a sentence longer than a chunk
                cut = sentence.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                pieces.append(sentence)
    chunks, current = [], []
    size = 0
    for piece in pieces:
        if current and size + 1 + len(piece) > max_chars:
            chunks.append(" ".join(current))
            tail, tail_size = [], 0                                  # carry the last sentences over
            for prev in reversed(current):
                if tail_size + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_size += len(prev) + 1
            while tail and tail_size + len(piece) + 1 > max_chars:   # the carried sentences must leave room
                tail_size -= len(tail.pop(0)) + 1
            current, size = tail, tail_size
        current.append(piece)
        size += len(piece) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


@dataclass
class Passage:
    id: str
    doc_id: str
    text: str
    source: str
    license: str
    lang: str
    title: str = ""
    private: bool = False
    score: float = 0.0
    coverage: float = 0.0
    _terms: dict = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self):
        return {"id": self.id, "doc_id": self.doc_id, "text": self.text, "source": self.source,
                "license": self.license, "lang": self.lang, "title": self.title, "private": self.private}


class Index:
    """BM25 over passages. Add documents, then search; save and load as JSON."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.passages = []
        self._postings = {}          # term -> {passage index: term frequency}
        self._lengths = []
        self._doc_ids = set()

    def __len__(self):
        return len(self.passages)

    def add_document(self, doc_id, text, *, source, license, lang, title="", private=False,
                     max_chars=700, overlap=120):
        """Chunk and index a document. Returns the number of passages added (0 if it was already there)."""
        if doc_id in self._doc_ids:
            return 0
        self._doc_ids.add(doc_id)
        added = 0
        for n, chunk in enumerate(chunk_text(text, max_chars, overlap)):
            self._add_passage(Passage(f"{doc_id}:{n}", doc_id, chunk, source, license, lang, title, private))
            added += 1
        return added

    def _add_passage(self, passage):
        idx = len(self.passages)
        terms = words(passage.title + " " + passage.text)
        counts = {}
        for t in terms:
            counts[t] = counts.get(t, 0) + 1
        for t, c in counts.items():
            self._postings.setdefault(t, {})[idx] = c
        passage._terms = counts
        self.passages.append(passage)
        self._lengths.append(len(terms))

    def idf(self, term):
        n = len(self._postings.get(term, ()))
        total = len(self.passages)
        return math.log(1 + (total - n + 0.5) / (n + 0.5))

    def search(self, query, k=5, include_private=False, languages=None):
        """The best `k` passages for `query`, best first. Each has `score` and `coverage` filled in."""
        terms = list(dict.fromkeys(words(query)))
        if not terms or not self.passages:
            return []
        avg = (sum(self._lengths) / len(self._lengths)) or 1.0
        idfs = {t: self.idf(t) for t in terms}
        total_idf = sum(idfs.values()) or 1.0
        scores = {}
        for t in terms:
            for idx, tf in self._postings.get(t, {}).items():
                p = self.passages[idx]
                if (p.private and not include_private) or (languages and p.lang not in languages):
                    continue
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self._lengths[idx] / avg))
                scores[idx] = scores.get(idx, 0.0) + idfs[t] * norm
        ranked = sorted(scores, key=lambda i: (-scores[i], self.passages[i].id))[:k]
        results = []
        for idx in ranked:
            p = self.passages[idx]
            matched = sum(idfs[t] for t in terms if t in p._terms)
            results.append(Passage(p.id, p.doc_id, p.text, p.source, p.license, p.lang, p.title, p.private,
                                   score=scores[idx], coverage=matched / total_idf))
        return results

    def sentence_scores(self, query, text):
        """[(weight, sentence)] for the sentences of `text`: the share of the question each one covers."""
        terms = list(dict.fromkeys(words(query)))
        idfs = {t: self.idf(t) for t in terms}
        total = sum(idfs.values()) or 1.0
        out = []
        for sentence in split_sentences(text):
            present = set(words(sentence))
            out.append((sum(idfs[t] for t in terms if t in present) / total, sentence))
        return out

    # ---- files ----
    def save(self, path):
        data = {"format": FORMAT, "k1": self.k1, "b": self.b, "passages": [p.to_dict() for p in self.passages]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != FORMAT:
            raise ValueError("not a Zastor index file")
        index = cls(data.get("k1", 1.5), data.get("b", 0.75))
        for d in data["passages"]:
            index._add_passage(Passage(**d))
            index._doc_ids.add(d["doc_id"])
        return index


def merge(*indexes):
    """One searchable view over several indexes (e.g. open + private) without writing them together."""
    combined = Index()
    for index in indexes:
        for p in index.passages:
            combined._add_passage(Passage(**p.to_dict()))
            combined._doc_ids.add(p.doc_id)
    return combined


def clean_for_prompt(text):
    """Make retrieved text safe to quote: no control tokens, and nothing that closes our quote tags."""
    text = _CONTROL.sub(" ", text)
    return re.sub(r"</?\s*(passages?|question|system|assistant|user)\b[^>]*>", " ", text, flags=re.I)


def render_passages(passages):
    """The quoted block for a model prompt. The passages are labelled [1], [2], ... for citation."""
    lines = []
    for i, p in enumerate(passages, 1):
        title = clean_for_prompt(p.title) or p.source
        lines.append(f'<passage n="{i}" source="{clean_for_prompt(p.source)}">\n{title}: {clean_for_prompt(p.text)}\n</passage>')
    return "\n".join(lines)
