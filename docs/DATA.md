# Data policy

Zastor learns from two separate ends. They never mix.

## Open data (pretraining)

Only documents under a licence on the allow-list in `zastor/data.py` (`OPEN_LICENSES`): CC0, public domain,
CC-BY, ODC-By, MIT, Apache-2.0, BSD-3-Clause, and share-alike CC-BY-SA. Anything else is refused as
`unknown_license`. Every document keeps its `source` and `license`, so the data card can be generated from the
corpus (`Corpus.report()`).

CC-BY-SA documents are counted separately (`share_alike_documents`): they may oblige the published data card
to carry the same licence. **To check before publishing anything**, with the sources' own terms.

Planned sources (to confirm licence by licence before use): Wikipedia (EN, FR; CC-BY-SA), FineWeb-Edu
(ODC-By, itself drawn from the web, so a documented filter step is needed), open code under permissive
licences, public-domain books. Nothing is downloaded yet.

## Private data (personalisation)

- Lives only on the owner's machines, in `data/private/`, which Git ignores. Never uploaded to this
  repository.
- Marked `license="private"` and written with `private=True`. The pipeline refuses to put a private text in the
  open corpus, or an open text in the private one, and drops a text that is identical in both.
- **Weights fine-tuned on private data are private.** A model can repeat what it was trained on. They are not
  published, not pushed to this repository, and not shared.
- Free GPU services (Kaggle, Colab) run on someone else's servers. For private data use a private dataset or
  train locally; decide by how sensitive the data is. Nothing private is uploaded without the owner's say-so.

## Both corpora

- Text that looks like a credential is refused (`contains_secret`).
- Texts are NFC-normalised, exact duplicates are dropped, very short texts are dropped.
- Languages: English and French only for now (declared per source, not detected yet).
- Not done yet: personal-data (PII) filtering, near-duplicate removal, quality filtering, language detection.
