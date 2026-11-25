"""Chat evaluation harness (T41): a fixed question set posted to `POST /chat`, scored for tool
choice, fact coverage, forbidden patterns and latency, so every assistant change has a
before/after number from the same questions.

`spec.json` holds the language-independent expectations (tools, argument patterns, required
facts, forbidden groups); `locales/<locale>.json` holds the questions and the locale's
forbidden-word patterns (D-125: locale resource files). `scoring.py` is pure, `runner.py`
does the HTTP, `report.py` renders the markdown summary.
"""
