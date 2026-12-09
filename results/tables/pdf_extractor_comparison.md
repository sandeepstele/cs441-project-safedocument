# PDF extractor comparison on antitrust trial exhibits

`pypdf` versus `pdfplumber` on the same 4 exhibit PDFs, sampled with seed 441 and stratified across the three cases.

These documents are scans with an OCR text layer of uneven quality, and no published
evaluation of PDF extractors on litigation exhibits was found, so the default is chosen
on measurement rather than on reputation.

`garbage ratio` is the share of alphabetic tokens of three or more letters that fail a
plausibility test (no vowel, four or more identical letters in a row, or five or more
consecutive consonants). `unreadable` applies this project's usability thresholds:
at least 400 characters, at least 60 characters per
page, garbage ratio at most 0.25, and alphabetic share at least
0.45.

## Per document

| Document | Pages | pdfplumber chars | pypdf chars | pdfplumber garbage | pypdf garbage | pdfplumber sec | pypdf sec | Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `doj_google_2020/DX0099` | 5 | 1,821 | 1,873 | 0.015 | 0.015 | 0.04 | 0.02 | pypdf |
| `doj_google_2020/JX0024` | 4 | 1,570 | 1,618 | 0.005 | 0.005 | 0.03 | 0.01 | pypdf |
| `doj_google_2023/PTX0022` | 74 | 52,818 | 56,321 | 0.011 | 0.011 | 1.27 | 0.69 | pypdf |
| `ftc_microsoft/PX0038` | 13 | 13,386 | 14,088 | 0.004 | 0.004 | 0.18 | 0.05 | pypdf |

## Summary

| Extractor | Docs | Unreadable | Mean garbage ratio | Total chars | Total sec | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `pdfplumber` | 4 | 0 | 0.009 | 69,595 | 1.5 | 0 |
| `pypdf` | 4 | 0 | 0.009 | 73,900 | 0.8 | 0 |

## Decision

**Default extractor: `pypdf`.**

pypdf chosen: 0/4 documents unreadable, mean garbage ratio 0.009, 73,900 characters recovered in 1s; pdfplumber gave 0/4 unreadable, mean garbage ratio 0.009, 69,595 characters in 2s.

Selection rule, applied in order: fewest extraction errors, then fewest documents judged
unreadable, then lower mean garbage ratio, then more characters recovered. Wall-clock time
is reported but is not a tie-breaker, because extraction runs once and its output is cached
while a poorer text layer would degrade every downstream measurement.

The other extractor is retained as a per-document fallback (see `FALLBACK_EXTRACTOR_ORDER`),
so a document the default fails on is still recovered and the manifest's `extractor_used`
records which one produced each text.
