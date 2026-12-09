# PDF extractor comparison on antitrust trial exhibits

`pypdf` versus `pdfplumber` on the same 10 exhibit PDFs, sampled with seed 441 and stratified across the three cases.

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
| `doj_google_2020/UPX0184` | 6 | 14,280 | 14,486 | 0.004 | 0.004 | 0.17 | 0.03 | pypdf |
| `doj_google_2020/UPX0608` | 3 | 5,578 | 5,687 | 0.014 | 0.014 | 0.08 | 0.05 | pypdf |
| `doj_google_2020/UPX1128` | 3 | 7,623 | 7,771 | 0.007 | 0.007 | 0.10 | 0.02 | pypdf |
| `doj_google_2020/UPX5399` | 5 | 2,765 | 2,888 | 0.010 | 0.010 | 0.04 | 0.01 | pypdf |
| `doj_google_2023/PTX0555` | 6 | 10,279 | 10,451 | 0.032 | 0.032 | 0.14 | 0.03 | pypdf |
| `doj_google_2023/PTX1510` | 4 | 5,697 | 5,803 | 0.041 | 0.041 | 0.08 | 0.01 | pypdf |
| `doj_google_2023/Plaintiffs_Demonstrative_AE` | 1 | 351 | 328 | **0.056** | **0.053** | 0.01 | 0.01 | pypdf |
| `ftc_microsoft/PX4375` | 1 | 10 | 392 | **1.000** | **1.000** | 0.01 | 0.00 | pypdf |
| `ftc_microsoft/RX2098` | 4 | 28 | 666 | **0.000** | 0.000 | 0.06 | 0.17 | pypdf |
| `ftc_microsoft/RX5044` | 3 | 1,303 | 1,303 | 0.011 | 0.011 | 0.02 | 0.00 | pdfplumber |

## Summary

| Extractor | Docs | Unreadable | Mean garbage ratio | Total chars | Total sec | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `pdfplumber` | 10 | 3 | 0.118 | 47,914 | 0.7 | 0 |
| `pypdf` | 10 | 2 | 0.117 | 49,775 | 0.3 | 0 |

## Decision

**Default extractor: `pypdf`.**

pypdf chosen: 2/10 documents unreadable, mean garbage ratio 0.117, 49,775 characters recovered in 0s; pdfplumber gave 3/10 unreadable, mean garbage ratio 0.118, 47,914 characters in 1s.

Selection rule, applied in order: fewest extraction errors, then fewest documents judged
unreadable, then lower mean garbage ratio, then more characters recovered. Wall-clock time
is reported but is not a tie-breaker, because extraction runs once and its output is cached
while a poorer text layer would degrade every downstream measurement.

The other extractor is retained as a per-document fallback (see `FALLBACK_EXTRACTOR_ORDER`),
so a document the default fails on is still recovered and the manifest's `extractor_used`
records which one produced each text.
