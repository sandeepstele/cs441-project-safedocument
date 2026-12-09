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
| `doj_google_2020/UPX0184` | 6 | 14,280 | 14,486 | 0.004 | 0.004 | 0.16 | 0.04 | pypdf |
| `doj_google_2020/UPX0608` | 3 | 5,578 | 5,687 | 0.014 | 0.014 | 0.09 | 0.05 | pypdf |
| `doj_google_2020/UPX1128` | 3 | 7,623 | 7,771 | 0.007 | 0.007 | 0.10 | 0.02 | pypdf |
| `doj_google_2020/UPX5399` | 5 | 2,765 | 2,888 | 0.010 | 0.010 | 0.04 | 0.01 | pypdf |
| `doj_google_2023/PTX0555` | 6 | 10,279 | 10,451 | 0.032 | 0.032 | 0.13 | 0.03 | pypdf |
| `doj_google_2023/PTX1510` | 4 | 5,697 | 5,803 | 0.041 | 0.041 | 0.08 | 0.02 | pypdf |
| `doj_google_2023/Plaintiffs_Demonstrative_AE` | 1 | 351 | 328 | **0.056** | **0.053** | 0.01 | 0.01 | pypdf |
| `ftc_microsoft/PX0027` | 4 | 4,872 | 4,959 | 0.016 | 0.016 | 0.08 | 0.04 | pypdf |
| `ftc_microsoft/PX1777` | 51 | 70 | 1,358 | **1.000** | **1.000** | 0.07 | 2.01 | pypdf |
| `ftc_microsoft/PX1950` | 4 | 33 | 2,534 | **1.000** | **1.000** | 0.08 | 0.17 | pypdf |

## Summary

| Extractor | Docs | Unreadable | Mean garbage ratio | Total chars | Total sec | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `pdfplumber` | 10 | 3 | 0.218 | 51,548 | 0.8 | 0 |
| `pypdf` | 10 | 3 | 0.218 | 56,265 | 2.4 | 0 |

## Decision

**Default extractor: `pypdf`.**

pypdf chosen: 3/10 documents unreadable, mean garbage ratio 0.218, 56,265 characters recovered in 2s; pdfplumber gave 3/10 unreadable, mean garbage ratio 0.218, 51,548 characters in 1s.

Selection rule, applied in order: fewest extraction errors, then fewest documents judged
unreadable, then lower mean garbage ratio, then more characters recovered. Wall-clock time
is reported but is not a tie-breaker, because extraction runs once and its output is cached
while a poorer text layer would degrade every downstream measurement.

The other extractor is retained as a per-document fallback (see `FALLBACK_EXTRACTOR_ORDER`),
so a document the default fails on is still recovered and the manifest's `extractor_used`
records which one produced each text.
