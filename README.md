# SafeDocument

Paragraph-level detection of confidential business information, trained mostly
on documents we generated and **evaluated on real, once-confidential documents
that we labelled by two LLM annotators with model-adjudicated disagreements (no human has adjudicated or audited any label — see the Labels section)**.

CS 441, Fall 2026 final project.

---

## The problem

People paste work documents into chatbots. Vendor telemetry put 27.4% of the
corporate data flowing into AI tools in the "sensitive" class in 2024, up from
10.7% a year earlier, and a 2024 survey of 2,600 privacy and security
professionals found 48% reporting non-public company information entered into
generative AI tools. The existing defences are file-level, cloud-hosted and
unmeasured: Microsoft Purview, Google Sensitive Data Protection and Nightfall
all classify whole documents inside a vendor tenant, and none publishes
precision or recall. Pattern engines such as AWS Macie and Presidio look for
personal data and credentials, not unreleased strategy or deal terms.

SafeDocument is the missing piece: a **local, paragraph-level** check that runs
before you paste, flags the specific paragraphs that look confidential, and has
a **published precision and recall measured on real documents**.

## The ML problem

Binary classification of a paragraph as confidential or not, where
"confidential" means *this paragraph discloses information the author's
organisation had not released at the time of writing*, in one of six business
categories: unreleased financials, strategy and M&A, legal, personnel, product
and IP, deal terms. Personal data is deliberately out of scope — PII tooling
already covers it, and mixing the constructs would make the measurement
uninterpretable.

The full decision rules are in [`docs/labelling_guideline.md`](docs/labelling_guideline.md),
frozen before the first test paragraph was labelled.

## Why the evaluation is the contribution

The course forbids test data from an existing ML benchmark. That constraint
pushes this project toward the measurement the field actually lacks. Published
work on the nearest tasks either tests on synthetic documents, or draws its two
classes from different collections, or leaves classification markers in the
text — and each of those inflates the result. The best genuinely comparable
number found in the literature is precision 0.80 at recall 0.87 on real
hand-labelled paragraphs, under favourable conditions; cross-source runs fall
below 0.5 precision.

So the headline here is not a number in the nineties. It is a **real-document
number with a document-level confidence interval and an inter-annotator kappa
beside it**, plus the synthetic-to-real gap reported as a result in its own
right.

## Data

| Slice | Source | Documents | Paragraphs | Role |
|---|---|---:|---:|---|
| Train | LLM-generated (attribute grid + per-company fact sheets) | ~350 | ~4,000 | Bulk positives and negatives |
| Train | UCSF Industry Documents (McKinsey, Mallinckrodt) | 247 | 648 | Real internal register, **labelled 2026-12-09** (575 agreement labels, 57 positive); trains nothing (O-7) |
| Train | SEC EDGAR filing text | 4,296 | 4,296 | Public negatives — real, all-negative by construction |
| Train | UK Companies House iXBRL accounts | 18,874 filings | ~247k available | Fetched 2026-12-09, **not yet segmented into the corpus** (R-27) |
| Validation | Held-out trial exhibits | 81 | 873 | Threshold calibration — real, never synthetic |
| **Test — real internal** | **U.S. v. Google and FTC v. Microsoft exhibits** | **242** | **1,100** | **Headline result** |
| **Test — real public** | **2025–26 EDGAR filings** | **—** | **3,576** | **False-alarm slice — produced R-19, the headline finding** |
| Test — synthetic | Unseen companies | 45 | 434 | Stress test, never the headline |

Counts are the frozen slices in `results/tables/final_slices.md`; the
segmented corpus before the labelling budget was applied is in
`paragraph_corpus.md` (2,670 test paragraphs segmented, 1,100 labelled, the
remaining 1,570 moved to an `unsampled` slice that is excluded from training
because it comes from test documents).

*Corrected 2026-12-09: this table previously read 248/2,904, 251/659 and
85/651, none of which matches the corpus it cites.*

Validation and test are split on `group_id`. **Note:** `group_id` was intended
to link documents sharing text, and does not — `deduplicate` runs before
`assign_groups` and removes the second copy, so the family-linking branch is
unreachable and 0 of 323 exhibit groups span more than one document. Leakage
was verified absent independently (no group, document or near-duplicate
straddles train and test), but the protection comes from de-duplication, not
from grouping.

The test sources were chosen because nobody appears to have packaged them as an
ML dataset. The UCSF opioid archive, by contrast, entered an ML benchmark
(OIDA-QA) in November 2025, so it is kept to training only.

**Redistribution.** Raw UCSF and exhibit text stays out of this repository: the
companies whose staff wrote those documents retain copyright. We publish
document IDs, paragraph offsets, labels and the download scripts, in
`data/manifests/`. The synthetic corpus and EDGAR text are ours or public
domain and are released in full.

## Models

| | Model | Role |
|---|---|---|
| 1 | Keyword rule | Baseline and shortcut diagnostic |
| 2 | TF-IDF + logistic regression | Lexical baseline, with a tokenizer that keeps `$4.5` and `12%` |
| 3 | Frozen sentence embeddings + MLP | The proposed model |
| 4 | ~~Late fusion of 2 and 3~~ **CUT — never run, code removed** (`fusion.py` was built, never wired to a caller, and deleted 2026-12-09 as dead code — R-42. The comparison stays pre-declared and enters the Holm family at p = 1.0) |

Encoder swap (all-MiniLM-L6-v2 vs bge-small-en-v1.5) is a design ablation
**NOT RUN** — the bge-small encoder swap was cut; no ablation was performed and `significance_tests.md` reports it at p = 1.0.

## Read this first

`docs/handover/REPORT_DRAFT.md` **section 5b** holds the findings of an
adversarial audit of the evaluation and the labelling pipeline, run on
2026-12-09, together with a literature pass on LLM-annotated test sets. It
supersedes several claims made earlier in that document and in
`docs/DECISIONS.md`. Two things a reader should know before any number here:

- **No human has adjudicated or audited any gold label.** The gold labels on
  the real slices are LLM-produced end to end and are 91.6% identical to what
  one annotator alone would have produced. See `docs/DATA_STATEMENT.md`
  section 2. Humans have independently labelled a separate blind 60-paragraph
  reliability sample (below), which measures the construct rather than
  correcting the labels.
- **The two LLM annotators differ on where to cut; three humans differ on which
  paragraphs.** The machines' Cohen's kappa of 0.508 reaches 93.3% of the
  maximum attainable given their marginals, which is a criterion shift
  (`scripts/58_annotator_structure.py`). The three human labellers reach kappa
  0.376, 0.180 and 0.067 — only 6.9% to 40.4% of attainable, with McNemar
  unable to reject equal base rates for any pair
  (`scripts/49_human_reliability.py`). Only the human figure is an
  inter-annotator reliability coefficient; the machine figure is a consistency
  check and `docs/labelling_guideline.md` section 5 forbids reporting it as
  reliability. See report section 4.11 and limitation 28.

## Evaluation

- Per-slice reporting with prevalence printed beside every number. Slices are
  never pooled.
- Threshold frozen on **real** validation paragraphs. Nine configurations were
  then scored on the frozen slice in a single pass under one threshold rule.
  Nothing in the code *enforces* a single pass — the freeze detects edits to
  the test set, not reads of it — and the arm presented in detail was selected
  by its average precision on that slice. Stated plainly because an earlier
  version of this line claimed enforcement.
- Headline intervals from a **document-level bootstrap**, because paragraphs
  cluster inside documents and paragraph-level intervals are overconfident.
- Primary significance test is a **document-level randomization test**;
  McNemar reported alongside with its independence assumption stated.
- Shortcut battery: source probe, length-only and keyword-only models, marker
  ablation, label-shuffle control. Designed to run before the freeze; the
  published tables were regenerated after it, on the same design.
  **One probe under-measured its own shortcut**: ranking by word count alone
  reaches AUC 0.730 / AP 0.531 on the frozen slice, against the probe's
  reported 0.610 on validation. See section 5b of the report draft — a
  shortcut we report ourselves is a finding; one a reader finds is a defect.
- Trivial all-positive and all-negative rows in every results table. On the
  closest published task an all-positive baseline beat every trained
  classifier on F1, so a table without that row cannot be read.

### What the measurement can and cannot show

To claim recall >= 0.90 at one-sided 95% confidence on 150 positives you need
to measure 0.947. Paragraphs cluster inside documents, which only makes it
harder: at an intra-document correlation of 0.3 the effective sample size
falls to about 68 and the requirement rises to 0.971. Those are the planning
figures for an expected ~150 positives. **Measured on the frozen slice with
376 positives**, the document bootstrap gives recall 0.862 [0.806, 0.917], a
half-width of 0.0555 against 0.0349 at the observed rate — an empirical design
effect of 2.557, effective n 147, and a required measured recall of **0.941**
to certify 0.90. Quote that, not the planning numbers.

So the headline is reported as a **measurement, not a certification**: a point
estimate with a document-level interval, and an explicit statement that the
slice is too small to establish the 0.90 floor at conventional confidence.

Two further scope limits belong next to any recall figure quoted from this
repository.

**Recall is measured over paragraphs of eight words or more.**
`segment.MIN_PARAGRAPH_WORDS = 8` is applied during segmentation — before
labelling, before the split, before the freeze — so shorter blocks never
entered the corpus and appear in no denominator. The frozen slice cannot hold
a shorter paragraph by construction rather than by measurement. In a real
document the excluded blocks are mostly headers, recipient lists and signature
lines, which is where a distribution list or a deal codename sits, so the
quantity reported is narrower than "recall on a document". The demo makes this
visible by greying those blocks out (R-50). The constant was deliberately not
changed: it is baked into every label and the freeze digest.

**The calibrated cutoff is resolved only to within one calibration paragraph.**
The calibration half holds 283 paragraphs of which 32 are positive, so RCPS can
satisfy its recall guarantee at only a few candidate cutoffs. For the
fine-tuned arm two adjacent candidates sit at 0.0042 and 0.207, and moving
between them is the difference between flagging 9.2% and 94.9% of public filing
paragraphs (R-49, `docs/reports/minilm_thresholds.md` — retrospective, and
labelled exploratory). The guarantee is distribution-free; the resolution is
not.

## Layout

```
src/safedoc/
  config.py        paths, seed, label taxonomy, credentials
  schema.py        the one paragraph record every source is normalised into
  text/            cleaning (stamp stripping), segmentation, entity masking
  data/            ucsf, exhibits, edgar, synthetic/
  labeling/        LLM annotators, agreement statistics
  models/          keyword, tfidf_lr, embed_mlp, finetune, splits
  eval/            metrics, document bootstrap, significance, shortcut probes,
                   report rendering, strip audit
  app/             Gradio demo
scripts/           thin CLI entry points, run in numbered order
data/manifests/    IDs + labels + offsets (tracked)
results/           tables and figures (tracked)
docs/              labelling guideline and methodology notes
```

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements-lock.txt   # the pinned environment that produced
                                          # every number in the report (128 pins).
                                          # Corrected 2026-12-09: it had pinned
                                          # scikit-learn 1.9.1 while every number
                                          # was in fact produced on 1.10.0. See
                                          # DECISIONS.md R-43.
# requirements.txt floats its bounds (numpy>=2.0, torch>=2.2, gradio>=5.0 and
# ~20 others). Install it only if you deliberately want newer versions; it will
# not reproduce the published tables.
cp .env.example .env    # then fill in SEC_IDENTITY and keys
```

`SEC_IDENTITY` must be a real name and working email: the SEC requires a
contact on every EDGAR request.

## Run the demo locally

After installing the pinned environment, run from the repository root.
The built-in keyword rule works without downloads or model bundles.

```bash
.venv/bin/python scripts/60_demo.py
```

To enable TF-IDF and the three MiniLM presets, stop the demo and build the
missing bundles once. Choose one source of exhibit text.

- **Team archive.** Place the four original R-49 archive parts in
  `human-label-safe-doc-team-share/` and run
  `.venv/bin/python scripts/75_build_demo_models.py`.
- **Local exhibits.** With a matching exhibit parquet from script 30, run
  `.venv/bin/python scripts/75_build_demo_models.py --exhibits data/processed/paragraphs_exhibits.parquet`.
  The builder joins the published development labels by paragraph ID and
  checks document IDs and word counts. It needs no new annotations.

Add `--model tfidf` for a quick lexical build or `--model minilm` for the
five-seed ensemble. MiniLM needs the [base checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
from Hugging Face on first use unless already cached. Existing files stay
in place. Restart script 60 after building.

Script 75 selects training IDs from `val_real_labels.jsonl` using the
[recorded split](data/manifests/training_mix.json). It reuses the published
thresholds without running test evaluation or rewriting results. The model
menu displays archived binary metrics. The demo's additional Review state
and manual slider settings have no separate performance estimates.

Keep the team archives and `models/` local. The lexical bundle includes
vocabulary learned from the exhibits. The [data statement](docs/DATA_STATEMENT.md#6-redistribution)
explains why the text is excluded. Only load trusted local bundles.
[Joblib deserialization can execute code](https://scikit-learn.org/stable/model_persistence.html).

## Reproducing

Scripts are numbered and run in order. Each is idempotent: re-running one
skips work already on disk.

```bash
# --- data ---------------------------------------------------------------
.venv/bin/python scripts/10_fetch_ucsf.py          # UCSF internal documents
.venv/bin/python scripts/11_fetch_exhibits.py all  # trial exhibits: probe, download, extract
.venv/bin/python scripts/12_fetch_edgar.py         # SEC filings (needs SEC_IDENTITY)
.venv/bin/python scripts/20_generate_synthetic.py --stage pilot   # STOP and read the review
.venv/bin/python scripts/20_generate_synthetic.py --stage bulk
.venv/bin/python scripts/20_generate_synthetic.py --stage test
.venv/bin/python scripts/21_judge_synthetic.py     # different-family blind relabel

# --- corpus -------------------------------------------------------------
.venv/bin/python scripts/30_build_paragraphs.py    # clean, segment, dedupe, split

# --- labelling ----------------------------------------------------------
.venv/bin/python scripts/40_label_real.py --slice val_real
.venv/bin/python scripts/40_label_real.py --slice test_real_internal --max 1100
.venv/bin/python scripts/45_agreement.py --slice val_real   # + blind reliability sample
# humans fill in data/interim/ADJUDICATE_*.csv here  <-- NOT DONE; all four queues are empty
.venv/bin/python scripts/47_tiebreak.py --slice test_real_internal   # REQUIRED: a model rules on disagreements
.venv/bin/python scripts/47_tiebreak.py --slice val_real
.venv/bin/python scripts/46_apply_labels.py                 # write labels into the shards
.venv/bin/python scripts/48_finalise_slices.py              # REQUIRED: cut test to the labelled subset
.venv/bin/python scripts/freeze_test_set.py --write         # the one door to a frozen test set

# --- experiments --------------------------------------------------------
# NOTE: 50_train_evaluate.py is SUPERSEDED by 55 and has never run to
# completion. Every number in the report comes from 55. Running 50 would
# refit on a different split and overwrite tables 55 owns.
.venv/bin/python scripts/55_training_mix.py        # headline: 3 arms, significance, sensitivity
.venv/bin/python scripts/56_shortcut_battery.py    # source probe + crippled baselines
.venv/bin/python scripts/57_strip_audit.py         # over-stripping audit
.venv/bin/python scripts/58_annotator_structure.py # kappa against its own ceiling
.venv/bin/python scripts/59_synthetic_diagnostics.py  # text quality, synthetic ablation

# --- demo ---------------------------------------------------------------
# For demo-only setup, see "Run the demo locally" above.
.venv/bin/python scripts/75_build_demo_models.py --exhibits data/processed/paragraphs_exhibits.parquet
.venv/bin/python scripts/60_demo.py
```

The pilot stage is a deliberate gate: read
`data/interim/synthetic_pilot_review.txt` in full before generating in bulk.
Anything generated under a prompt you then change is a different
data-generating process.

Run `.venv/bin/python -m pytest -q` before every commit. The suite includes a
data contract (no group may straddle a split, no test paragraph may be
labelled by a rule, the frozen test set may not move) that fails loudly if
the pipeline drifts.

## Group

| Member | GitHub |
|---|---|
| the project owner Satheesh | [@sandeepstele](https://github.com/sandeepstele) |
| — | [@jrats](https://github.com/jrats) |
| — | [@Panda-d3v](https://github.com/Panda-d3v) |
| — | [@geethu26](https://github.com/geethu26) |

Contributions are listed in the final report.
