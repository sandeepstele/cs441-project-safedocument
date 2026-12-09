# Draft email to the CS 441 instructor / TA

**Send this first thing.** It is the largest unretired risk in the project and
it takes fifteen minutes. If the answer to Q2 is no, the headline test slice
has to change, and every day that passes makes changing it more expensive.

---

**Subject:** CS 441 final project — checking our test-set design against the benchmark rule

Hello,

We are building a paragraph-level classifier that flags confidential business
information before someone pastes a document into a chatbot. Before we freeze
our evaluation we would like to check three design choices against the
project rules, since we would rather correct them now than discover a problem
in the report.

**1. LLM-generated training data.** Most of our training set is documents we
generated ourselves with two different LLMs, built from per-company fact
sheets so that each paragraph's label follows from a checkable rule (does
this paragraph disclose a fact marked secret for that company?). A
different-family model relabels every paragraph blind as a check, and we
audit a sample by hand. Is generated training data acceptable, given that our
evaluation data is not generated?

**2. Court trial exhibits as the test set.** Our test set is antitrust trial
exhibits from U.S. v. Google — real internal corporate emails and memos that
became public through litigation. We downloaded the PDFs ourselves from the
Justice Department's exhibit pages, extracted and cleaned the text, segmented
it into paragraphs, and are labelling it ourselves against a written
guideline we wrote before looking at any results.

Our reading of the rule is that it forbids a dataset where someone else has
already defined the ML problem and the labels, and that raw public documents
we collect and label ourselves are fine. We would like to confirm that
reading. We specifically avoided the UCSF opioid archive for testing because
it was turned into an ML benchmark (OIDA-QA) in November 2025; we use it for
training only.

**3. Model-assisted annotation.** Our test paragraphs are first labelled
independently by two LLMs from different families, and then every
disagreement is adjudicated by hand. We are also having two team members
independently label a sample of at least 50 paragraphs from scratch, with no
model labels visible, and we will report the inter-annotator kappa from that
human sample only — we do not treat agreement between the two models as a
reliability statistic. Is that acceptable, and is there a form of disclosure
you would like in the report?

If any of these is a problem, we would rather hear now. Our fallback for (2)
is the UCSF opioid documents with any ID appearing in the OIDA-QA release
removed.

Thank you,
[names]

---

## If the TA says no to Q2

Fallback is already scoped in `docs/DECISIONS.md` (F-1). Use UCSF opioid
documents, dropping any ID in the OIDA-QA release's `PDF_NAME` column. It is a
weaker test because training and test then share a source, and the report
should say so plainly.
