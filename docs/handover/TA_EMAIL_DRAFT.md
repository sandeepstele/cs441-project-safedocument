# Draft email to the CS 441 instructor / TA

**OPTIONAL as of 2026-12-09 — read this before sending.** the project owner supplied
the assignment text and it answers two of the three questions below outright
(see `DECISIONS.md` O-1). "You may use any resource for training" settles Q1.
Q2's permitted case is described almost verbatim: "online sources of data,
such as ... text documents" that are "not a dataset curated for use by
machine learning models", with "the evaluation set ... designed by you". The
headline slice is **not** at risk and this is no longer a blocking risk.

**Only Q3 survives, and it is a courtesy question.** The rule says the
evaluation set "should be designed by you" and that "you should be the one
that defines how that data is used". Our test labels come from two LLM
annotators with model-adjudicated disagreements and no human verification
(O-3). A grader *could* read "designed by you" as expecting human labelling.
A "no" would cost the labelling method, not the corpus.

**Recommendation:** send the short version below if it costs you ten minutes
and you would sleep better; skip it if the time is better spent on the video.
Do not send the three-question version — asking about rules the handout
answers plainly reads as not having read it.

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
reading. We specifically avoided the UCSF Industry Documents Library for
testing. It is not merely used in one benchmark: it is the source corpus
behind IIT-CDIP, RVL-CDIP and DocVQA, and roughly 19 million of its pages are
published as a HuggingFace dataset. We use it for training and diagnostics
only.

**3. Model-assisted annotation.** Our test paragraphs are first labelled
independently by two LLMs from different families, and then every
disagreement is adjudicated by hand. We are also having two team members
independently label a sample of at least 50 paragraphs from scratch, with no
model labels visible, and we will report the inter-annotator kappa from that
human sample only — we do not treat agreement between the two models as a
reliability statistic. Is that acceptable, and is there a form of disclosure
you would like in the report?

If any of these is a problem, we would rather hear now, and Q2 is the one we
are most anxious about. We have looked for a substitute test set and have not
found one: the obvious candidate, the UCSF archive, is ruled out for the
reason above, and other antitrust exhibit collections would take longer to
collect and label than we have left. So if our reading of the rule is wrong,
we would rather restructure the evaluation this week than discover it in the
report.

Thank you,
[names]

---

## If the TA says no to Q2

**SUPERSEDED (fallback is dead — see `DECISIONS.md` R-23, commit `d65f0ff`).**
The old plan was UCSF opioid documents minus every ID in the OIDA-QA release's
`PDF_NAME` column. That no longer works. UCSF is not a corpus used in ML once;
it is the foundation of document-AI benchmarking — IIT-CDIP, then RVL-CDIP,
then DocVQA (12,767 images from 6,071 IDL documents), plus `pixparse/idl-wds`
publishing roughly 19 million IDL pages on HuggingFace, last updated
2026-11-17. Excluding OIDA-QA's ids addresses one dataset out of six-plus.

**There is no prepared substitute.** O-1 is now a single-point risk. The
antitrust trial-exhibit lane is clean — a HuggingFace search for `antitrust`
returns nothing, and no benchmark was found on Epic v. Apple, FTC v. Meta,
FTC v. Amazon, the state AG cases or the congressional releases — but
collecting and labelling a new collection is a multi-day job we do not have
room for.

**This is why the email goes today rather than this week.** The cost of asking
is five minutes; the cost of a late "no" is the evaluation.


---

## SHORT VERSION — the one question that survives

**Subject:** CS 441 final project — model-assisted labelling of our own evaluation set

Hello,

One quick check on our final project's evaluation set, against the rule that
it "should be designed by you to evaluate your project specifically."

Our test set is antitrust trial exhibits from U.S. v. Google that we
downloaded, extracted, segmented and defined the labelling scheme for
ourselves — six categories of business confidentiality, written up as a
guideline we froze before looking at any results. We are confident that part
is fine.

The question is how the labels are applied. Each paragraph is labelled
independently by two LLMs from different families, disagreements are
adjudicated by a third, and we report inter-annotator agreement. We also plan
a human double-labelled sample and will report the human agreement figure
separately, since we do not treat model-model agreement as a reliability
statistic.

Is model-assisted labelling of our own evaluation set acceptable under that
rule, or would you expect the test labels to be human-applied? If the latter,
we would rather re-label a smaller slice by hand than report something you
would not accept.

Thank you,
[names]
