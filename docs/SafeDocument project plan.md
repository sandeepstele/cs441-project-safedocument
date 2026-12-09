# SafeDocument project plan

Plan as sent on Fri Dec 4, 2026. The schedule dates assume work started that day; adjust them to the days actually left before the Dec 13 deadline.

The full research behind this plan is in `SafeDocument build plan.md` in this folder, with the raw notes in `research_notes/`.

## What the research changes in the proposal

- **Use trial exhibits for the real test slice.** The proposal planned a second UCSF collection. UCSF's opioid archive was turned into an ML benchmark (OIDA-QA) in November 2025, which makes it risky under the rule that test data can't come from an ML dataset. Antitrust trial exhibits hosted by the court and the Justice Department (FTC v. Microsoft, U.S. v. Google) have no known ML dataset built on them.
- **Expect to miss the 90% recall / 75% precision target on real documents.** The best published result found on real hand-labelled paragraphs is 0.87 recall at 0.80 precision, under favourable conditions. Typical results are 0.71 to 0.80 recall at 0.62 to 0.73 precision.
- **Labelling real paragraphs is the critical path.** In one study, adding just 100 real examples to 1,000 synthetic ones raised F1 by 3 to 16 points. The threshold also has to be chosen on real validation paragraphs, because a threshold tuned on synthetic text tends not to hold on real text.
- **Guard against a shortcut.** All the public text is non-confidential and most confidential examples will be LLM-written. A model can score well by learning each source's writing style instead of the concept.
- **MiniLM is the weakest of the small encoders for classification.** It scores 63 on the MTEB classification benchmark, against 72 to 74 for same-size models such as bge-small-en-v1.5. Swapping the encoder is a one-line design variation.
- **Don't rely on McNemar's test.** It assumes independent items, and paragraphs cluster inside documents. Use tests and intervals that resample whole documents, and report McNemar only as a secondary check.

## Architecture

Four stages: data sources, prepare and label, models, evaluate and serve.

**Data sources**
- **Synthetic:** LLM-written documents for fictional companies, each mixing confidential and non-confidential paragraphs.
- **Real internal, for training and validation:** UCSF Industry Documents Library, McKinsey Documents and Mallinckrodt emails. Both download by script with no login and have clean text.
- **Real internal, for testing:** antitrust trial exhibits (FTC v. Microsoft, U.S. v. Google).
- **Public:** SEC filings and earnings press releases, pulled from EDGAR with the `edgartools` package.

**Prepare and label**
- Strip confidentiality stamps, page IDs and quoted email replies, so the model can't use them as clues.
- Label by a written policy. Two people label every real test paragraph independently.
- Split by document, then freeze the test set before any training.

**Models**
- A keyword rule baseline, TF-IDF + logistic regression, and MiniLM embeddings + MLP, as in the proposal.
- Change the TF-IDF tokenizer. The default turns "$4.5M" into "5m" and drops "%", which throws away useful clues.

**Evaluate and serve**
- Choose the threshold on real validation paragraphs, run the test set once, and report each test slice separately.
- A small demo app highlights flagged paragraphs.

**Test set**

| Slice | Source | Target size | Role |
|---|---|---|---|
| Real internal | Trial exhibits | About 150 confidential paragraphs, double-labelled | Headline result |
| Real public | SEC filings from companies not in training | About 200 paragraphs | False alarms only |
| Synthetic held-out | New fictional companies, different generator | About 300 paragraphs | Stress test, not headline |

With 150 confidential paragraphs, a measured recall of 0.90 has a 95% interval of about ±5 points. With 100, it is about ±6 (0.83 to 0.95).

## Decisions for the team

**First, because labelling depends on them**

| # | Decision | Options | Recommendation |
|---|---|---|---|
| 1 | Real-document sources | (a) Train on UCSF, test on trial exhibits. (b) Both from UCSF | (a). It needs a second extraction script for PDFs, but it is safer under the test-data rule and a harder test. Confirm with the TA |
| 2 | What counts as confidential | Label by content or by stamp. Include personal data or not | Label by content at the time of writing, in six business categories: unreleased financials, strategy and M&A, legal, personnel, product and IP, deal terms. Leave personal data out, since rules already catch it |
| 3 | How to make synthetic documents | (a) LLM-generated. (b) Templates with slot filling | (a), using two different LLMs, a second LLM pass to check labels, and a human audit of a sample. Disclose it in the report |
| 4 | Size of the real test slice | About 100 or about 150 confidential paragraphs | 150 if each person can label for about 3 hours (an estimate), otherwise 100 |
| 5 | The 90/75 target | Keep it or lower it | Keep it as the stated requirement and report the real-document numbers plainly. A miss with a clear analysis of the synthetic-to-real gap is a stronger report than a hit on synthetic data |

**Next**

| # | Decision | Options | Recommendation |
|---|---|---|---|
| 6 | Innovation, needed to score above "average" on ML Approach | (a) "Twin" paragraphs: the same fact written once as public and once as unreleased. (b) Fusing the TF-IDF and embedding models. (c) Fine-tuning the encoder | (a) and (b). Twins target the exact thing rules can't do, and fusion matches the fusion experience on the team |
| 7 | Which encoder is the "proposed model" | MiniLM as promised, or the better of MiniLM and bge-small on validation | Pick on validation, and say so before looking at test results |
| 8 | Demo | Gradio app or notebook | Gradio. It has a ready-made component for highlighting text by score |
| 9 | Data release | Full text, or IDs + labels + download script | IDs, labels and script for the internal documents, because the companies still hold the copyright. Full text for the synthetic and SEC data |
| 10 | Stretch goals | A local LLM as a zero-shot baseline. Fine-tuning | Only if the core results are done on schedule |

## Schedule (as planned on Dec 4)

| Day | Work |
|---|---|
| Fri Dec 4 | Decisions 1 to 5. Repo. Draft labelling policy |
| Sat Dec 5 | Download and clean all three sources. Label 50 paragraphs together to calibrate, then fix the policy. Generate 20 trial synthetic documents and audit them |
| Sun Dec 6 | Double-label the real test slice. Label the real training and validation paragraphs. Generate the full synthetic set |
| Mon Dec 7 | Resolve disagreements, compute agreement, freeze the test set. Run the two baselines |
| Tue Dec 8 | MiniLM + MLP. Tuning. Encoder swap |
| Wed Dec 9 | Variations (headings, training mix, fusion). Shortcut checks. Fix the threshold |
| Thu Dec 10 | One final test run. Intervals, significance tests, error analysis |
| Fri Dec 11 | Demo app. Report draft |
| Sat Dec 12 | Slides and video (no AI allowed for these). Finish the report |
| Sun Dec 13 | Buffer. Submit by the afternoon, since there are no late days |

## Demo design

- **Three paragraph states:** flagged, review (score near the threshold) and clear. Each shows a text label and its score, so the meaning never depends on colour alone.
- **Components:** a paste-or-upload input, a threshold slider preset to the frozen threshold, the highlighted paragraph list, and a summary line.
- **Show "% of paragraphs flagged", not a yes/no verdict for the document.** At a 2% false-alarm rate per paragraph, a clean 20-paragraph document would get at least one flag about a third of the time.

## Open inputs

1. **Staff feedback.** What the instructor or TA said about the proposal, in particular whether LLM-generated training data is okay and whether the real-document source is okay for the test set.
2. **Progress so far.** Anything built, collected or labelled since Nov 9.
3. **Time.** Hours each of the four team members can give before Dec 13, and which days are blocked by exams.
4. **LLM access and budget.** Which LLM subscriptions or API keys the team has for generating synthetic documents. The research estimates a few dollars of API cost in total.
5. **Compute.** Laptops only, or also Colab or a GPU.
6. **Owners.** Who takes each of the four workstreams: real data and labelling, synthetic data, modelling, and evaluation plus demo.

## Sources

- [Baron et al. (arXiv 2011.07203)](https://arxiv.org/pdf/2011.07203)
- [Li et al. 2024 (arXiv 2407.12813)](https://arxiv.org/pdf/2407.12813)
- [OIDA-QA dataset card](https://huggingface.co/datasets/opioidarchive/oida-qa)
- [FTC v. Microsoft exhibit index](https://files.cand.uscourts.gov/files/23-cv-02880_FTC_v_Microsoft)
- [U.S. v. Google 2020 trial exhibits](https://www.justice.gov/atr/us-and-plaintiff-states-v-google-llc-2020-trial-exhibits)
- [U.S. v. Google 2023 trial exhibits](https://www.justice.gov/atr/us-and-plaintiff-states-v-google-llc-2023-trial-exhibits)
- [UCSF Industry Documents on AWS Open Data](https://registry.opendata.aws/idl/)
- [edgartools on PyPI](https://pypi.org/project/edgartools/)
- [gte-small model card (MTEB table)](https://huggingface.co/supabase/gte-small)
- [Nam and Kwon 2009, McNemar with clustered pairs](https://pmc.ncbi.nlm.nih.gov/articles/PMC2717020)
- [Gradio HighlightedText docs](https://gradio.app/docs/gradio/highlightedtext)
