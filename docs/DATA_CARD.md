# SafeDocument data card

CS 441, Fall 2026. Updated December 12, 2026.

We built this dataset to test whether a model can find confidential business information within a document. Each example is a paragraph with a binary label. The main evaluation uses real court exhibits that our team collected, processed, and labelled for this task.

## What counts as confidential?

A paragraph receives label **1** when it reveals business information that was private when the author wrote it. Label **0** covers public information and ordinary messages that disclose no sensitive business detail. For example, a private supplier discount receives 1, while a paragraph repeating an already published price receives 0.

The six categories are unreleased financials, strategy and acquisitions, legal matters, personnel, product and intellectual property, and deal terms. Detecting personal information such as phone numbers is outside this project's scope. The full rules, including how to handle uncertainty and redactions, are in our [labelling guideline](labelling_guideline.md).

## Where the documents came from

| Source | What we collected | How we used it |
|---|---|---|
| U.S. v. Google, search case | Public exhibits containing internal emails, memos, and presentations | Real training, calibration, and test examples |
| U.S. v. Google, advertising-technology case | A second public exhibit collection | Real training, calibration, and test examples |
| FTC v. Microsoft | Public court exhibits | Real training, calibration, and test examples |
| SEC EDGAR | Published company filings | Public negative training examples and a false-alarm test |
| UCSF Industry Documents Library | Consulting and pharmaceutical documents | Additional analysis and a false-alarm check on harmless internal writing |
| Synthetic companies | Documents generated from our own fictional company fact sheets | Training comparisons and a separate test on unseen fictional companies |

The original collections are available through the [Google search case exhibit index](https://www.justice.gov/atr/us-and-plaintiff-states-v-google-llc-2020-trial-exhibits), [Google advertising case exhibit index](https://www.justice.gov/atr/us-and-plaintiff-states-v-google-llc-2023-trial-exhibits), [Microsoft exhibit index](https://files.cand.uscourts.gov/files/23-cv-02880_FTC_v_Microsoft), [SEC EDGAR](https://www.sec.gov/search-filings), and [UCSF Industry Documents Library](https://www.industrydocuments.ucsf.edu/).

## Dataset sizes and splits

| Dataset | Paragraphs | Purpose |
|---|---:|---|
| Real exhibits, training | 590 from 40 documents, including 93 positives | Fit the real-only models and contribute to mixed training |
| Real exhibits, calibration | 283 from 41 documents, including 32 positives | Choose alert thresholds |
| Real exhibits, test | 1,100 from 242 documents, including 376 positives | Main evaluation |
| Synthetic training | 4,053 | Compare generated and real training examples |
| Synthetic test | 434 from 45 documents, including 138 positives | Separate test on unseen fictional companies |
| SEC EDGAR, training | 4,296 | Add public negatives in an exploratory training experiment |
| SEC EDGAR, test | 3,576 | Measure false alarms on published text |
| UCSF negative subset | 518 of 648 collected paragraphs | Measure false alarms on examples both annotators called harmless |

The 873 real development paragraphs were split by document into the 590 training and 283 calibration paragraphs. Another 1,570 unlabelled paragraphs from exhibit test documents were excluded from training. The three main training mixtures contained 4,053 synthetic-only, 590 real-only, and 4,643 combined examples.

Of the 648 UCSF paragraphs, the annotators agreed on 518 negatives and 57 positives. Their 73 disagreements were left unresolved. UCSF paragraphs were excluded from model training.

Counts come from the [final exhibit slices](../results/tables/final_slices.csv), [training run manifest](../data/manifests/training_mix.json), and [synthetic test results](../results/tables/synthetic_only_results.csv).

## How we obtained labels

Two LLMs from different model families independently applied our written guideline to the real exhibits. They agreed on 832 of the 1,100 test paragraphs. A stronger LLM resolved the other 268 using both initial answers and explanations. That adjudicator came from the same family as one initial annotator, so the reference labels can reflect that family's interpretation. The full test labels received no human audit.

Three team members independently labelled a blind sample of 60 test paragraphs. Pairwise Cohen's kappa ranged from 0.067 to 0.376, showing that people often disagreed about individual passages. Those answers were used for evaluation and agreement analysis. Full-test model scores use the original LLM-produced reference labels. [Human agreement results](../results/tables/human_reliability.csv) · [Individual reviewer comparisons](reports/human_model_comparison.md)

## How we generated examples

We created fact sheets for fictional companies, marking individual facts public or secret. Two LLM families generated business documents from those sheets, and paragraph labels followed the facts disclosed. A model from the other family checked each paragraph without its fact sheet. The synthetic test used new companies but shared a generator with training, which limits how much its results tell us about real documents. [Generation code](../src/safedoc/data/synthetic/) · [Independent model checks](../results/tables/synthetic_judge_agreement.md)

## Processing and reproducibility

We extracted text, removed court stamps and page identifiers, repaired line wrapping, split the text into paragraphs, and removed repeated text after normalization. Author-written confidentiality language was retained. Exact duplicate removal ran before grouping. The resulting split separated document IDs, but related re-filings could still cross the boundary.

Published manifests identify a paragraph by its document ID and paragraph number. They include labels and word counts for checking reconstruction. The project records paragraph numbers rather than character offsets into the original PDF. The [scripts directory](../scripts/) contains collection and processing entry points, and the [README](../README.md) explains setup and reproduction.

Useful records include the [exhibit document manifest](../data/manifests/exhibit_documents.jsonl), [development labels](../data/manifests/val_real_labels.jsonl), [UCSF paragraph index](../data/manifests/ucsf_paragraph_index.jsonl), and [test freeze manifest](../data/manifests/test_freeze.json). Supplementary threshold and reviewer analyses reuse existing test documents and are reported as exploratory.

## Access and limitations

- Raw exhibit and UCSF paragraph text stays private because the documents contain real people's details and third-party material. Source links, identifiers, labels, and collection scripts describe how the data was obtained.
- The evaluation mainly concerns technology companies in litigation. Performance can change on other organizations' writing, and agreement-only UCSF negatives favor easier cases.
- Two pairs of re-filed exhibits crossed the training/test boundary, involving up to 28 test paragraphs. The broader rate of near-duplicate overlap is unmeasured.
- A paragraph alone may not establish whether a plan has already been announced. LLM-produced labels and low human agreement limit how confidently scores can be interpreted.
- The project audit records raw-text remnants in earlier Git commits. Those historical files need review before repository access is widened. The [detailed data statement](DATA_STATEMENT.md#6-redistribution) records that issue.

This card summarizes the data used in the final report. Earlier decisions, corrections, and audit details remain in the [decision log](DECISIONS.md) and [detailed data statement](DATA_STATEMENT.md).
