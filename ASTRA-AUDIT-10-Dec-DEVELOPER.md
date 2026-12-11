# SafeDocument developer audit

## TLDR

SafeDocument assigns a confidentiality score to passages of business prose. The local demo uses TF-IDF features and logistic regression. The repository also implements a frozen sentence encoder with a trained MLP head and an end-to-end fine-tuned MiniLM classifier. The demo bundle can score new text locally. Running the neural models on new text requires saving fitted checkpoints from a training run.

Three development priorities follow from the training data and the code. First, show users which parts of their input actually reached the classifier. Second, improve the diversity of the real training documents and the traceability of their labels. Third, compare model families and training schedules under a common development protocol, saving the artifacts needed to repeat each run.

**Boundary for a developing agent.** Work with approved training and development inputs, synthetic fixtures, and this document. The repository also contains evaluation material in prose, code comments, manifests, figures, and tables. Broad repository searches, reading other audit or handover documents, and running the numbered experiment scripts can expose that material. For work that requires genuinely blind development, use a training-only checkout or export and a fresh session. A sanitized document alone cannot undo prior exposure or restrict access to neighboring files.

## What the training evidence supports

- **Document diversity is the main data constraint.** The real fitting partition contains 590 paragraphs from 40 exhibits, including 93 positives. Three exhibits contribute 512 paragraphs. Twenty-two exhibits identified as email contribute just 31 paragraphs. Count independent threads, organizations, and documents alongside paragraph totals.
- **Public availability today does not determine the historical label.** An archived PDF can contain an internal draft, a published announcement, or an email quoting one. The labeling question concerns what the target passage disclosed when written. Preserve dates and publication evidence where available.
- **Machine annotations carry uncertainty.** The real labeling workflow uses two first-pass model judgments and a model tie-break. Binary agreement can coexist with category disagreement. The implementation preferentially takes the first annotator’s category when both vote positive. Keep category disputes and abstentions visible. The team has no completed human reliability study to support a human-agreement claim.
- **Synthetic examples have two labeling rules.** Ordinary generated paragraphs use the release status of cited facts. Deliberate minimal pairs use the assigned release role of each member. Validate each type against its own rule, and recompute judge agreement from the two labels. Some synthetic training metadata strings contain bare `NaN`, which a strict JSON parser rejects.

## Engineering findings and acceptance checks

| Finding | Development check |
|---|---|
| The cleaner can remove a subject, a quoted reply, a signature, or a short standalone disclosure before scoring. The UI counts only surviving passages. | Use an invented email with a sensitive subject, an ordinary body, and a signature. Every original span should either map to a scored passage or be visibly marked unscored with a reason. |
| Training and serving use different preprocessing entry points and different defaults for filtering OCR debris. | Pass identical invented inputs through both paths. Specify which differences are intentional and test passage boundaries, marker removal, and retained text. |
| The demo loads the alphabetically first model bundle it finds. A fallback can inherit another model’s threshold. | Select the model explicitly. Verify the model identity, preprocessing version, and threshold together. Test with two fixture bundles and with no bundle. |
| Recreating annotation queues can overwrite completed review columns. Resume uses paragraph IDs even when text, prompts, or prior failure status may have changed. | On disposable fixtures, verify that reruns preserve prior decisions, detect changed inputs, and distinguish failed calls from successful annotations. Store prompt and passage digests with decisions. |
| Filing paragraph identifiers can encode a global row number while a separate field records the within-document ordinal. | Check that every published locator reconstructs the intended passage after deduplication. Preserve existing IDs when versioning a correction. |
| Some collectors write directly to the final destination and remove it on failure. Time-limited downloads may be irreplaceable. | Simulate a failed refresh against a disposable existing file. Verify its checksum survives. Download to a separate path and replace only after validation. |
| A later run can overwrite tables or remove earlier artifacts. The neural training code can complete without retaining its weights. | Give each run its own output directory. Save model members, tokenizer revision, split IDs, configuration, preprocessing and thresholds. Verify reloaded predictions on a development fixture. |

Keep source documents, annotation text, private archives, and populated credentials out of published artifacts. Use safe metadata, checksums, and a data card for material that cannot be redistributed. Scoring with the local lexical model requires no annotation credentials.

## Future steps

### Collect and label a more representative real corpus

1. **Start with a new source collection.** UCSF’s Food Industry Documents Archive offers internal correspondence and memos. Its metadata search and OCR retrieval fit the existing UCSF collection approach. Confirm collection names, formats, usage conditions, and extraction quality on a pilot of 60–100 independent documents. [UCSF Food Industry Documents](https://www.industrydocuments.ucsf.edu/food/) · [UCSF API](https://www.industrydocuments.ucsf.edu/research-tools/api/)
2. **Scale by document family.** A proposed target is 500 independent training families with roughly 5–10 usable passages each. Sample organizations, eras and genres. Keep a representative random stream and a separately identified training-enrichment stream for uncommon disclosure types. Include routine passages about the same topics. A retrieval keyword never assigns the label.
3. **Preserve structure before cleaning.** Retain subject, body, quoted history, source date and original span positions privately. Remove production stamps from model features. Break very long OCR passages at recoverable structural boundaries. Link threads, attachments, near duplicates and passages contained in longer records before assigning document families to partitions.
4. **Version the labeling procedure.** Use the same target-span and context policy for both annotators. Record their independent votes, categories, uncertainty and rationale. Route category disputes as well as binary disputes for adjudication. Preserve an undecidable outcome when historical release status cannot be established. Report determinate-label coverage by source.

### Compare training schedules

Use the existing 4,053 synthetic fitting examples for an initial experiment. Keep the encoder revision, seeds, preprocessing, input length policy, and development folds fixed. Here **S** is synthetic training data and **R** is real training data.

| Schedule | Question |
|---|---|
| Real only | How well does the model learn from the available real-data budget? |
| Synthetic only | How well does synthetic supervision transfer to real development documents? |
| Interleaved S and R | Does combining the two sources help when both are present throughout training? |
| S followed by R | Does synthetic initialization help after adaptation to real writing? |
| R followed by S | Does changing only the order alter real-domain performance? |

Use TF-IDF plus logistic regression as the lexical reference. Use MiniLM for staged training. Its current `fit()` initializes a new classifier, so two successive calls would discard stage one. Implement explicit checkpoint continuation and verify parameter identity at the stage boundary. Match source exposures and total optimization steps across the three two-source schedules. Report a real-only control at the full compute budget and another at the staged arm’s number of real updates.

Compare real-only and synthetic-then-real at increasing numbers of independent training documents. Use grouped development folds for method selection and separate real calibration documents for the threshold. Report average precision, precision, recall, errors per 100 benign passages, uncertainty coverage, and document-level intervals. Save training predictions as well as loss so classification error can be calculated later. Record human-label validation as unavailable under the agreed model-assisted workflow.

## Submission responsibilities

The CS 441 group submission is due **Sunday, December 13, 2026, at 11:59 p.m.** Late days are unavailable. Complete the course report template with problem description, ML approach, data design, experiments, conclusions, acknowledgments, member names and NetIDs, and contributions. The team must create the slides and 5–6 minute video themselves. Include a publicly viewable video URL, grader-accessible code link, and a data link or safe data card. Submit once on Gradescope, add all group members, and tag the relevant pages.

The reporting team can populate the final experimental comparisons after development choices are recorded. Keep model development and final reporting in separate working contexts.
