# Synthetic data generation for SafeDocument: LLM- and template-generated business documents with paragraph-level confidential / not-confidential labels

Research date: 2026-12-04. Paper numbers and provider prices were read through a fetch tool that returns a model-written summary of each page, so every figure below should be spot-checked against the linked source before it is quoted in the course report. Where two readings of one page disagreed, or a page looked stale, this is flagged inline. Sections 1-7 follow the assigned key questions; section 8 turns the assigned objective (a 1-2 day recipe) into steps.

## 1. What does the 2022-2026 literature say about LLM-generated data for text classification: when it helps, how large the synthetic-to-real gap is, and what a small amount of real labelled data changes?

### Takeaway
Training only on LLM-generated text almost always trails training on real text: by a few points on objective, topical tasks and by tens of points on subjective ones, which is the regime a "confidential or not" judgment most resembles. A small real labelled set (roughly 100-200 examples, or 2.5% of the training set) recovers a disproportionate share of the loss, so the team's few hundred hand-labelled paragraphs are the most valuable data it has.

### Cited Findings
- Reference setup for the gap: GPT-3.5-Turbo produced 3,000 texts per label for 10 tasks; BERT and RoBERTa were trained on real, zero-shot synthetic, or few-shot synthetic data with set sizes equalised. — [Li et al. 2023, EMNLP](https://arxiv.org/pdf/2310.07849)
- On low-subjectivity tasks the gap is single digits. BERT macro-F1 for real / zero-shot synthetic / few-shot synthetic was 95.3 / 89.3 / 91.5 on AG News and 97.2 / 93.8 / 94.3 on SMS spam. — [Li et al. 2023](https://arxiv.org/pdf/2310.07849)
- On high-subjectivity tasks the gap reaches tens of points: 89.9 / 51.1 / 63.6 on sarcasm headlines, 83.2 / 48.2 / 70.6 on Financial Phrasebank, 97.0 / 56.0 / 86.9 on humor. Tweet irony was the one reversal (72.2 / 63.4 / 81.5). — [Li et al. 2023](https://arxiv.org/pdf/2310.07849)
- The subjectivity result rests on two measurements: a crowd ranking of tasks (540 pairwise comparisons from 54 workers) and per-instance annotator agreement. Both were negatively associated with how well synthetic-trained models did. — [Li et al. 2023](https://arxiv.org/pdf/2310.07849)
- Real exemplars in the prompt (few-shot generation) beat zero-shot generation in nearly every task, and measured diversity ordered real > few-shot synthetic > zero-shot synthetic. — [Li et al. 2023](https://arxiv.org/pdf/2310.07849)
- Appendix mixing experiment in the same paper (fetch-tool reading of Table B.1; verify in the PDF): BERT macro-F1 for a small real pool alone / few-shot synthetic / both combined was 76.1 / 63.6 / 77.5 on sarcasm, 94.8 / 86.9 / 93.3 on humor, 77.4 / 81.1 / 80.2 on IMDB and 67.3 / 81.5 / 81.2 on tweet irony; the real pool was 10% of the real training set. On the two most subjective tasks the small real pool alone beat the larger synthetic set. — [Li et al. 2023](https://arxiv.org/pdf/2310.07849)
- A second controlled study (GPT-3.5 generator, RoBERTa classifier, six tasks) added 100 real examples to 1,000 synthetic ones. Average F1 rose from 0.845 to 0.874 (SST-2), 0.604 to 0.742 (NYT topics), 0.404 to 0.568 (emotion), 0.641 to 0.742 (BoolQ), 0.574 to 0.653 (RTE) and 0.475 to 0.527 (reviews). — [Li et al. 2024, ICML](https://arxiv.org/pdf/2407.12813)
- In that study the return on extra synthetic examples flattened after about 1,000 per task, and real-data-only training stayed the ceiling for the augmented models in almost every task. — [Li et al. 2024](https://arxiv.org/pdf/2407.12813)
- Generator skill and data usefulness are decoupled: on RTE and emotion GPT-3.5 scored only 0.345 and 0.300 zero-shot, yet RoBERTa trained on its generated data reached 0.574 and 0.404. — [Li et al. 2024](https://arxiv.org/pdf/2407.12813)
- Holding training size fixed (5,000) across eight fact-verification and QA datasets, performance fell less between 0% and 90% synthetic than between 90% and 100%. Swapping in 125 human examples (2.5%) reliably lifted a purely synthetic set, and 200 extra human examples were typically worth at least ten times as many extra synthetic ones (over 17,000 on WANLI). — [Ashok and May 2024, ACL 2025 short](https://arxiv.org/html/2410.13098v3)
- Topic classification with ChatGPT-generated data, accuracy for gold / plain class-conditional prompt / attribute-conditioned prompt: 83.80 / 75.47 / 81.30 (NYT), 82.23 / 57.34 / 66.08 (Amazon), 84.22 / 53.48 / 63.33 (Reddit), 67.56 / 42.88 / 48.99 (StackExchange). Merging the attribute-prompted data with gold data added 3.67 accuracy points on NYT and 9.30 on StackExchange. — [Yu et al. 2023, AttrPrompt, NeurIPS](https://arxiv.org/html/2306.15895v2)
- Earlier pipeline with a GPT2-XL generator and 200k synthetic examples: DistilBERT accuracy with human labels versus synthetic data was 87.24 vs 84.28 (IMDb) and 89.68 vs 87.27 (SST-2), but 88.05 vs 71.19 on QNLI, where generated examples were noisier. — [Ye et al. 2022, ZeroGen](https://arxiv.org/pdf/2202.07922)
- SuperGen reached a GLUE average of 69.4 with no human labels, against 59.1-67.3 for few-shot methods given 32 labelled examples per class; it needed label smoothing and temporal ensembling because generated texts sometimes match the wrong label. — [Meng et al. 2022, SuperGen](https://arxiv.org/pdf/2202.04538.pdf)
- ProGen's motivation is that naively generated sets are redundant and uninformative, so more of them does not help; with task-model feedback as in-context examples it matched baselines using about 1% of the synthetic volume. — [Ye et al. 2022, ProGen](https://arxiv.org/abs/2210.12329v1)
- TarGEN (seedless, four generation steps including an LLM self-check of labels) reports synthetic-trained models matching or exceeding original-data models on SuperGLUE-style tasks; the abstract's figure is about 1-3 points higher. — [TarGEN, 2023](https://ar5iv.labs.arxiv.org/html/2310.17876)
- Ten computational-social-science tasks, e5-base classifier, GPT-4 and Llama-2 augmentation: human-labelled training data was better than or comparable to synthetic augmentation overall, with synthetic data helping mainly on rare classes in multi-class tasks. The authors' verdict is that "the time to replace human annotators with LLMs has yet to come". — [Møller et al., EACL 2024](https://ar5iv.labs.arxiv.org/html/2304.13861)
- Sarcasm detection, macro-F1 on real test data: 0.48 with simple synthetic data, 0.55 when generation was grounded in real examples, 0.60 with real training data. — [Veselovsky et al. 2023](https://ar5iv.labs.arxiv.org/html/2305.15041)
- Practitioner measurement: RoBERTa-base trained on 1,811 Financial Phrasebank sentences labelled by Mixtral-8x7B reached 94% accuracy, level with GPT-4. This is LLM labelling of real sentences, not generation from scratch. — [Hugging Face blog, Feb 2024](https://huggingface.co/blog/synthetic-data-save-costs)
- LLM labels on real text degrade classifiers on harder tasks: RoBERTa accuracy with gold versus Qwen2.5 labels was 93.84 vs 92.95-93.33 on IMDB but 83.56 vs 66.02-71.51 on a political-manifesto task, with marked run-to-run instability. — [Lu and Smith 2025](https://arxiv.org/html/2504.15432v1)
- A survey organises the field as generation (task specification, attribute conditioning, in-context demonstrations, multi-step decomposition), curation (filtering, re-weighting, label enhancement by humans or student models) and evaluation, and names faithfulness and diversity as the two requirements. — [Long et al. 2024, ACL Findings](https://arxiv.org/html/2406.15126)
- Closest domain precedent: detectors of GDPR-sensitive content in Italian documents trained on 2,051 LLM-generated documents reached document-level F1 above 0.90, but the test set was 50 documents from another LLM, so transfer to real documents was not measured. — [De Renzis et al. 2024, CEUR](https://ceur-ws.org/Vol-3643/paper3.pdf)
- A NeurIPS 2026 WiML poster describes almost the same project (DistilBERT flagging confidential business content, synthetic business documents, TF-IDF baseline, held-out synthetic test set); it is work in progress with no results or released data. — [Sadhukhan, WiML at NeurIPS 2026](https://neurips.cc/virtual/2026/179138)

### Inferences
- "Confidential or not" is closer to the Financial Phrasebank and sarcasm rows than to the AG News row: the label depends on judgment and context, not topic. Expect a double-digit synthetic-only gap on the real-internal slice unless generation is grounded in real exemplars and real paragraphs are in the training set.
- The few hundred hand-labelled real paragraphs should be split by document, with at least 100-200 going into training. The mixing studies suggest this matters more than doubling synthetic volume.
- 3,000-5,000 synthetic paragraphs is already past the roughly 1,000-example knee reported by Li et al. 2024. Effort beyond that belongs in diversity and label checks.
- The three-way ablation used in these papers (real only, synthetic only, mixed; all scored on real test data) is cheap to run with TF-IDF + logistic regression and frozen MiniLM embeddings, and is the most informative table the team can put in its report.

### Gaps
- No peer-reviewed study was found that measures the synthetic-to-real gap for confidential business information classification. The two closest items evaluate on synthetic test data only.
- All mixing studies fine-tune transformers. No direct evidence was found for TF-IDF + logistic regression or a frozen-embedding MLP.
- Li et al. 2023 does not state the exact mixing ratio; the appendix numbers above come from a tool summary of the PDF.

## 2. Which techniques make generated documents diverse and realistic (attribute-conditioned prompts, fact sheets, real exemplars, several model families, sampling settings, de-duplication, paraphrasing, template + slot filling)?

### Takeaway
The two best-supported levers are attribute-conditioned prompts and grounding in real exemplars; raising randomness also raises diversity but costs label accuracy. Template + slot filling (Faker, Presidio) is free and gives exact labels, but it only varies the slots, so it suits hard negatives and numeric variation rather than the bulk of the corpus.

### Cited Findings
- AttrPrompt replaces "write a text of class X" with a prompt that also fixes randomly drawn attributes such as subtopic, length band (30-80 or 100-150 words on NYT), style and location; the attribute lists were proposed by ChatGPT and curated by the authors. — [Yu et al. 2023](https://arxiv.org/html/2306.15895v2)
- Its budget curves put attribute prompting on par with plain prompting at one-twentieth of the ChatGPT query spend, although cost per 1,000 samples was higher (1.05 vs 0.76 on NYT). — [Yu et al. 2023](https://arxiv.org/html/2306.15895v2)
- Diversity statistics from that paper: vocabulary of 70.8k words in gold NYT data versus about 21k in either synthetic set; average pairwise similarity on Reddit of 0.054 (gold), 0.201 (plain prompt), 0.122 (attribute prompt). On NYT the attribute-prompted set was not more diverse by this measure (0.182 vs 0.135, as read by the fetch tool; check the table), so the effect may not be uniform. — [Yu et al. 2023](https://arxiv.org/html/2306.15895v2)
- Attribute values that also fit a neighbouring class cause label ambiguity; filtering them out raised NYT accuracy from 80.40 to 81.30. — [Yu et al. 2023](https://arxiv.org/html/2306.15895v2)
- Sampling each generation's topic from a 500-item LLM-written topic list gave the most diverse sets in the ICML case study and was a top-two method on most tasks; the authors also advise conditioning on the label, generating on target-domain topics, and iterating on prompts instead of repeating one prompt. — [Li et al. 2024](https://arxiv.org/pdf/2407.12813)
- Grounding (putting real examples in the prompt, or asking for rewrites of them) was the most effective realism strategy in the sarcasm case study, credited to better topical coverage; asking for several samples per real example added variety. — [Veselovsky et al. 2023](https://ar5iv.labs.arxiv.org/html/2305.15041)
- Exemplars were resampled at random for every generation call in Li et al. 2023, with an instruction to imitate but not rewrite them. — [Li et al. 2023](https://arxiv.org/pdf/2310.07849)
- The survey lists finer-grained attribute conditioning as the route to diversity and warns that random choice of seed examples hurts both diversity and quality. — [Long et al. 2024](https://arxiv.org/html/2406.15126)
- Randomness trade-off, GPT-3 era: temperature 1.3 and logit suppression each raised diversity and lowered label accuracy; in a regression on downstream accuracy, label accuracy had the largest coefficient (0.48) ahead of diversity (0.23) and similarity to real data (0.20). — [Chung et al. 2023, ACL](https://arxiv.org/pdf/2306.04140)
- Randomness trade-off, GPT-2 era: on IMDb, greedy decoding gave Self-BLEU-4 of 0.92 (highly repetitive) with 99.67% of generations judged on-label by a classifier trained on gold data, while nucleus sampling (p=0.9) gave 0.15 and 82.53%. — [Ye et al. 2022, ZeroGen](https://arxiv.org/pdf/2202.07922)
- A 1.4-million-record synthetic private-document corpus was built by seeding a profile, then having the LLM choose record type, background context and format before drafting, followed by up to three refinement rounds scored by an LLM judge plus a Vendi diversity term; it mixed generators (GPT-OSS-120B 67.9%, GPT-4.1-Mini 21.6%, others). Blind raters judged 113 of 128 synthetic records natural versus 111 of 128 human-written ones. — [Kim et al. 2026, Privasis](https://arxiv.org/pdf/2602.03183)
- FuseGen's premise is that data from one generator stays in a narrow sub-space with distribution bias, and that combining several generators improves the trained small model. — [FuseGen, EMNLP 2024](https://arxiv.org/abs/2406.12527)
- For synthetic benchmarks, no single generator was consistently the most representative, and the advice is to draw from several larger LLMs and average. — ["Efficacy of Synthetic Data as a Benchmark", 2024](https://arxiv.org/html/2409.11968v1)
- Gretel's synthetic financial-document set crossed 100 document formats with 20 subtypes each (2,000 prompt descriptors) and filtered with an LLM judge plus human spot checks. — [Gretel dataset card](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
- In the Italian sensitive-data study, prompts were assembled from document type, subject name and sensitive category; a 13B open model needed about 2,000 documents to match what 860 GPT-4-based documents achieved. — [De Renzis et al. 2024](https://ceur-ws.org/Vol-3643/paper3.pdf)
- Paraphrase-style augmentation in the social-science study generated 9 synthetic examples per human example at temperature 1 with class-balanced oversampling. — [Møller et al. 2024](https://ar5iv.labs.arxiv.org/html/2304.13861)
- Presidio's `PresidioSentenceFaker` fills templates such as `my name is {{person}}` and returns the text plus entity spans; its record generator keeps values from one fake identity together so a name and e-mail match, and the documentation advises splitting so that one template never appears in two of train/validation/test. — [presidio-research docs](https://presidio-research.dataprivacystack.org/data_generation/)
- `presidio-evaluator` 0.3.2 (4 Aug 2026) is MIT-licensed, needs Python 3.11-3.13, and is built for PII entity evaluation. — [PyPI](https://pypi.org/project/presidio-evaluator/)
- Faker is an MIT-licensed generator of fake names, addresses and similar values organised in providers, with `Faker.seed()` for reproducibility and `fake.unique` to prevent repeats. — [Faker README](https://raw.githubusercontent.com/joke2k/faker/master/README.rst)
- Presidio's own LLM sample notes failure modes when an LLM fills placeholders: added commentary, invented values where no placeholder exists, and broken co-reference (one person given two names). — [Presidio sample](https://microsoft.github.io/presidio/samples/python/synth_data_with_openai)
- cleanlab's Datalab flags near-duplicates and outliers from text embeddings; in the Hugging Face recipe a 1,000-row audit found 14 near-duplicates and 37 outliers, with a warning not to let near-duplicates straddle train and test. — [Hugging Face cookbook](https://huggingface.co/learn/cookbook/issues_in_text_dataset)

### Inferences
- Attribute grid for this project (to be sampled at random per document and logged): document type (memo, board minutes, forecast, HR note, press release, e-mail thread, contract summary, product spec), department, author seniority, tone, length band, industry, confidential category (the six in the task definition), share of confidential paragraphs (0-70%), and formatting noise (bullets, headers, typos).
- A per-company "fact sheet" is the business-document analogue of Privasis profiles and Presidio's record generator: a list of facts each marked public or secret (unreleased revenue, acquisition target, lawsuit, layoff plan, launch date). The label then follows from a checkable rule (does the paragraph disclose a secret fact?) instead of the generator's impression, which also addresses the co-reference inconsistencies Presidio documents.
- The same fact type should be secret for one company and public for another (announced versus unannounced earnings), so topic alone cannot predict the label. This applies the class-ambiguity lesson from AttrPrompt in reverse: the ambiguity is wanted, but it must be resolved by the fact sheet.
- Use at least two generator families and keep one out of training for the synthetic test slice. FuseGen and the synthetic-benchmark study motivate this; neither tested it for business documents.
- Vary through attributes, exemplars and fact sheets at default or moderate temperature. The two randomness studies above used GPT-2 and GPT-3, so the exact numbers do not transfer, but the direction (more randomness, more off-label text) is consistent.
- Template + Faker slot filling is best used for minimal pairs and numeric variation: an LLM writes 100-200 paragraph templates with slots, and Faker fills amounts, dates and names. All fills of one template must stay in one split.
- Real internal paragraphs should not be pasted into third-party API prompts as style exemplars. Public filings and press releases can serve as style references, or a local model can be used. Google's price list states that free-tier Gemini API content is used to improve its products (see section 6).

### Gaps
- No controlled study was found on fact sheets or personas for multi-paragraph business documents with paragraph-level labels.
- No measurement of the temperature trade-off on 2026-generation models was found.
- The number and provenance of Presidio's default templates are not stated on the pages read.

## 3. How often are generation-time labels wrong for subjective classes, and what verification is recommended?

### Takeaway
Labels assigned at generation time are not gold: measured on-label rates run from about 99% for an easy task under conservative decoding to roughly 50-80% for harder tasks or more diverse sampling. Human relabelling of a few hundred items produced the largest measured gain; LLM judges and confident learning are useful for triage, but both need human confirmation.

### Cited Findings
- Share of generated items that were out of scope for the task, hand-annotated on 360 items per task: 20.56% (six-class emotion), 3.61% (SST-2), 3.06% (subjectivity), 1.39% (clickbait), 0.56% (formality), 0.00% (CoLA). — [Chung et al. 2023](https://arxiv.org/pdf/2306.04140)
- Label accuracy for generated grammatical-acceptability data was about 50%, i.e. chance for a binary task; per-condition accuracies for the other tasks appear only in the paper's figures. — [Chung et al. 2023](https://arxiv.org/pdf/2306.04140)
- Human label replacement raised the absolute accuracy of models trained on diversified data by 14.4%. A cheaper variant relabelled 90, 180 or 270 items and trained a proxy model to relabel the rest; from 180 relabelled items onward the trained models overtook GPT-3 few-shot classification in the most diversified condition. Filtering out-of-scope items did not help. — [Chung et al. 2023](https://arxiv.org/pdf/2306.04140)
- On IMDb sentiment, human raters judged 91% of greedy-decoded and 81% of nucleus-sampled generations to match the intended label; the paper states that diversity trades off against correctness. — [Ye et al. 2022, ZeroGen](https://arxiv.org/pdf/2202.07922)
- Recreating two reasoning benchmarks with GPT-4-Turbo, authors judged 72.8% of generated CondaQA questions (n=114) and 88.7% of DROP questions (n=100) valid, falling to 53.1% for compositional edits. — [Gill et al. 2025](https://arxiv.org/html/2505.22830v2)
- TarGEN's final step has an LLM re-judge each generated item's label and overwrite it when wrong; this added 5.9 points on average in a T5-3B ablation, and many items needed relabelling on the most complex tasks (no count given). — [TarGEN, 2023](https://ar5iv.labs.arxiv.org/html/2310.17876)
- The survey cautions that LLMs cannot reliably catch their own mistakes because of confirmation bias, which is its argument for human review or a separate student model. — [Long et al. 2024](https://arxiv.org/html/2406.15126)
- LLM-assigned labels over-represent majority opinions and show less variation than human annotators on subjective tasks. — [Das et al. 2024](https://arxiv.org/html/2401.14698v2)
- Replacing labels where several differently-prompted LLM runs disagree worked better than entropy-based filtering (e.g. 95.14 vs 92.74 accuracy on an e-commerce task), at the price of extra inference. — [Lu and Smith 2025](https://arxiv.org/html/2504.15432v1)
- Self-consistency (three runs, majority label) with chain-of-thought lifted Mixtral's labelling accuracy from 91.6% to 94.0% on Financial Phrasebank; the author corrected errors in under an hour of review and concludes that "you can only trust data you have validated yourself". — [Hugging Face blog](https://huggingface.co/blog/synthetic-data-save-costs)
- Confident learning needs out-of-sample predicted probabilities. The Hugging Face recipe embeds texts with a sentence-transformer, runs `cross_val_predict(LogisticRegression, method="predict_proba")`, then `Datalab(...).find_issues(pred_probs=..., features=...)` and reads `get_issues("label")` sorted by `label_score`. — [Hugging Face cookbook](https://huggingface.co/learn/cookbook/issues_in_text_dataset)
- cleanlab's own text tutorial flagged 1,504 of 50,000 IMDb training reviews and advises manual review of flagged items, with special care for test labels; its reported accuracy gain after pruning is not clearly supported by the numbers on the page (0.864 to 0.873, with a second baseline of 0.874). — [cleanlab blog](https://cleanlab.ai/blog/learn/label-errors-text-datasets/)
- Across ten widely used test sets, at least 3.3% of labels were estimated wrong, and only 51% of the items the algorithm flagged were confirmed as errors by human validators. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- Asking an LLM to return a censored copy of a document with category tags gave better span labels than asking it to list the sensitive spans. — [De Renzis et al. 2024](https://ceur-ws.org/Vol-3643/paper3.pdf)
- Audit sizes used in the papers read: 360 items per task (Chung et al.), 100 per dataset (AttrPrompt bias check), 100-114 (Gill et al.), 128 records (Privasis). — [Chung et al. 2023](https://arxiv.org/pdf/2306.04140); [Yu et al. 2023](https://arxiv.org/html/2306.15895v2); [Gill et al. 2025](https://arxiv.org/html/2505.22830v2); [Kim et al. 2026](https://arxiv.org/pdf/2602.03183)

### Inferences
- A planning assumption of 5-20% doubtful generation-time labels is consistent with the range above for a judgment-heavy binary label. This is an extrapolation, not a measured rate for business documents.
- Recommended chain: (1) generator emits label, category and a one-line reason tied to a fact-sheet item; (2) a judge from a different model family labels each paragraph blind, with three votes on a subset; (3) disagreements go to a human queue or are dropped; (4) cleanlab on MiniLM embeddings ranks remaining suspects; (5) a stratified human audit estimates the residual error rate.
- Audit size: 200-300 paragraphs stratified by label, category and generator. With n=200 the 95% interval on a 10% error rate is about plus or minus 4 points, and about plus or minus 6 points at 20% (binomial approximation, own calculation).
- Because only about half of algorithmically flagged items are true errors (Northcutt et al.), flagged training items should be reviewed, not deleted in bulk.
- Every synthetic test paragraph should be human-verified if the slice is a few hundred paragraphs. Test-label noise distorts the reported metric directly.
- Two team members labelling the same 50 real paragraphs gives an agreement figure (Cohen's kappa) that quantifies how subjective the label is, which the literature identifies as the main predictor of synthetic-data usefulness.

### Gaps
- No published mislabel rate exists for LLM-generated confidential-versus-not business paragraphs.
- No source prescribes a standard audit sampling rate; the sizes above are what authors happened to use.
- cleanlab's material does not discuss subjective classes, where a "label issue" may be a legitimate disagreement.

## 4. What artifacts and shortcuts are known, and which checks and mitigations are practical?

### Takeaway
Classifiers readily learn who or what produced a text, its length, or single cue words instead of the concept, and generated data makes this easier because it is stylistically separable from human text. For SafeDocument the specific danger is that source predicts label (SEC filings are all negative, most positives are LLM-written), so every check should be run per source.

### Cited Findings
- A fastText model shown only the hypothesis reached 67.0% on SNLI against a 34.3% majority baseline, and 53.9% on MultiNLI. Cue words (negations for contradiction, vague terms for entailment) and length (longer neutral hypotheses) carried the signal. — [Gururangan et al. 2018](https://arxiv.org/pdf/1803.02324v2.pdf)
- On the "hard" subset the partial-input model got wrong, strong NLI models dropped to 69.4-72.7 from 92.4-93.4 on the "easy" subset. The authors suggest balancing artifacts across labels rather than trying to remove them all. — [Gururangan et al. 2018](https://arxiv.org/pdf/1803.02324v2.pdf)
- A partial-input baseline that fails does not certify a dataset as clean: artifacts can live in combinations of input parts. Adding just the premise's last noun lifted a hypothesis-only BERT from 70.10% to 74.6%. — [Feng et al. 2019, ACL](https://ar5iv.arxiv.org/html/1905.05778)
- Under the "competency problem" view, any single token that predicts the label is spurious. The proposed detector is a per-token z-statistic, z = (p̂ - p0) / sqrt(p0(1 - p0)/n), with a Bonferroni-corrected threshold. — [Gardner et al. 2021, EMNLP](https://ar5iv.labs.arxiv.org/html/2104.08646)
- The same analysis shows that collecting more data from the same biased process leaves the bias in place, and that edit-based fixes work when the label flips about half the time, independently of which features are edited. — [Gardner et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.08646)
- Counterfactually augmented data: an SVM trained on original IMDb reviews scored 80.0% on originals and 51.0% on minimally edited label-flipped versions; trained on both, a Bi-LSTM reached 81.5% and 92.0%. Words such as "horror" and "romantic" lost their weight, and out-of-domain accuracy rose (BERT on Amazon 85.1% vs 80.0%). — [Kaushik et al. 2020, ICLR](https://arxiv.org/pdf/1909.12434)
- A real-versus-synthetic discriminator labelled only 4% of simply prompted synthetic sarcasm texts as real, 13-20% with grounding and taxonomy prompts, and 95% of human texts. Using that discriminator to filter the training set cut downstream macro-F1 to 0.26. — [Veselovsky et al. 2023](https://ar5iv.labs.arxiv.org/html/2305.15041)
- GPT-4 free text was more formal and more metaphorical than human text, and for four labels the size of such attribute gaps correlated with the F1 lost by machine-only training (r = 0.75-0.81). — [Das et al. 2024](https://arxiv.org/html/2401.14698v2)
- Label leakage through wording: few-shot generated BoolQ questions over-used "not", "only" and "just" for the False class; rephrasing the request removed the cue. The authors advise hiding the label from the prompt when such bias appears. — [Li et al. 2024](https://arxiv.org/pdf/2407.12813)
- Content bias: 68.01% of plainly prompted NYT-style articles were about North America and 0.69% about Africa. — [Yu et al. 2023](https://arxiv.org/html/2306.15895v2)
- Length: LLM-written CondaQA questions averaged about 18 words against 27 for human ones, and the generated benchmark was easier (GPT-4o 84.1 vs 69.8). — [Gill et al. 2025](https://arxiv.org/html/2505.22830v2)
- Domain evidence that keywords are a poor proxy: in real Monsanto litigation documents, sensitive sentences often lack the obvious term (a ghostwriting sentence that never says "ghostwriting"), only 18.64% of 1,073 gold sentences are sensitive, and earlier models often predicted everything non-sensitive. — [Timmer et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.06793)
- Theory with image experiments: where real data falls outside the synthetic support, a classifier can be near-perfect on synthetic data and near worst-case on real data (0.5% vs 99.25% error in a constructed case); the authors call real data irreplaceable for validation and model selection. — [Odunlami et al. 2026](https://arxiv.org/pdf/2610.28036)

### Inferences
- Source-label confound specific to this project: if every SEC paragraph is negative and most positives are synthetic, "reads like a 10-K" and "reads like an LLM" become label features. Mitigations: put both labels in every source where possible, generate synthetic negatives in public registers (press releases, published results, job postings), include real internal negatives, and never add SEC text in a quantity that swamps the other negatives.
- Diagnostic battery (each is one scikit-learn run on features the team already has):
  1. Source discriminator: classify synthetic versus real paragraphs with TF-IDF + logistic regression. Near-perfect separation means style can leak; inspect top coefficients.
  2. Length-only and keyword-only baselines for the confidentiality label (token count; presence of "confidential", "internal", "NDA", "do not distribute"). Report them beside the real models.
  3. Token z-statistics or top logistic-regression coefficients for the label: company names, generator tics and boilerplate should not appear.
  4. Metrics per slice and per source, and a train-on-synthetic, test-on-real number.
  5. Minimal-pair consistency: share of pairs where both members are classified correctly.
- Following Gururangan et al., give-away words are better balanced than banned outright: place "confidential" banners and policy reminders in some negatives and omit them from most positives, then confirm with the keyword-only baseline.
- Build minimal pairs so that the flip direction is random with respect to what is edited (Gardner et al.): public to secret and secret to public, changing the status, the specificity of numbers, or the audience, not always the same element.
- Match paragraph length distributions across labels and across generators; check with a two-sample comparison and the length-only baseline.
- Use the discriminator as a diagnostic only. Filtering with it backfired in the one study that tried.

### Gaps
- No study was found that quantifies generator-style shortcuts when label and source are confounded in business documents.
- The partial-input literature is about NLI pairs; the length-only, keyword-only and source-discriminator baselines here are adaptations.
- No threshold exists in the literature for "acceptable" discriminator accuracy.

## 5. Is it acceptable to include synthetic data in a test set, and how should it be reported?

### Takeaway
A synthetic test slice is defensible as a clearly labelled, controlled stress test, but not as the headline result: generated test sets are measurably easier than human-written ones and track model rankings better than absolute scores. Headline numbers should come from the two real slices.

### Cited Findings
- Six LLMs both generated test data and solved three tasks. Synthetic data reproduced rankings well for intent classification (rank correlation 0.94 on SNIPS) but poorly for named-entity recognition (0.60 on one partial-F1 measure), and it predicted relative better than absolute performance. — ["Efficacy of Synthetic Data as a Benchmark", 2024](https://arxiv.org/html/2409.11968v1)
- The same paper's bias-factor analysis found some models advantaged on their own generated data (Mixtral-8x7B +0.061), though not uniformly, and recommends averaging over data from several larger LLMs. — ["Efficacy of Synthetic Data as a Benchmark", 2024](https://arxiv.org/html/2409.11968v1)
- LLM-written versions of two hard benchmarks were mostly valid but easier: o3-mini scored 90.9 on generated DROP against 74.3 on the original, and the generated CondaQA did not preserve model rankings. The authors restrict their endorsement of synthetic evaluation to tasks where difficulty and representativeness are not the main criteria. — [Gill et al. 2025](https://arxiv.org/html/2505.22830v2)
- Standard practice in the generation literature is to train a small model on generated data and test it on an existing human-annotated benchmark; the survey's benchmark table is almost entirely human-annotated. — [Long et al. 2024](https://arxiv.org/html/2406.15126)
- The image-classification theory paper reports synthetic and real error strongly correlated across 90 architectures (r² up to 0.92) while warning that synthetic test error does not bound real error. — [Odunlami et al. 2026](https://arxiv.org/pdf/2610.28036)
- The Italian sensitive-data study tested only on LLM-generated documents (some of unseen types), so it contains no real-document result. — [De Renzis et al. 2024](https://ceur-ws.org/Vol-3643/paper3.pdf)
- Template-level separation is the documented norm for template-generated data: one template should feed only one split. — [presidio-research docs](https://presidio-research.dataprivacystack.org/data_generation/)
- Test labels deserve more scrutiny than training labels, because label errors in test sets can change which model looks better. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)

### Inferences
- Suggested reporting layout: one table with three columns (real internal, real public, held-out synthetic), with the real internal slice named as the primary metric. State that the synthetic slice is an upper-bound-leaning stress test.
- Make the synthetic slice as independent as possible: unseen companies (already planned), plus a generator family not used for training, plus at least one unseen document type, plus human-verified labels. Report results with and without the generator hold-out if time permits.
- Use the synthetic slice for what it is good at: controlled comparisons such as minimal-pair consistency, per-category recall, and sensitivity to give-away words.
- Disclosure paragraph for the report: generator models and versions, prompts and attribute grid, numbers generated, filtered and relabelled, the audited label error rate with its interval, and the split rule (by company, document, template and pair).
- Report precision, recall, F1 and PR-AUC rather than accuracy; real sensitive content is the minority class (18.64% in the Monsanto data).

### Gaps
- No venue checklist or formal guideline on synthetic test data was located; the recommendation rests on the empirical papers above.
- No study was found of generator-held-out synthetic test sets for classifiers.

## 6. What are the cheapest reliable ways, as of December 2026, to generate about 200-400 multi-paragraph documents (3,000-5,000 paragraphs) with structured JSON output?

### Takeaway
On list prices read on 2026-12-04, the whole job (generation, a judge pass, rewrites, and a 50% retry margin) costs roughly $1-2 on the cheapest paid small models and under $7 on the dearer "lite" tiers, so the $20 budget is not the constraint. Free tiers and local models work but are limited by daily quotas, speed and data-use terms.

### Cited Findings
Prices are USD per 1M tokens, input / output.
- OpenAI standard tier: gpt-6-luna $0.10 / $0.50; gpt-5-nano $0.05 / $0.40; gpt-4o-mini $0.15 / $0.60; gpt-5.4-nano $0.20 / $1.25; gpt-5-mini $0.25 / $2.00; gpt-5.4-mini $0.75 / $4.50; gpt-6.1-terra $1.00 / $5.00. Batch is half price (gpt-6-luna $0.05 / $0.25; gpt-5-nano $0.025 / $0.20). No free API allowance is listed. A first reading of the same page attached $0.05 / $0.25 to gpt-6-luna without a tier label, so confirm the tier in the console. — [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
- Anthropic: Claude Haiku 5.5 $0.10 / $0.50 for prompts up to 100K tokens ($0.05 / $0.25 via the Batch API); Claude Haiku 4.5 $1 / $5; Claude Sonnet 5.5 $2 / $10. The page carries no date. — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Google Gemini API price list: gemini-2.5-flash-lite $0.10 / $0.40; gemini-3.1-flash-lite $0.25 / $1.50; gemini-2.5-flash $0.30 / $2.50; gemini-3.5-flash $1.50 / $9.00, each with a free tier whose content is used to improve Google products, and batch at half price. Gemma 4 is free-tier only. The copy read was stamped "Last updated 2026-06-02 UTC" and omits newer models named in other Google docs. — [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)
- Google Cloud's price list has the newer models: Gemini 3.5 Flash-Lite $0.30 / $2.50 (batch $0.15 / $1.25); Gemini 3.6 Flash and 3.8 Flash $0.75 / $3.75 until 31 Dec 2026, doubling on 1 Jan 2027. OpenRouter lists Gemini 3.5 Flash Lite (released 21 Jul 2026) at the same $0.30 / $2.50. — [Google Cloud pricing](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing?authuser=7); [OpenRouter](https://openrouter.ai/google/gemini-3.5-flash-lite-20260721)
- Gemini free-tier request limits are not published in the docs; they are shown per project in AI Studio, apply per project, and reset daily at midnight Pacific time. — [Gemini rate limits](https://aistudio.google.com/docs/rate-limits)
- OpenRouter `:free` model variants allow 20 requests per minute and 50 per day, or 1,000 per day once the account has bought at least 10 credits. — [OpenRouter limits](https://openrouter.ai/docs/api/reference/limits)
- Groq's limits table shows 30 requests/min, 1K requests/day, 8K tokens/min and 200K tokens/day for openai/gpt-oss-120b, openai/gpt-oss-20b and qwen/qwen3.8-27b; the table header does not make clear whether these are Free or Developer plan values. — [Groq rate limits](https://console.groq.com/docs/rate-limits)
- Structured output, OpenAI: `json_schema` format with `strict: true` constrains output to the schema; refusals and max-token truncation still have to be handled. The guide names gpt-4o-mini and later models. — [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs.md)
- Structured output, Anthropic: `output_config.format` with a JSON schema, listed as available on all models and combinable with batch processing; output can still miss the schema on a refusal or when `max_tokens` is hit. — [Claude structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- Structured output, Gemini: `response_mime_type="application/json"` plus `response_json_schema` (Pydantic supported); supported models include Gemini 3.5 Flash-Lite, 3.1 Flash-Lite and 2.5 Flash-Lite. The docs warn that valid JSON "does not guarantee the values are semantically correct". — [Gemini structured outputs](https://ai.google.dev/gemini-api/docs/generate-content/structured-output)
- Structured output, Ollama: pass a JSON schema (e.g. `Model.model_json_schema()`) in the `format` field; the docs advise repeating the schema in the prompt and using temperature 0 for deterministic output, and note that Ollama's cloud does not support structured outputs. — [Ollama docs](https://docs.ollama.com/capabilities/structured-outputs)
- Structured output, llama.cpp: `llama-server` takes a schema in `json_schema` or `response_format`, and `llama-cli` takes `-j`. Unsupported schema features are skipped silently, and because "the model has no visibility into the schema" it must also be described in the prompt. — [llama.cpp grammars README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/grammars/README.md)
- Local model sizes on Ollama: gemma4:e2b 4.6-7.5 GB, gemma4:e4b (default tag) 6.6-9.5 GB, gemma4:12b 7.7-8.0 GB, gemma4:26b 16-19 GB, gemma4:31b 19-20 GB; the small ones are described as built for laptops. — [Ollama library](https://registry.ollama.ai/library/gemma4)
- Google's Gemma page gives `ollama pull gemma4` and `ollama run gemma4`, and states that quantised variants trade some quality for lower compute. — [Gemma with Ollama](https://ai.google.dev/gemma/docs/integrations/ollama)
- Free Colab: GPU types vary and are not named, limits are unpublished, sessions last at most 12 hours and time out when idle; "Colab resources are not guaranteed and not unlimited". — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Token arithmetic: OpenAI's rule of thumb is 100 tokens for about 75 English words and about 100 tokens per paragraph. — [OpenAI help](https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them)
- Practitioner cost reference (Feb 2024 prices): labelling 1M sentences cost about $3,061 with GPT-4 and $153 with GPT-3.5, versus about $2.70 for a fine-tuned RoBERTa on a T4 at 61 sentences per second. — [Hugging Face blog](https://huggingface.co/blog/synthetic-data-save-costs)

### Inferences
- Token budget (own estimate, upper end of the range). Assumptions: 400 documents, 5,000 paragraphs, about 90 words (120 tokens) per paragraph plus about 50 tokens of JSON fields; 1,500-2,000 prompt tokens per document; an unbatched judge pass of about 720 input and 40 output tokens per paragraph; 1,000 minimal-pair rewrites; 50% margin for retries and discards.
  - Generation: about 0.8M input, 0.85M output.
  - Judge pass: about 3.6M input, 0.2M output (falls to about 1M input if 10 paragraphs share one rubric call).
  - Rewrites: about 0.5M input, 0.17M output.
  - Total with margin: about 7.4M input, 1.8M output.
- Dollar cost of that total at the list prices above (own arithmetic):

| Model | Input cost | Output cost | Total |
|---|---|---|---|
| gpt-5-nano | $0.37 | $0.72 | about $1.10 |
| gemini-2.5-flash-lite | $0.74 | $0.72 | about $1.45 |
| gpt-6-luna or Claude Haiku 5.5 | $0.74 | $0.90 | about $1.65 (about $0.80 batched) |
| gemini-3.1-flash-lite | $1.85 | $2.70 | about $4.55 |
| gpt-5-mini | $1.85 | $3.60 | about $5.45 |
| Gemini 3.5 Flash-Lite | $2.22 | $4.50 | about $6.70 |
| gpt-6.1-terra or Claude Haiku 4.5 | $7.40 | $9.00 | about $16.40 |

- Reasoning or "thinking" tokens are billed as output on some models (Google's list prices output "including thinking"), so real output spend can exceed the estimate; set reasoning effort low for generation and cap output tokens.
- A sensible split under $20: two cheap generators from different families for the bulk, and a stronger mid-tier model as judge on the disagreement subset only.
- Free routes are quota-bound. At 50 requests per day, OpenRouter's free variants cover 400 one-document calls in 8 days; after buying 10 credits the 1,000-per-day cap covers it in one. Groq's 200K tokens per day per model covers roughly an eighth of the generation pass per model per day. Gemini's free tier may be enough, but its limits could not be read and its content is used for product improvement, which rules it out for anything derived from real internal documents.
- Local generation with gemma4:e4b through Ollama needs no budget and keeps data on the machine; expect it to be far slower than an API and weaker at long documents. Time 10 documents before committing.
- Implementation shape: one request per document, Pydantic schema `{doc_id, company_id, doc_type, attributes, paragraphs: [{text, label, category, fact_ids, reason}]}`, validation in code, automatic retry on parse failure, refusal or truncation, and a JSONL log of prompt, attributes, model, temperature and seed for the disclosure section.

### Gaps
- Gemini API free-tier limits and the Gemini API prices of the newest models (3.5 Flash-Lite, 3.6/3.8 Flash, 4 Argon) could not be confirmed on the Gemini API price page; the figures above for those models come from Google Cloud's list.
- Groq per-token prices were not readable (the pricing page returned no rates). Mistral, Together and Cerebras were not checked.
- No verified tokens-per-second figures were found for Gemma 4 on a laptop CPU or on free Colab, and the Colab FAQ does not name the free GPU.
- Whether gpt-6-luna and Claude Haiku 5.5 write convincing multi-paragraph business documents was not evaluated by any source read.
- Batch-API turnaround times were not verified in this session.

## 7. Are there existing synthetic corporate-document or sensitive-text generators or datasets worth reusing?

### Takeaway
Nothing found is a drop-in confidential-business-information training set; the reusable pieces are public negatives (EDGAR-CORPUS), a small real sensitive-sentence set for sanity checks (Monsanto), synthetic financial documents usable as extra negatives or style references (Gretel), and slot-filling tools (Presidio, Faker).

### Cited Findings
- EDGAR-CORPUS: 10-K annual reports from 1993-2020 split into item sections (`section_1`, `section_1A`, `section_7` and so on), about 220,000 filings, Apache-2.0, loadable one year at a time through per-year configs (the card's example is `load_dataset("eloukas/edgar-corpus", "year_1993", split="train")`); unlabelled. — [EDGAR-CORPUS card](https://huggingface.co/datasets/eloukas/edgar-corpus)
- Monsanto sensitive-sentence corpus: real internal documents released in litigation, with human gold labels and lawyer-derived labels at sentence level; 1,073 gold sentences (200 sensitive) across four topics (ghostwriting, toxicity, chemistry, regulatory influence), downloadable from an LREC shared-resources link. BERT F1 on the four topics ranged from 0.00 to 60.00. — [Neerbek et al. 2020, LREC](https://aclanthology.org/2020.lrec-1.158); [Timmer et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.06793)
- Gretel synthetic financial documents: about 55,940 full-length documents (28,910 English) in 100 formats with PII spans and per-record LLM-judge scores, Apache-2.0; labels are PII spans, not business confidentiality, and residual labelling errors are acknowledged. — [Gretel dataset card](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
- Privasis: 1.4M fully synthetic records (medical, legal, financial, e-mail and others) with 55M annotated personal attributes; release was planned at privasis.github.io for non-commercial research. Its target is personal data sanitisation. — [Kim et al. 2026](https://arxiv.org/pdf/2602.03183)
- De Renzis et al. released 2,051 LLM-generated Italian documents with GDPR sensitive-category labels on GitHub (SimoDR/sensitive-data-detection). — [De Renzis et al. 2024](https://ceur-ws.org/Vol-3643/paper3.pdf)
- presidio-research (`presidio-evaluator`, MIT) and Faker (MIT) are reusable generators for template + slot filling; Presidio's fake identities are CC BY-SA 3.0 US. — [PyPI](https://pypi.org/project/presidio-evaluator/); [Faker README](https://raw.githubusercontent.com/joke2k/faker/master/README.rst)
- The NeurIPS 2026 WiML poster on confidential business disclosure names no dataset and links none. — [WiML poster](https://neurips.cc/virtual/2026/179138)

### Inferences
- Use EDGAR-CORPUS for the planned SEC negatives, sampled across several item sections and years so that "10-K risk-factor boilerplate" is not the only public register. Cap its share of negatives.
- The Monsanto set is the only real, labelled, internal-corporate sensitive text found. It is sentence-level and topic-specific, so it fits as an extra out-of-domain evaluation or a qualitative check, not as training data for the six SafeDocument categories.
- Gretel's English documents can supply non-confidential-by-construction business formats or style references, but they are themselves LLM-written, so they add generator style, and PII presence is a different concept from business confidentiality. Treat any reuse as synthetic in the disclosure.
- Privasis and the Italian set target personal data; they are useful as pipeline designs more than as data.

### Gaps
- The Enron e-mail corpus and its sensitivity-labelled derivatives were not checked in this session.
- SPeDaC and gretel-pii-masking-en-v1 surfaced in search but were not read.
- The Privasis release status and the LREC download link were not tested.
- A possibly relevant AAAI paper (ojs.aaai.org article 41498) could not be opened because of bot protection.

## 8. Objective: what evidence-based recipe can the team implement in 1-2 days?

### Takeaway
Spend day one generating attribute-conditioned, fact-sheet-driven documents from two model families with structured JSON output, and day two verifying labels and hunting shortcuts before any model tuning. Keep headline results on the real slices and put some hand-labelled real paragraphs into training.

### Cited Findings
- Attribute-conditioned prompts beat plain class prompts by 5.8-9.9 accuracy points across four topic datasets (differences computed from the table quoted in section 1). — [Yu et al. 2023](https://arxiv.org/html/2306.15895v2)
- Grounding generation in real examples raised downstream macro-F1 from 0.48 to 0.55 on a subjective task. — [Veselovsky et al. 2023](https://ar5iv.labs.arxiv.org/html/2305.15041)
- Adding 100 real examples to 1,000 synthetic ones raised F1 on all six tasks tested, by 3 to 16 points. — [Li et al. 2024](https://arxiv.org/pdf/2407.12813)
- Relabelling a few hundred generated items by hand was the most effective quality intervention measured (+14.4% absolute accuracy with full relabelling). — [Chung et al. 2023](https://arxiv.org/pdf/2306.04140)
- An LLM self-check of labels added 5.9 points on average in one ablation. — [TarGEN, 2023](https://ar5iv.labs.arxiv.org/html/2310.17876)
- Minimal label-flipping edits removed spurious word associations and improved out-of-domain accuracy. — [Kaushik et al. 2020](https://arxiv.org/pdf/1909.12434)
- Generated evaluation data is easier than human-written data and better at ranking than at absolute scoring. — [Gill et al. 2025](https://arxiv.org/html/2505.22830v2); ["Efficacy of Synthetic Data as a Benchmark", 2024](https://arxiv.org/html/2409.11968v1)

### Inferences
Day 0 (2-3 hours, before any generation)
1. Write a one-page labelling guideline for the six categories with borderline cases (announced versus unannounced figures, generic policy text, stale information). Two members label the same 50 real paragraphs; record agreement.
2. Split the real hand-labelled paragraphs by document into train and test. Freeze the test part.
3. Build fact sheets for about 12 training companies and 4-6 test-only companies: public facts and secret facts in each of the six categories, with names and numbers from Faker under a fixed seed.

Day 1 (generation, about 6-8 hours including prompt iteration)
4. Define the attribute grid (section 2) and sample one configuration per document. Target 300-400 documents and 10-15 paragraphs each.
5. Prompt per document: company fact sheet, sampled attributes, one or two public style exemplars, the JSON schema, and rules: each paragraph cites the fact IDs it discloses; label is positive only if a secret fact is disclosed; no label-revealing boilerplate; similar length for both labels.
6. Generate a pilot of 20 documents, read all of them, fix the prompt, then run the bulk with two generator families in roughly equal shares. Reserve a third family, the test-only companies and one unseen document type for the synthetic test slice.
7. Add hard negatives and minimal pairs for about 20-30% of positives: the same paragraph with the secret detail replaced by its public counterpart, and the reverse direction. Add template + Faker variants for numeric and date variation.
8. De-duplicate (exact match, then MiniLM cosine or cleanlab near-duplicates). Assign a group ID per company, document, template and pair, and split by group.

Day 2 (verification and shortcut checks, about 6-8 hours)
9. Blind judge pass with a different model family at temperature 0; three votes on disagreements. Drop or queue generator-judge disagreements.
10. cleanlab on MiniLM embeddings with cross-validated logistic regression; review the top-ranked label issues and outliers by hand.
11. Human audit of 200-300 stratified training paragraphs; report the error rate with its interval. Hand-verify every synthetic test paragraph.
12. Run the diagnostic battery from section 4 (source discriminator, length-only, keyword-only, token statistics, per-slice metrics, pair consistency). Regenerate any stratum that fails.
13. Train baseline and proposed models in three conditions (real only, synthetic only, mixed with real paragraphs up-weighted) and report on all three test slices, with the real internal slice as the headline.
14. Write the disclosure paragraph (section 5) from the JSONL generation log.

Scope cuts if time runs short, in order: drop the third generator family (keep unseen companies), reduce minimal pairs to 10%, audit 150 instead of 300, skip template + Faker variants. Do not cut the judge pass, the human test-label check or the per-slice reporting.

### Gaps
- The recipe combines techniques that were each validated separately, mostly with fine-tuned transformers on sentence-level tasks. No source tested the combination, or tested it on paragraph labels inside multi-paragraph documents.
- No source addresses paragraphs whose confidentiality depends on neighbouring paragraphs; classifying paragraphs in isolation may cap achievable accuracy.
- Time estimates are the researcher's judgment, not measured.
