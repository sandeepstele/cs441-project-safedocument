# SafeDocument — report front matter

The structural pieces `docs/handover/REPORT_DRAFT.md` deliberately does not
contain: title block, author list, abstract, conclusion, contributions table and
references. The draft holds the argument and the prose; this file holds the
scaffolding around it.

Nothing here edits or restates the draft. Where a number appears below it was
re-checked against `results/tables/` rather than copied from a brief; the table
is named beside it. Discrepancies found during that check are listed in §7.

---

## 0. How to assemble — what a human must do, in order

1. **Open the course's own report template.** Do not paste either file as-is.
   The draft's line 10 says this and it still applies to this file.
2. **Fill in the four real names** in the title block (§1). Three of the four
   are unknown to the repository — see the note there. The checklist in the
   draft's §6 prices a missing group attribution at **-10 points**.
3. **Fill in every cell of the contributions table** (§2). Every cell currently
   reads `TO BE FILLED BY THE TEAM`. Do not let anyone reconstruct this from
   `git log`: all 82 commits are under one author and that does not reflect who
   did what.
4. **Paste the abstract** (§3) at the front. Re-check its numbers against
   `results/tables/training_mix_{results,intervals}.md` on the day you submit,
   in case the tables have moved.
> **Note on §5b.** The draft used to carry a §5b. It was dissolved on
> 2026-12-11: the annotator-disagreement and precision-ceiling material moved
> into §4, the remaining limitations into §5, and §5's list was renumbered to
> run 1-30 continuously. Citations below that read "§4/§5 (formerly §5b)"
> point at material that is now in one of those two sections.

5. **Move the draft's §1-§5 across** into the template's section structure.
   The draft's headings already map to the rubric (15 / 40 / 40 points).
6. **Paste the conclusion** (§4) after the draft's §5, and the references
   (§5) at the end. Convert the reference list to whatever citation style the
   template demands — the entries here carry authors, title, venue, year and a
   DOI or arXiv ID, which is everything any style needs.
7. **Convert the draft's inline parenthetical citations to the template's
   citation markers.** The draft cites by name inline (`(Baron, Sayed & Oard
   2020)`) and several of those name forms are wrong or inconsistent — §7 lists
   them. Fix them as you move them.
8. **Work the draft's §6 checklist**: code link, data/download-script link,
   contributions, Gradescope page tagging, and the 5-6 minute video that must
   not be AI-generated.
9. **Export to PDF and tag pages in Gradescope.** Check that every table
   survived the conversion with its confidence intervals intact — the intervals
   are the point of most of them.

---

## 1. Title block

> **SafeDocument: Paragraph-Level Detection of Confidential Business
> Information, and What Four Training Mixes Cost on Real Documents**

<!-- why: the title previously ended "Trained on Synthetic Documents and
Measured on Real Ones". That advertised a result this report disproves: the
best-ranking arm is `tfidf+lr [real-only]`, trained on 590 real paragraphs and
no generated text, while the synthetic-only arms land at AP 0.495 and 0.463. A
grader reading the old title and then section 4.4 would watch the stated
contribution evaporate. Changed 2026-12-12. The contribution the new title
names is the one the report actually delivers: four mixes, scored on real
once-confidential prose and on known-negative public filings, under a guideline
frozen before any test paragraph was labelled. -->
>
> CS 441, Fall 2026 — Final Project Report
>
> *Authors (alphabetical by GitHub handle):*
>
> | Name | GitHub |
> |---|---|
> | **`FILL IN REAL NAME`** | [@geethu26](https://github.com/geethu26) |
> | **`FILL IN REAL NAME`** | [@jrats](https://github.com/jrats) |
> | **`FILL IN REAL NAME`** | [@Panda-d3v](https://github.com/Panda-d3v) |
> | the project owner Satheesh | [@sandeepstele](https://github.com/sandeepstele) |
>
> Code and data-download scripts:
> `github.com/sandeepstele/cs441-project-safedocument`

**Three of the four names must be filled in by hand.** The repository records a
real name for `@sandeepstele` only (`README.md`, "Group" table); the other three
rows carry an em-dash. Do not infer names from commit metadata or GitHub
profiles — ask the people.

The title above is assembled from `README.md`'s own opening lines
("Paragraph-level detection of confidential business information, trained
mostly on documents we generated and evaluated on real, once-confidential
documents that we hand-labelled ourselves"). If the team already submitted a
different title on a proposal, use that one instead.

---

## 2. Contributions table — SCAFFOLD, NOT A RECORD

The course deducts 10 points if this is missing. It is also the one table in the
report that no script can produce. **Every cell below is a placeholder.**

| Member | Real data & labelling | Synthetic data | Modelling | Evaluation | Report | Video |
|---|---|---|---|---|---|---|
| `FILL IN REAL NAME` (@geethu26) | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM |
| `FILL IN REAL NAME` (@jrats) | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM |
| `FILL IN REAL NAME` (@Panda-d3v) | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM |
| the project owner Satheesh (@sandeepstele) | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM | TO BE FILLED BY THE TEAM |

**Why it is empty.** The git history shows all 82 commits under a single author.
That is an artifact of how the work was pushed, not a division of labour, and
using it to assign credit would misattribute other people's work. No other
record of who did what exists in the repository.

Suggested filling convention, if it helps: `L` for led, `C` for contributed,
`-` for not involved, with one sentence of detail per `L`.

---

## 3. Abstract

*(190 words.)*

> People paste work documents into chatbots, and existing defences either
> classify whole files inside a vendor cloud or look only for personal data and
> credentials. SafeDocument detects, at paragraph level and entirely locally,
> business information an organisation had not released at the time of writing.
> We build a mostly LLM-generated training corpus whose labels follow from a
> checkable fact-sheet rule, and evaluate four training mixes on 1,100
> paragraphs from 242 real
> antitrust trial exhibits — formerly confidential business documents — at
> 34.2% prevalence, under a labelling guideline frozen before any test paragraph
> was labelled. Thresholds are fixed on real validation paragraphs by
> risk-controlling prediction sets; every interval is a document-level
> bootstrap. The best-ranking configuration is an untuned TF-IDF plus
> logistic regression trained on 590 real paragraphs and no generated text at
> all; it reaches average precision 0.720 [0.636, 0.804] and recall 0.862
> [0.806, 0.917] at precision 0.484 [0.396, 0.585]. The synthetic-only arms
> transfer poorly by comparison (AP 0.495 and 0.463), which is itself a result. No configuration meets the
> project's target of recall 0.90 at precision 0.75: at recall near 0.90 roughly
> one flag in two is a false alarm, so the system is a review aid and not a
> filter. The contribution is the measurement itself: four training mixes,
> synthetic through real, scored on real once-confidential documents under a
> pre-frozen guideline. Published work measures this on synthetic data, on a
> single custodian, or not at all.

Sources for every figure: `results/tables/training_mix_results.md` and
`training_mix_intervals.md` (recall, precision, AP, prevalence, counts);
`results/tables/final_slices.md` (1,100 paragraphs, 242 documents, 376
positives).

---

## 4. Conclusion and future work

*(598 words.)*

> ### What this project established
>
> The measurement exists, and it is the deliverable. On 1,100 paragraphs from
> 242 real antitrust trial exhibits, the best-ranking arm — trained on 590
> real paragraphs — reaches recall 0.862 [0.806, 0.917] at precision
> 0.484 [0.396, 0.585], and average precision 0.720 [0.636, 0.804] against a
> prevalence floor of 0.342. Three narrower claims hold. The trained model beats
> the keyword rule: paired average-precision difference +0.281 [0.215, 0.352],
> the only one of five pre-declared comparisons to survive Holm correction.
> Training on real rather than synthetic paragraphs buys a better *ordering* of
> the review queue, +0.212 AP [0.145, 0.275], while leaving F2 at the calibrated
> threshold unchanged (p = 0.49) — which matters, because what a user consumes
> is the ranking. And the result does not rest on residual production markers:
> re-scored on the 1,048 paragraphs with no production-ID residue, every arm
> loses 0.03-0.05 AP and the ranking is identical.
>
> ### What this project did not establish
>
> No configuration met the target of recall >= 0.90 at precision >= 0.75; the
> best precision near recall 0.90 is 0.484. The slice cannot even certify the
> recall floor it brackets: positives cluster inside documents hard enough to
> give an empirical design effect of 2.557 and an effective n of 147 of 376, so
> certification would need a measured 0.941. Model family is not
> distinguishable (AP difference -0.023 [-0.101, 0.052], p = 0.998), as the power
> arithmetic predicted. The false-alarm rate outside the exhibit corpus is now
> measured and is the headline (section 4.1): 34.9% of 3,576 known-negative
> public filing paragraphs. What remains unmeasured is the rate in the internal
> register at scale — the 518-paragraph UCSF probe is a floor, not a corpus.
> And the labels are LLM-adjudicated: the human-human blind sample has now been
> collected and does NOT calibrate them, because the three labellers reached
> only kappa 0.067-0.376 among themselves (section 4.11).
>
> ### The two findings worth carrying forward
>
> First, **the precision ceiling looks like a property of the task, not of the
> model class.** Three generations of method on the same real corpus —
> bag-of-words SVM and logistic regression, then sentence-level BERT, then
> frontier-LLM pipelines — leave balanced F1 flat at 0.72, and Giannella et al.
> add a fourth without reaching recall 0.90 at any operating point. Our untuned
> TF-IDF beat the proposed embedding model, and a prompted LLM lost to
> word-count classifiers on the nearest published task. Capacity is not the
> binding constraint.
>
> Second, **the paragraph is probably the wrong unit.** Giannella et al. measure
> that 26.1% of BERT's errors fall on paragraphs privileged only when read in
> the context of the whole document, though such paragraphs are 15.5% of their
> corpus; removing them raises median MCC on four of five splits. Relatedly, the
> two LLM annotators' disagreement is a criterion shift rather than noise: kappa
> 0.508 against a maximum attainable 0.544, with the stricter annotator's
> positives 96.6% nested in the looser's. They agree on what is more
> confidential and differ on where to cut. Our three HUMAN labellers do not show
> that structure — kappa 0.067-0.376, only 6.9-40.4% of attainable, and McNemar
> cannot reject equal base rates for any pair — so the construct itself, judged
> on an isolated paragraph, is one trained readers do not apply consistently.
>
> ### Future work, in the order it should be done
>
> 1. **Re-specify the unit and the guideline so human labellers can reproduce
>    one another.** The blind human-human sample has been collected (section
>    4.11) and says they currently cannot; that, not the threshold, is the
>    binding problem.
> 2. **Judge the paragraph in document context,** the intervention the
>    literature points at. The cost is honest: re-segmenting invalidates every
>    label and the frozen digest, so this is a new corpus, not an ablation.
> 3. ~~**Collect the missing all-negative public slice** (SEC EDGAR), blocked
>    only on setting a contact address.~~ **DONE 2026-12-09 — and it became the
>    headline rather than future work.** The slice exists (3,576 paragraphs,
>    frozen) and showed the selected arm flagging **34.9%** of known-negative
>    public filings against **4.3%** for an arm the internal table ranks lower
>    (R-19). The remaining future work is narrower: a false-alarm slice in the
>    **internal** register, since EDGAR confounds "public" with "formal filing
>    prose".
>    *(Corrected 2026-12-12: this item read 40.8% and 4.2% — pre-R-39 figures
>    superseded by the authoritative run at `593e31d`. Live values from
>    `results/tables/false_alarm_public.csv`: 0.34871 and 0.043065.)*
> 4. **Make the text cleaner OCR-tolerant and add an under-cleaning check.**
>    Nothing in the pipeline ever asked whether cleaning removed too *little*.
> 5. **Report average precision.** No published work on this task does, so our
>    0.720 has no comparator — a gap in the literature as much as a limitation
>    of ours.
> 6. **Collect enough calibration positives to resolve the operating point.**
>    The calibration half holds 32 positives, so RCPS can satisfy its recall
>    guarantee only at a handful of candidate cutoffs and the binding
>    constraint is a single paragraph. For the fine-tuned arm the two adjacent
>    candidates sit at 0.0042 and 0.207, and that gap is worth the difference
>    between flagging 9.2% and 94.9% of public filing paragraphs (R-49,
>    `docs/reports/minilm_thresholds.md`). The guarantee is distribution-free;
>    the *resolution* is not, and no better estimator fixes it.

Sources: `results/tables/ap_difference_paired.md` (+0.281, +0.212, -0.024 and
their intervals); `significance_tests.md` and `holm_correction.md` (p = 0.998,
p = 0.542, Holm); `detectable_difference.md` (design effect 2.557, effective n
147.1, required recall 0.941); `leakage_sensitivity.md` (1,048 clean
paragraphs, 0.03-0.05 AP loss); `annotator_structure.md` (kappa 0.5076,
kappa_max 0.5444, 268 discordant, 96.3% one-directional, 96.6% nested);
`per_category_results.md`. The Giannella et al. figures (26.1%, 15.5%, MCC
shifts) come from the draft's §4/§5 (formerly §5b) reading of that paper — see §7, item 6.

---

## 5. References

Alphabetical by first author. Every entry was resolved against Crossref, the ACL
Anthology or the arXiv API while preparing this file, except where an entry says
otherwise. **40 entries in the main list**, plus two deferred and five vendor
pages. The italic note at the end of each entry says where the draft uses it.

1. **Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L.**
   (2025). Learn then Test: Calibrating predictive algorithms to achieve risk
   control. *The Annals of Applied Statistics*, 19(2), 1641-1662.
   DOI: [10.1214/24-AOAS1998](https://doi.org/10.1214/24-AOAS1998).
   *[§2, the risk-control family RCPS belongs to.]*

2. **Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T.**
   (2023). Prediction-powered inference. *Science*, 382(6671), 669-674.
   DOI: [10.1126/science.adi6000](https://doi.org/10.1126/science.adi6000).
   *[Correcting estimates made from imperfect machine labels; limitations 7, 8
   and 12.]*

3. **Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T.** (2022).
   Conformal Risk Control. arXiv:[2208.02814](https://arxiv.org/abs/2208.02814).
   *[§2, the method explicitly considered and rejected. **Note:** this work was
   subsequently published at ICLR 2024; that version was not verified here, so
   cite the arXiv preprint unless you check the proceedings entry yourself.]*

4. **Artstein, R., & Poesio, M.** (2008). Survey Article: Inter-Coder Agreement
   for Computational Linguistics. *Computational Linguistics*, 34(4), 555-596.
   DOI: [10.1162/coli.07-034-R2](https://doi.org/10.1162/coli.07-034-R2).
   *[§4 inter-annotator agreement, and the source of limitation 4 — guideline
   authors coding their own scheme inflates agreement.]*

5. **Baron, J. R., Rollings, N., & Oard, D. W.** (2023). Using ChatGPT for the
   FOIA Exemption 5 Deliberative Process Privilege. In *Proceedings of the
   Workshop on Legal Information Retrieval meets Artificial Intelligence
   (LegalAIIA 2023)*, ICAIL 2023. CEUR Workshop Proceedings, Vol. 3423, 32-48.
   [ceur-ws.org/Vol-3423/paper4.pdf](https://ceur-ws.org/Vol-3423/paper4.pdf).
   *[§4/§5 (formerly §5b), the prompted LLM that lost to word-count classifiers.]*

6. **Baron, J. R., Sayed, M. F., & Oard, D. W.** (2022). Providing More Efficient
   Access to Government Records: A Use Case Involving Application of Machine
   Learning to Improve FOIA Review for the Deliberative Process Privilege.
   *ACM Journal on Computing and Cultural Heritage*, 15(1), 1-19.
   DOI: [10.1145/3481045](https://doi.org/10.1145/3481045). Preprint:
   arXiv:[2011.07203](https://arxiv.org/abs/2011.07203).
   *[The closest prior work, and the source of every published P/R pair the
   draft compares against in §4 and §4/§5 (formerly §5b). **Cite it as one year.** The draft
   currently calls it 2020, 2021 and 2022 in different places — §7, item 1.]*

7. **Bates, S., Angelopoulos, A., Lei, L., Malik, J., & Jordan, M.** (2021).
   Distribution-Free, Risk-Controlling Prediction Sets. *Journal of the ACM*,
   68(6), 1-34. DOI: [10.1145/3478535](https://doi.org/10.1145/3478535).
   *[§2, the RCPS threshold-selection procedure — this project's claimed
   intervention.]*

8. **Boguslav, M., & Cohen, K. B.** (2017). Inter-Annotator Agreement and the
   Upper Limit on Machine Performance: Evidence from Biomedical Natural Language
   Processing. In *MEDINFO 2017: Precision Healthcare through Informatics*.
   *Studies in Health Technology and Informatics*, 245, 298-302. DOI:
   [10.3233/978-1-61499-830-3-298](https://doi.org/10.3233/978-1-61499-830-3-298).
   *[§4/§5 (formerly §5b), against reading annotator agreement as a performance ceiling.]*

9. **Branting, K., Brown, B., Giannella, C., Van Guilder, J., Harrold, J.,
   Howell, S., & Baron, J. R.** (2023). Decision support for detecting sensitive
   text in government records. *Artificial Intelligence and Law*, 33(1),
   171-197. DOI:
   [10.1007/s10506-023-09383-6](https://doi.org/10.1007/s10506-023-09383-6).
   *[§4/§5 (formerly §5b), the second of three method generations (sentence-level BERT). Online
   first December 2023; issue 33(1) is dated 2025, which is why the draft writes
   "2023/2025" — pick one and be consistent. Note the **seven** authors; the
   draft's "Branting et al." is fine inline but the reference list needs all of
   them.]*

10. **Card, D., Henderson, P., Khandelwal, U., Jia, R., Mahowald, K., &
    Jurafsky, D.** (2020). With Little Power Comes Great Responsibility. In
    *Proceedings of EMNLP 2020*, 9263-9274. DOI:
    [10.18653/v1/2020.emnlp-main.745](https://doi.org/10.18653/v1/2020.emnlp-main.745).
    *[§4, the power arithmetic behind "model family is not distinguishable at
    this sample size", and limitation 6.]*

11. **Chicco, D., & Jurman, G.** (2020). The advantages of the Matthews
    correlation coefficient (MCC) over F1 score and accuracy in binary
    classification evaluation. *BMC Genomics*, 21, 6. DOI:
    [10.1186/s12864-019-6413-7](https://doi.org/10.1186/s12864-019-6413-7).
    *[§4/§5 (formerly §5b), where the Giannella et al. results are reported in MCC.]*

12. **Cisco.** (2024). *Cisco 2024 Data Privacy Benchmark Study* (2,600 privacy
    and security professionals, 12 geographies; published 25 January 2024).
    Cisco Newsroom.
    *[§1, the "48% report non-public company information entered into GenAI
    tools" figure. Vendor survey, not peer-reviewed — the draft already says so.
    **Fill in the exact press-release URL and an access date**: the repository
    records the newsroom host and the publication date but not a full path.]*

13. **Cormack, G. V., Grossman, M. R., Hedin, B., & Oard, D. W.** (2010).
    Overview of the TREC 2010 Legal Track. In *Proceedings of the Nineteenth
    Text REtrieval Conference (TREC 2010)*. NIST Special Publication 500-294.
    DOI:
    [10.6028/NIST.SP.500-294.legal-overview](https://doi.org/10.6028/NIST.SP.500-294.legal-overview).
    *[§4, privilege peaks at F1 0.408 and reaches recall 0.715 only at precision
    0.264.]*

14. **Cyberhaven.** (2024). *Corporate data flowing into AI tools* (telemetry
    from ~3 million workers; published 21 May 2024).
    *[§1, the 27.4%-from-10.7% sensitive-share figure. Vendor telemetry with a
    vendor's own definition; the draft flags it as motivating rather than
    measuring. **Flagged:** the repository records the date, the sample size and
    the figures but not a stable URL or the report's exact title. Fill both in,
    or attribute the figure in-text to "Cyberhaven telemetry, May 2024" without
    a formal reference.]*

15. **Dawid, A. P., & Skene, A. M.** (1979). Maximum Likelihood Estimation of
    Observer Error-Rates Using the EM Algorithm. *Journal of the Royal
    Statistical Society: Series C (Applied Statistics)*, 28(1), 20-28.
    DOI: [10.2307/2346806](https://doi.org/10.2307/2346806).
    *[The standard model for combining fallible annotators; limitations 8, 11
    and 12. Note the repository's own caution: Dawid-Skene would read this
    project's one-directional disagreement as pure noise.]*

16. **Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K.** (2019). BERT:
    Pre-training of Deep Bidirectional Transformers for Language Understanding.
    In *Proceedings of NAACL-HLT 2019*, 4171-4186. DOI:
    [10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423).
    *[Named throughout §4/§5 (formerly §5b) as the model of the second method generation; the
    draft never cites it. Add the marker where "BERT" first appears.]*

17. **Dobrovolskyi, I.** (2026). Security Document Classification with a
    Fine-Tuned Local Large Language Model: Benchmark Data and an Open-Source
    System. arXiv:[2605.20368](https://arxiv.org/abs/2605.20368).
    *[§4, the "TorchSight" P 0.909 / R 1.000 result on 100 generated documents —
    the draft's example of a number in the nineties on synthetic data.]*

18. **Egami, N., Hinck, M., Stewart, B. M., & Wei, H.** (2023). Using Imperfect
    Surrogates for Downstream Inference: Design-based Supervised Learning for
    Social Science Applications of Large Language Models. In *Advances in Neural
    Information Processing Systems 36 (NeurIPS 2023)*.
    arXiv:[2306.04746](https://arxiv.org/abs/2306.04746).
    *[Why a human-verified audit subsample is necessary when labels are
    machine-made; limitations 7, 8 and 12.]*

19. **Elangovan, A., He, J., & Verspoor, K.** (2021). Memorization vs.
    Generalization: Quantifying Data Leakage in NLP Performance Evaluation. In
    *Proceedings of EACL 2021*, 1325-1335. DOI:
    [10.18653/v1/2021.eacl-main.113](https://doi.org/10.18653/v1/2021.eacl-main.113).
    *[§3 curation and limitation 18; the train-test similarity audit this
    project's near-duplicate check follows.]*

20. **Feinstein, A. R., & Cicchetti, D. V.** (1990). High agreement but low
    kappa: I. The problems of two paradoxes. *Journal of Clinical Epidemiology*,
    43(6), 543-549. DOI:
    [10.1016/0895-4356(90)90158-L](https://doi.org/10.1016/0895-4356%2890%2990158-L).
    *[§4/§5 (formerly §5b), the named bias paradox behind "criterion shift, not label noise" —
    the single most load-bearing citation in that section.]*

21. **Giannella, C. R., Branting, L. K., Van Guilder, J. A., & Baron, J. R.**
    (2024). Improving Automated Detection of FOIA Deliberative Process
    Privilege Content. *Digital Government: Research and Practice*, 5(2), 1-8.
    DOI: [10.1145/3651226](https://doi.org/10.1145/3651226).
    *[§4/§5 (formerly §5b), the fourth method generation, and the source of the
    not-always-deliberative (NAD) error analysis the conclusion leans on.
    Crossref gives 5(2):1-8; the "Article 15" designation is **not** in the
    Crossref record — check the ACM landing page before printing it.]*

22. **Holm, S.** (1979). A Simple Sequentially Rejective Multiple Test
    Procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
    *[§4, the correction applied over the five pre-declared comparisons.
    **No DOI and not independently verified**: the issue predates the journal's
    DOI coverage and the entry is not in Crossref. The volume, issue, pages and
    year given are the standard bibliographic record.]*

23. **Kish, L.** (1965). *Survey Sampling*. John Wiley & Sons, New York.
    *[§4 and limitation 14, the Kish effective-cluster-size and design-effect
    machinery. **No DOI and not independently verified** (1965 monograph),
    though the attribution is standard.]*

24. **Landis, J. R., & Koch, G. G.** (1977). The Measurement of Observer
    Agreement for Categorical Data. *Biometrics*, 33(1), 159-174.
    DOI: [10.2307/2529310](https://doi.org/10.2307/2529310).
    *[§4, the kappa interpretation bands. The draft and `DECISIONS.md` both
    decline to grade against them; if you cite this, cite it with that caveat,
    which the paper's own authors share.]*

25. **Larooij, M., & Graus, D.** (2026). To Redact, or not to Redact? A Local
    LLM Approach to Deliberative Process Privilege Classification.
    arXiv:[2605.10211](https://arxiv.org/abs/2605.10211). Accepted to the First
    Workshop on Artificial Intelligence & Open Government at ICAIL 2026,
    Singapore.
    *[§4 and §4/§5 (formerly §5b), the third method generation: 19 operating points at 29%
    prevalence, best recall 0.808 at precision 0.554.]*

26. **McDonald, G., Macdonald, C., & Ounis, I.** (2017). Enhancing Sensitivity
    Classification with Semantic Features Using Word Embeddings. In *Advances in
    Information Retrieval (ECIR 2017)*, LNCS 10193, 450-463. DOI:
    [10.1007/978-3-319-56608-5_35](https://doi.org/10.1007/978-3-319-56608-5_35).
    *[Government sensitivity review, the nearest non-FOIA comparable task.]*

27. **McDonald, G., Macdonald, C., & Ounis, I.** (2020). How the Accuracy and
    Confidence of Sensitivity Classification Affects Digital Sensitivity
    Review. *ACM Transactions on Information Systems*, 39(1), 1-34.
    DOI: [10.1145/3417334](https://doi.org/10.1145/3417334).
    *[**This is where the Cohen's kappa 0.5525 figure quoted in §4/§5 (formerly §5b) is actually
    reported**, citing the authors' own 2014 work. See §7, item 3.]*

28. **McDonald, G., Macdonald, C., Ounis, I., & Gollins, T.** (2014). Towards a
    Classifier for Digital Sensitivity Review. In *Advances in Information
    Retrieval (ECIR 2014)*, LNCS 8416, 500-506. DOI:
    [10.1007/978-3-319-06028-6_48](https://doi.org/10.1007/978-3-319-06028-6_48).
    *[The 2014 study the kappa 0.5525 figure originates in. Note the **four**
    authors — the draft's author list for this citation omits Gollins.]*

29. **McNemar, Q.** (1947). Note on the Sampling Error of the Difference Between
    Correlated Proportions or Percentages. *Psychometrika*, 12(2), 153-157.
    DOI: [10.1007/BF02295996](https://doi.org/10.1007/BF02295996).
    *[§4, the secondary test whose mid-p returns 2.8e-36 where the
    randomization test returns 0.43.]*

30. **Neerbek, J., Eskildsen, M., Dolog, P., & Assent, I.** (2020). A Real-World
    Data Resource of Complex Sensitive Sentences Based on Documents from the
    Monsanto Trial. In *Proceedings of the Twelfth Language Resources and
    Evaluation Conference (LREC 2020)*, 1258-1267.
    [aclanthology.org/2020.lrec-1.158](https://aclanthology.org/2020.lrec-1.158/).
    *[The source corpus behind the "Monsanto golden sentences" figures in §4,
    and the Fleiss' kappa 0.33 agreement reference.]*

31. **Northcutt, C. G., Athalye, A., & Mueller, J.** (2021). Pervasive Label
    Errors in Test Sets Destabilize Machine Learning Benchmarks. In *Advances in
    Neural Information Processing Systems 34 (NeurIPS 2021), Track on Datasets
    and Benchmarks*. arXiv:[2103.14749](https://arxiv.org/abs/2103.14749).
    *[Limitations 7, 8 and 12: test-set label error changes which model looks
    better.]*

32. **Oard, D. W., Hedin, B., Tomlinson, S., & Baron, J. R.** (2008). Overview
    of the TREC 2008 Legal Track. In *Proceedings of the Seventeenth Text
    REtrieval Conference (TREC 2008)*. NIST Special Publication 500-277. DOI:
    [10.6028/NIST.SP.500-277.legal-overview](https://doi.org/10.6028/NIST.SP.500-277.legal-overview).
    *[§4/§5 (formerly §5b), the "roughly 80% on both axes" result the precision-ceiling claim has
    to exclude by its document-level, responsiveness and human-in-the-loop
    qualifiers.]*

33. **Park, Y.** (2010). *Automatic detection of confidential information in
    documents*. IBM Research Report RC25055, IBM T. J. Watson Research Center.
    *[§4, P 0.906 / R 0.860 on documents pre-filtered to contain a
    "confidential" cue, where trusting the cue alone gives R 1.000 at P 0.572.
    **Flagged:** the report number and host come from
    `docs/research_notes/prior_work_and_datasets.md`; the author initial and the
    exact title were **not** independently confirmed, and IBM research reports
    carry no DOI. Verify the title page, or cite it as "IBM Research Report
    RC25055 (2010)" with no author initial.]*

34. **Pilán, I., Lison, P., Øvrelid, L., Papadopoulou, A., Sánchez, D., &
    Batet, M.** (2022). The Text Anonymization Benchmark (TAB): A Dedicated
    Corpus and Evaluation Framework for Text Anonymization. *Computational
    Linguistics*, 48(4), 1053-1101. DOI:
    [10.1162/coli_a_00458](https://doi.org/10.1162/coli_a_00458).
    *[§4/§5 (formerly §5b) twice: the twelve trained law students at kappa 0.30 on "confidential
    attribute" at 0.97 observed agreement, and the RoBERTa / Presidio cross-task
    replication. The draft spells the first author "Pilan" — it is **Pilán**.]*

35. **Richie, R., Grover, S., & Tsui, F. (Rich)** (2022). Inter-annotator
    agreement is not the ceiling of machine learning performance: Evidence from
    a comprehensive set of simulations. In *Proceedings of the 21st Workshop on
    Biomedical Language Processing (BioNLP 2022)*, 275-284. DOI:
    [10.18653/v1/2022.bionlp-1.26](https://doi.org/10.18653/v1/2022.bionlp-1.26).
    *[§4/§5 (formerly §5b), the simulation result that models can exceed inter-annotator
    agreement. **The draft calls this "Richie & Cohen 2022" — that is wrong.**
    Kevin Bretonnel Cohen is an editor of the proceedings, not an author. See
    §7, item 4.]*

36. **Rogan, W. J., & Gladen, B.** (1978). Estimating prevalence from the
    results of a screening test. *American Journal of Epidemiology*, 107(1),
    71-76. DOI:
    [10.1093/oxfordjournals.aje.a112510](https://doi.org/10.1093/oxfordjournals.aje.a112510).
    *[The prevalence correction for counting imperfect labels; limitation 12,
    where annotator A is the binding constraint on the positive class.]*

37. **Shen, X., Wingenroth, B., Wang, Z., Kuen, J., Zhu, W., Zhang, R., Wang,
    Y., Ma, L., Liu, A., Liu, H., Sun, T., Hawkins, K. S., Tasker, K.,
    Alexander, G. C., & Gu, J.** (2025). OIDA-QA: A Multimodal Benchmark for
    Analyzing the Opioid Industry Documents Archive.
    arXiv:[2511.09914](https://arxiv.org/abs/2511.09914). Accepted to AAAI 2026,
    AI for Social Impact track.
    *[§3, the reason the UCSF opioid archive is training-only.]*

38. **Timmer, R. C., Liebowitz, D., Nepal, S., & Kanhere, S. S.** (2021). Can
    pre-trained Transformers be used in detecting complex sensitive sentences?
    A Monsanto case study. In *2021 Third IEEE International Conference on
    Trust, Privacy and Security in Intelligent Systems and Applications
    (TPS-ISA)*, 90-97. DOI:
    [10.1109/TPSISA52974.2021.00010](https://doi.org/10.1109/TPSISA52974.2021.00010).
    Preprint: arXiv:[2203.06793](https://arxiv.org/abs/2203.06793).
    *[§4, Monsanto golden sentences at F1 38-62.5. **The draft cites this as
    "Timmer et al. 2022"** — that is the arXiv posting date; the peer-reviewed
    version is TPS-ISA 2021. Prefer the conference entry.]*

39. **Voorhees, E. M.** (2000). Variations in relevance judgments and the
    measurement of retrieval effectiveness. *Information Processing &
    Management*, 36(5), 697-716. DOI:
    [10.1016/S0306-4573(00)00010-8](https://doi.org/10.1016/S0306-4573%2800%2900010-8).
    *[§4/§5 (formerly §5b), expert TREC assessor agreement. The draft says "recomputed by Webber
    2012" — see entry 42 and §7, item 5.]*

40. **Wilson, E. B.** (1927). Probable Inference, the Law of Succession, and
    Statistical Inference. *Journal of the American Statistical Association*,
    22(158), 209-212. DOI:
    [10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953).
    *[§4 and limitation 14, the independence reference against which the
    document-bootstrap interval's design effect of 2.557 is computed.]*

### Resolved but not currently cited in the draft

Add these only if the final report actually cites them. They are resolved here so
that nobody looks them up twice.

41. **Li, Z., Zhu, H., Lu, Z., & Yin, M.** (2023). Synthetic Data Generation
    with Large Language Models for Text Classification: Potential and
    Limitations. In *Proceedings of EMNLP 2023*, 10443-10461. DOI:
    [10.18653/v1/2023.emnlp-main.647](https://doi.org/10.18653/v1/2023.emnlp-main.647).
    *[The source of the synthetic-versus-real training-data gap figures used in
    `docs/SafeDocument build plan.md`. Relevant to §2's frozen-encoder argument
    and §3's synthetic generation, neither of which currently carries a
    citation.]*

42. **Webber, W., Toth, B., & Desamito, M.** (2012). The effect of written
    instructions on assessor agreement. In *Proceedings of SIGIR 2012*,
    1053-1054.
    *[The peer-reviewed companion to the Webber & Oard 2012 slide deck the
    draft attributes the Voorhees kappa recomputation to. **Flagged:** pages and
    venue come from `docs/research_notes/evaluation_and_statistics.md`, which
    records them secondhand from another paper's reference list; not
    independently confirmed, and it is a **different study** from the
    recomputation. See §7, item 5.]*

### Vendor and tool documentation named in §1

Product pages, not literature. Each needs a URL and an access date that only a
human with a browser should fill in. The draft's claim about them is precisely
that **none publishes precision or recall**, so the citation only has to
establish that the product exists and what it classifies.

- Microsoft Purview — trainable classifiers, Microsoft Learn. `URL + access date`
- Google Cloud Sensitive Data Protection — product documentation. `URL + access date`
- Nightfall AI — product documentation. `URL + access date`
- Amazon Macie — AWS documentation. `URL + access date`
- Microsoft Presidio — open-source project documentation. `URL + access date`

---

## 6. Internal artifacts the report should point at instead of a paper

Not references, but the rubric rewards traceability and these are what makes the
numbers checkable:

- `docs/labelling_guideline.md` — v1.1, frozen 2026-12-09, before any test
  paragraph was labelled.
- `docs/DECISIONS.md` — the pre-declaration record, including
  `significance.PRE_DECLARED_COMPARISONS` at commit `eee8051`.
- `docs/DATA_STATEMENT.md` — provenance, redistribution, and the corrected
  strip-audit figures.
- `docs/DATA_CARD.md` — the per-slice data card (added 2026-12-12).
- `data/manifests/test_freeze.json` — the frozen test digest, confirmed to begin
  `c7aa27d9b906`.
- `results/tables/` — every table quoted in the draft, with its producing script
  named beside it.
- `docs/reports/minilm_thresholds.md` and
  `docs/reports/human_model_comparison.md` — the two retrospective reports
  (R-49, 2026-12-12). **Both are explicitly exploratory**: they re-score
  archived predictions on documents whose results were already known. Their
  manifests (`data/manifests/minilm_threshold_comparison.json`,
  `human_model_comparison.json`) carry `read_frozen_test_slice: true` with a
  stated reason, and the second also carries
  `read_human_reliability_sample: true` — the disclosure `CLAUDE.md` requires
  of any script that touches those rows. A grader checking whether the project
  honoured its own access rule should start there.
- `data/manifests/minilm_calibration_agreement.json` — the check that the demo's
  locally rebuilt MiniLM reproduces the archived model: largest absolute score
  difference 2.75e-06 across 283 calibration paragraphs, zero changed binary
  decisions at any of the four cutoffs. Written by
  `scripts/76_verify_minilm_calibration.py`, and it reads no frozen test rows.

---

## 7. Where the repository disagreed with the brief, or the draft disagrees with itself

Found while re-checking numbers and resolving citations. **Nothing in the draft
was edited** — these are for whoever owns it.

1. **Baron, Sayed & Oard is dated three different ways in the draft.** §4 says
   "2020" (the arXiv posting), §4/§5 (formerly §5b) says "ACM JOCCH 2021" in one place and
   "Baron et al. 2022" in another. Crossref gives the journal version as
   **2022**, *JOCCH* 15(1):1-19, DOI 10.1145/3481045. One year, everywhere.

2. **"Baron et al. 2021, best in-domain F1 0.835"** in §4/§5 (formerly §5b) is the same paper as
   entry 6, so it needs the same fix.

3. **The kappa 0.5525 attribution is a secondary citation.** The draft writes
   "McDonald, Macdonald & Ounis, ECIR 2014". The repository's own note
   (`docs/research_notes/evaluation_and_statistics.md`, "Typical agreement on
   sensitivity") records that the figure is **reported in McDonald et al. 2020,
   *ACM TOIS* 39(1)**, citing the authors' own 2014 work. The ECIR 2014 paper
   also has **four** authors; Gollins is missing from the draft's list. Either
   cite the 2020 paper, or cite the 2014 paper having checked the number is in
   it.

4. **"Richie & Cohen 2022" is not the author list.** The BioNLP 2022 paper is
   **Richie, Grover & Tsui**; Kevin Bretonnel Cohen is a proceedings editor.
   The error is in the draft, in `docs/DECISIONS.md`, and in the task brief — so
   it has propagated. Fix all three.

5. **"Webber 2012" is an unpublished slide deck.** The kappa recomputation of
   the Voorhees judgements that §4/§5 (formerly §5b) cites comes from Webber & Oard's 2012 UMD
   talk slides, per `docs/research_notes/evaluation_and_statistics.md`. The
   peer-reviewed Webber, Toth & Desamito SIGIR 2012 paper is a *different*
   study. Cite the slides as a talk, or drop the recomputation and quote
   Voorhees's own overlap figures.

6. **The Giannella et al. NAD figures are traceable only to the draft's own
   prose.** The 26.1% of BERT errors, the 15.5% corpus share and the MCC shifts
   (0.346 to 0.458 on K3, 0.371 to 0.471 on K1) appear nowhere else in the
   repository — not in `results/`, not in `docs/DECISIONS.md`, and not in
   `research_notes/LLM labelled test set validity/precision_ceiling_pressure_test.md`,
   which instead records that the paper was **paywalled (HTTP 403) and its
   metrics could not be extracted**. The draft says it "was read in full on
   2026-12-09", which may well be a later, successful read — but under
   `CLAUDE.md` rule 6 these figures currently have no traceable source. Either
   add a note recording the read, or soften the claim to the paper's qualitative
   finding. **§4 above uses them as the draft states them; if the read cannot be
   substantiated, cut the two percentages from that paragraph and keep the
   argument, which does not depend on them.**

7. **"23.3% of test paragraphs flagged `uncertain`"** (draft §4/§5 (formerly §5b)) does not
   reconcile with `docs/DECISIONS.md`, which records uncertainty-flag rates of
   **10.9% and 1.0%** for the two annotators. Their union is about 11.9%, not
   23.3%. One figure is wrong, or they count different things. It is **not**
   used in §4 above for that reason.

8. **Two Wilson half-widths are in play, and both are right.** The draft quotes
   0.031 (§4) and 0.0311 (limitation 14);
   `results/tables/detectable_difference.csv` has
   `wilson_half_width_at_target = 0.030579` (**corrected 2026-12-12: this item
   read 0.0329, which is in no current table**). They differ because the published
   column is computed at p = 0.90 (the target) while the design-effect
   arithmetic uses p = 0.862 (the measurement): Wilson at n = 376, p = 0.862 is
   0.03490, and (0.05550 / 0.03490)^2 = 2.53. The stored
   `design_effect_from_bootstrap = 2.557` is computed from unrounded bounds, so
   a reader reproducing it from the published three-decimal interval gets 2.53
   rather than 2.557. Quote the stored value and expect that gap. Not an error, but worth a
   half-sentence so a reader can reproduce it.

9. **`fraction_of_attainable_kappa` is 0.9325**, which the markdown table rounds
   to 0.932 and the draft reports as 93.3%. Both are defensible roundings of one
   number; pick one.

**SUPERSEDED, and the reason matters more than the figures** (2026-12-11).
This paragraph previously asserted that "everything else checked out exactly
against `results/tables/`" and listed recall 0.894 [0.846, 0.939], precision
0.475 [0.388, 0.571], AP 0.720 [0.638, 0.801], effective n 168.1 and required
recall 0.938. That check was real when it was made, on 2026-12-09. It was not
repeated after the authoritative run of 2026-12-10 02:05 (commit `593e31d`),
which moved every one of those figures, so the ASSERTION OF VERIFICATION
outlived the verification itself. Live values: recall 0.862 [0.806, 0.917],
precision 0.484 [0.396, 0.585], AP 0.720 [0.636, 0.804], design effect 2.557,
effective n 147.1, required recall 0.941. Before submitting, re-derive every
figure in this file from `results/tables/` at the commit named in
`data/manifests/training_mix.json`. Do not trust this sentence in place of
doing it -- that is precisely the failure this note records.
