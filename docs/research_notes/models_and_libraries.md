# Models and libraries for SafeDocument: modelling choices and December 2026 library status

*Compiled 4 December 2026. "Cited Findings" were read on the linked page during this session. "Inferences" hold my reasoning, recommendations, back-of-envelope estimates, and the results of a local sandbox check (scikit-learn 1.9.1, Python 3.13.18, programmatically generated toy text). The sandbox check only proves that the API calls run on the current stable scikit-learn; it says nothing about accuracy on real data. PyTorch, sentence-transformers, transformers and setfit were not installed in the sandbox and it has no internet, so no code using them was executed. MTEB scores are comparable only inside one table / benchmark version.*

## 1. all-MiniLM-L6-v2: model-card facts, is it still reasonable in late 2026, and which small open embedders are stronger for classification?

### Takeaway
all-MiniLM-L6-v2 is still a legitimate, tiny, Apache-2.0 default (384-d, 22.7M parameters, about 80 MB, truncation at 256 word pieces), but on MTEB classification it sits roughly 9-11 points below same-size 384-d models such as bge-small-en-v1.5, gte-small and e5-small-v2. Swapping the frozen encoder is therefore the cheapest design variation with a plausible payoff; gte-modernbert-base and EmbeddingGemma extend the range upward, static potion models extend it toward extreme CPU speed.

### Cited Findings

#### Model-card facts
- The card gives the output size as 384 dimensions and frames the model as an encoder for sentences and short paragraphs — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Default truncation happens at 256 word pieces, and the fine-tuning run itself capped inputs at 128 tokens — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- The Hub lists 22.7M parameters; the starting checkpoint was nreimers/MiniLM-L6-H384-uncased; the licence is Apache-2.0 — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Training used a contrastive objective over 1,170,060,424 text tuples (Reddit comments, S2ORC, WikiAnswers, PAQ, Stack Exchange, MS MARCO, GOOAQ, Yahoo Answers, code search, image captions, AllNLI, Quora, WikiHow, Simple Wikipedia and several QA sets), for 100k steps at batch size 1,024 on a TPU v3-8 with AdamW at 2e-5 — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- No speed figure appears on the card; the Hub page displayed 157,894,942 downloads for the previous month when read on 4 Dec 2026 — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

#### Speed and size
- A copy of the sbert.net model table reports, on a V100 GPU: all-MiniLM-L6-v2 14,200 sentences/s (80 MB, max length 256); all-MiniLM-L12-v2 7,500/s (120 MB); all-mpnet-base-v2 2,800/s (420 MB, max length 384); paraphrase-MiniLM-L3-v2 19,000/s (61 MB) — [mirror of sbert.net table data](https://huggingface.co/lengocduc195/SentenceTransformer/blob/main/docs/_static/html/models_en_sentence_embeddings.html)
- sbert.net's current page keeps recommending all-mpnet-base-v2 for quality and presents all-MiniLM-L6-v2 as the five-times-faster option whose quality is still good — [sbert.net pretrained models](https://sbert.net/docs/pretrained_models.html)
- On an i7-13700K desktop CPU, a January 2025 Hugging Face post measured all-MiniLM-L6-v2 at about 1,739 sentences/s versus 16,942/s on an RTX 3090; the static model static-retrieval-mrl-en-v1 reached about 107,420/s on that CPU — [HF blog: static embeddings](https://huggingface.co/blog/static-embeddings)
- Sentence Transformers' efficiency guide uses all-MiniLM-L6-v2 as one of its benchmark models (RTX 3090, i7-13700K). Half precision gave a median 2.92x GPU throughput over FP32. For CPU, its decision flow points to OpenVINO int8 quantisation if a small accuracy loss is tolerable, otherwise OpenVINO on Intel CPUs or ONNX elsewhere — [sbert.net: speeding up inference](https://sbert.net/docs/sentence_transformer/usage/efficiency.html)

#### MTEB classification evidence
- MTEB scores classification by fitting a logistic regression (100 iterations maximum) on training-set embeddings and testing it, which is the same frozen-embedding-plus-linear-head protocol as the team's plan — [MTEB paper](https://ar5iv.labs.arxiv.org/html/2210.07316)
- In the 2022 MTEB paper, MiniLM-L6 scored 63.06 on classification (56.26 overall) and MPNet 65.07 (57.78 overall); the authors judged the fine-tuned MPNet and MiniLM models the best speed/quality compromise at that time — [MTEB paper](https://ar5iv.labs.arxiv.org/html/2210.07316)
- Original MTEB (56 English datasets, classification = 12 datasets), as tabulated on two model cards whose overlapping rows agree — [gte-small card](https://huggingface.co/supabase/gte-small); [BGE README](https://huggingface.co/BAAI/bge-small-en-v1.5/raw/main/README.md); per-row sources in the table:

| Model | Dim | Max tokens (table) | Size | Avg (56) | Classification (12) | Source |
|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | 512 (card default 256) | 0.09 GB | 56.26 | 63.05 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| all-MiniLM-L12-v2 | 384 | 512 | 0.13 GB | 56.53 | 63.21 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| all-mpnet-base-v2 | 768 | 514 | 0.44 GB | 57.78 | 65.07 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| e5-small-v2 | 384 | 512 | 0.13 GB | 59.93 | 72.94 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| gte-small | 384 | 512 | 0.07 GB | 61.36 | 72.31 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| bge-small-en-v1.5 | 384 | 512 | not listed | 62.17 | 74.14 | [BGE README](https://huggingface.co/BAAI/bge-small-en-v1.5/raw/main/README.md) |
| e5-base-v2 | 768 | 512 | 0.44 GB | 61.5 | 73.84 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| gte-base | 768 | 512 | 0.22 GB | 62.39 | 73.01 | [gte-small card](https://huggingface.co/supabase/gte-small) |
| bge-base-en-v1.5 | 768 | 512 | 109M params | 63.55 | 75.53 | [BGE README](https://huggingface.co/BAAI/bge-small-en-v1.5/raw/main/README.md) |
| gte-modernbert-base | 768 | 8192 | 149M params | 64.38 | 76.99 | [gte-modernbert-base card](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) |
| modernbert-embed-base | 768 | 8192 | 149M params | 62.62 | not given | [gte-modernbert-base card](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) |
| nomic-embed-text-v1.5 | 768 | 8192 | 0.1B params | 62.28 | not given | [gte-modernbert-base card](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) |

- MTEB(Eng, v2), models under 500M parameters, from the EmbeddingGemma paper's Table 7 (mean over tasks / classification): EmbeddingGemma 308M 69.7 / 87.6; mini-gte 66M 65.1 / 80.0; GIST-small-Embedding-v0 33M 64.8 / 78.2; bge-base-en-v1.5 109M 65.1 / 77.7; bge-large-en-v1.5 335M 65.9 / 78.3; gte-large 335M 64.8 / 75.5. all-MiniLM-L6-v2 is absent from that table — [EmbeddingGemma paper](https://arxiv.org/pdf/2509.20354v1)
- MinishLab's own evaluation (benchmark version not stated) places static models above all-MiniLM-L6-v2 on classification while below it overall: all-MiniLM-L6-v2 55.93 avg / 69.25 classification; potion-base-32M 52.13 / 71.70; potion-base-8M 51.08 / 70.34; GloVe-300d 45.82 / 62.73 — [model2vec results README](https://raw.githubusercontent.com/MinishLab/model2vec/main/results/README.md)

#### Practical constraints of the alternatives
- BGE v1.5 is MIT-licensed; its README only suggests an instruction for short-query-to-passage retrieval and says v1.5 embeddings can be produced without any instruction — [BGE README](https://huggingface.co/BAAI/bge-small-en-v1.5/raw/main/README.md)
- gte-small is MIT-licensed, English-only, and truncates at 512 tokens — [gte-small card](https://huggingface.co/supabase/gte-small)
- e5-small-v2 (12 layers, 384-d, MIT, 512 tokens) loses accuracy without its prefixes; its FAQ prescribes the "query: " prefix when embeddings feed a linear-probe classifier — [e5-small-v2 card](https://huggingface.co/intfloat/e5-small-v2)
- gte-modernbert-base is Apache-2.0, 149M parameters, 768-d, accepts 8,192 tokens, needs transformers >= 4.48.0, and its examples embed raw text without prefixes — [gte-modernbert-base card](https://huggingface.co/Alibaba-NLP/gte-modernbert-base)
- nomic-embed-text-v1.5 (Apache-2.0, 8,192 tokens, Matryoshka sizes 768 down to 64) makes a task prefix mandatory, with `classification: ` for classifier features; its Sentence Transformers snippet passes `trust_remote_code=True`, which the card says stops being necessary from transformers v5.5.0 / sentence-transformers v5.3.0 — [nomic-embed-text-v1.5 card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
- EmbeddingGemma has 308M parameters, 768-d output truncatable to 512/256/128, and a 2K-token context — [EmbeddingGemma paper](https://arxiv.org/pdf/2509.20354v1); [Google model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card?hl=en)
- Access to EmbeddingGemma on the Hub is gated behind acceptance of the Gemma licence; the classification prompt is `task: classification | query: {content}`; float16 activations are unsupported (float32 or bfloat16 instead) — [EmbeddingGemma HF card](https://huggingface.co/google/embeddinggemma-300m)
- potion-base-32M has 32.3M parameters, an MIT licence, was distilled from bge-base-en-v1.5, and loads either through `model2vec.StaticModel.from_pretrained` or `SentenceTransformer("minishlab/potion-base-32M")` — [potion-base-32M card](https://huggingface.co/minishlab/potion-base-32M)
- Under Sentence Transformers v6, a model whose custom module code lives outside the library raises an error unless `trust_remote_code=True` is passed — [v6.0.0 release notes (newreleases.io mirror)](https://newreleases.io/project/github/huggingface/sentence-transformers/release/v6.0.0)

### Inferences
- Still reasonable as the committed baseline: it is small, permissively licensed, still documented and benchmarked by the library maintainers, and fast enough for CPU-only laptops. It is no longer competitive on quality: among 384-d models in the same table, bge-small-en-v1.5 (+11.1), e5-small-v2 (+9.9) and gte-small (+9.3) all beat its 63.05 MTEB-v1 classification average.
- Suggested encoder ablation, in order of effort: (1) bge-small-en-v1.5 as a drop-in (same 384-d, MIT, no prefix, 512-token window); (2) gte-small or e5-small-v2 (remember the "query: " prefix for e5); (3) one base-size model on GPU, gte-modernbert-base (Apache-2.0, no prefix, 8,192 tokens) or EmbeddingGemma (strongest MTEB v2 classification, but gated, prompt-dependent, no fp16); (4) potion-base-32M as the "runs anywhere instantly" point. Reporting accuracy against encoding speed across these is a clean design-decision axis.
- MTEB's classification column is the closest public proxy for "frozen embedding + linear head", but its datasets are sentiment / intent / topic / toxicity style tasks. None measures confidentiality detection in business prose, so rank order on the team's own real validation set may differ.
- The same model scores 63.05 in the MTEB-v1 tables and 69.25 in the model2vec table. Numbers from different tables must not be mixed in the report.
- The dataset list on the all-MiniLM-L6-v2 card contains no SEC-filing, contract or corporate-document corpus, so the embedding space was not shaped on the target genre. This is a further reason to test alternatives and to keep a lexical model in the system.
- Truncation matters for this project: paragraphs longer than 256 word pieces (very roughly 180-200 English words; rule of thumb, not verified) lose their tail, and the model saw at most 128 tokens in training. The team should plot the token-length distribution of real paragraphs; for long ones, split into sentence windows and pool (mean of embeddings, or max of per-chunk probabilities), or use a 512+ token model.
- Compute: at the published throughputs, embedding 3,000-6,000 paragraphs takes seconds on any GPU and at most a few minutes on a laptop CPU, so embeddings should be computed once per encoder and cached to disk (`.npy`), after which head training takes seconds.

### Gaps
- sbert.net's official speed table is loaded from an external file that the fetch tool could not read; the speed numbers above come from a third-party copy of that file and could be outdated.
- No official MTEB(eng, v2) leaderboard row for all-MiniLM-L6-v2 was retrieved; the interactive leaderboard was not queried.
- Parameter counts for bge-small-en-v1.5, gte-small and e5-small-v2 were not confirmed on their cards (commonly quoted as about 33M; unverified).
- No throughput measurement for paragraph-length inputs on a typical student laptop CPU was found; the 1,739 sentences/s figure is a desktop i7-13700K on short retrieval texts.
- No benchmark of any of these encoders on confidential-business-information detection was found.
- Qwen3-Embedding-0.6B, jina and snowflake-arctic models were not investigated.

## 2. Frozen embeddings + MLP or logistic regression versus fine-tuning the encoder on 2,000-5,000 paragraphs; what SetFit offers and its status

### Takeaway
Published comparisons suggest full fine-tuning of a small encoder adds only a few points over frozen features or linear baselines at around 1,000+ labelled examples, with seed-to-seed variance that must be controlled, and I found nothing that measures whether that gain survives training on synthetic text and testing on real text. SetFit is alive (v1.2.0, 4 Sep 2026, compatible with transformers v5 and sentence-transformers v6) and shines with tens of examples per class; with thousands of examples its pair generation has to be capped.

### Cited Findings

#### Frozen versus fine-tuned
- Peters, Ruder and Smith found feature extraction and fine-tuning roughly equivalent for classification-type tasks with BERT (NER, SST-2 and MNLI results close), with fine-tuning clearly ahead only on sentence-pair tasks (MRPC 78.1 to 84.8; STS-B 82.9 to 87.1), and flagged that fine-tuning demands more careful hyperparameter tuning — [Peters et al. 2019](https://ar5iv.labs.arxiv.org/html/1903.05987)
- A vendor benchmark over 26 classification datasets with 1,000 training examples each (weighted F1 on the full test sets) reports: TF-IDF + LogisticRegressionCV 72.9; fastText 68.9; frozen static embeddings + logistic regression 76.3; SetFit on all-MiniLM-L6-v2 74.7; all-MiniLM-L6-v2 fully fine-tuned as a sequence classifier 77.1 — [model2vec results README](https://raw.githubusercontent.com/MinishLab/model2vec/main/results/README.md)
- Inference throughput in that benchmark (hardware unstated): TF-IDF 93,718 samples/s; SetFit 1,010; fine-tuned MiniLM 274 — [model2vec results README](https://raw.githubusercontent.com/MinishLab/model2vec/main/results/README.md)
- For RoBERTa-large in four social-science classification tasks, accuracy stayed below potential under 200 training observations and began levelling off above 500 — [Bucher and Martini 2024](https://arxiv.org/html/2406.08660v2)
- Fine-tuning variance across random seeds is attributed by Mosbach et al. to optimisation difficulties rather than dataset size as such; their stabilising recipe is Adam with bias correction, learning rate 2e-5, 20 epochs, 10% linear warm-up then linear decay, which cut the standard deviation over 25 seeds from 4.5 to 2.7 on RTE, 3.9 to 0.8 on MRPC and 25.6 to 1.8 on CoLA — [Mosbach et al. 2021](https://arxiv.org/pdf/2006.04884)

#### Risk of overfitting to synthetic style
- Across 10 datasets, classifiers trained on GPT-3.5-generated text trailed those trained on real text: for RoBERTa the average macro-F1 gap was 16.9% with zero-shot generation and 6.7% with few-shot generation, and the gap widened sharply on subjective tasks; real data was also the most diverse — [Li et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.647.pdf)
- In a six-task study, adding only 100 real examples to 1,000 synthetic ones lifted RoBERTa F1 on every task when averaged over five prompting methods (for example BoolQ 0.641 to 0.742, NYT 0.604 to 0.742, EMO 0.404 to 0.568), and gains from more synthetic data flattened beyond roughly 1,000 examples — [Li et al., ICML 2024](https://arxiv.org/html/2407.12813v2)

#### SetFit: what it is
- SetFit first fine-tunes a Sentence Transformer contrastively on text pairs built from the labelled examples, then trains a classification head on the resulting embeddings; it needs no prompts or verbalisers — [SetFit paper abstract](https://arxiv.org/abs/2209.11055)
- With 8 examples per class, SetFit-MPNet averaged 62.3 against 43.0 for standard fine-tuning; with 64 per class, 75.3 against 69.7; standard fine-tuning on the full training sets averaged 84.8, and the paper never trains SetFit on full data — [SetFit paper](https://arxiv.org/pdf/2209.11055)
- On Customer Reviews, 8 examples per class gave SetFit 88.5 accuracy versus 58.8 for fine-tuning at the same N and 92.4 for full-data fine-tuning; an 8-shot training run took about 30 seconds on a 16 GB-GPU AWS p3.2xlarge at $0.025 — [SetFit paper](https://arxiv.org/pdf/2209.11055)
- The paper's settings were 20 pair-generation iterations, cosine-similarity loss, batch size 16, maximum length 256, one epoch, and a logistic-regression head — [SetFit paper](https://arxiv.org/pdf/2209.11055)

#### SetFit: maintenance status and compatibility
- PyPI shows setfit 1.2.0 released on 4 Sep 2026, preceded by 1.1.3 (5 Aug 2025), 1.1.2 (3 Apr 2025) and 1.1.1 (13 Jan 2025); it requires Python >= 3.9 and is classified Production/Stable — [PyPI: setfit](https://pypi.org/project/setfit)
- Release 1.2.0 adds compatibility with transformers v5, sentence-transformers v5.4 and v6, huggingface_hub v1 and datasets v4/v5; the maintainers tested transformers 4.41 through 5.16 and sentence-transformers 3.0 through 6.0; Python 3.13 is officially supported; `warmup_ratio` and `logging_dir` disappeared with transformers v5 while SetFit's own `warmup_proportion` keeps working — [setfit releases](https://github.com/huggingface/setfit/releases)
- Since v1.1.0 SetFit delegates training to Sentence Transformers and needs `accelerate` — [setfit releases](https://github.com/huggingface/setfit/releases)
- The GitHub repository carries no archive or deprecation banner and showed 2.8k stars, 145 open issues and 8 open pull requests — [setfit repository](https://github.com/huggingface/setfit)
- Default `TrainingArguments`: `batch_size=(16, 2)`, `num_epochs=(1, 16)`, `max_steps=-1`, `sampling_strategy="oversampling"`, `body_learning_rate=(2e-5, 1e-5)`, `head_learning_rate=0.01`, `loss=CosineSimilarityLoss`, `warmup_proportion=0.1`, `seed=42`; tuple values apply to the embedding phase and the classifier phase respectively — [SetFit Trainer reference](https://huggingface.co/docs/setfit/reference/trainer)
- Three pair-sampling strategies exist: oversampling (default; balances positive and negative pairs by repeating the rarer type), undersampling (balances by dropping pairs of the commoner type) and unique (every possible pair once); `num_iterations` is labelled deprecated in the guide and instead draws that many positive and negative pairs per sample — [SetFit sampling strategies](https://huggingface.co/docs/setfit/conceptual_guides/sampling_strategies)

#### Fine-tuning APIs in Sentence Transformers
- The training guide's example configures `SentenceTransformerTrainingArguments` with `num_train_epochs=1`, `per_device_train_batch_size=16`, `learning_rate=2e-5`, `warmup_steps=0.1`, `fp16=True`, `eval_strategy="steps"`; label columns must be named `label`, `labels`, `score` or `scores`, and the order of the remaining columns matters — [sbert.net training overview](https://sbert.net/docs/training/overview.html)
- `SentenceTransformer.fit()` has survived since v3.0 only as a wrapper that builds a trainer internally, and the API reference marks `fit`/`old_fit` as deprecated training methods — [sbert.net training overview](https://sbert.net/docs/training/overview.html); [SentenceTransformer API reference](https://sbert.net/docs/package_reference/SentenceTransformer.html)
- For single texts with class labels, the loss overview lists the batch triplet family (BatchAllTripletLoss, BatchHardTripletLoss, BatchHardSoftMarginTripletLoss, BatchSemiHardTripletLoss) — [sbert.net loss overview](https://sbert.net/docs/training/loss_overview.html)

### Inferences
- Expected gain from fine-tuning at 2,000-5,000 labelled paragraphs: probably low single digits of F1 on in-distribution validation data (the one multi-dataset comparison at 1,000 examples has fully fine-tuned MiniLM only 0.8 points above a frozen static embedding with logistic regression and 4.2 above TF-IDF). The frozen route is also the lower-variance, laptop-only route.
- Risk analysis for this project: fine-tuning gives every encoder weight the freedom to latch onto generator artefacts (phrasing, length, template residue). With a frozen encoder only the small head can do that. Since the test set contains real documents, frozen embeddings plus a regularised head is the safer default, and fine-tuning should be reported as an ablation whose model selection (early stopping, epoch count) is done on real hand-labelled validation paragraphs, not on synthetic validation data.
- The two synthetic-data studies imply the few hundred real hand-labelled paragraphs are the most valuable training signal. Low-effort ways to use them: add them to training with a higher `sample_weight`, or train on synthetic first and then run a short second stage on real paragraphs. Both are easy "approach innovation" ablations (synthetic only vs. synthetic + real vs. real only).
- Recommended full-fine-tuning recipe if attempted (my synthesis of the sources above, not a tested configuration): load the encoder as a sequence classifier, learning rate 2e-5, 10% warm-up, batch 16-32, maximum length 256, up to 10-20 epochs with early stopping, 3-5 seeds, report mean and standard deviation.
- Where SetFit fits: its measured advantage is in the 8-64 examples-per-class regime; at 1,000 examples the vendor benchmark has it 2.4 points behind plain fine-tuning of the same encoder. The natural use here is on the few hundred real paragraphs alone (its design regime), compared against frozen embeddings + logistic regression trained on the same paragraphs.
- SetFit pair explosion (my arithmetic from the documented strategy definitions): 4,000 training paragraphs at 30% positive yield 7,998,000 unique pairs, and one default "oversampling" epoch would contain about 9.28M pairs, which is not feasible on free Colab. Cap with `max_steps` (for example 1,000-3,000 steps at batch 16), or subsample to a few hundred examples per class. `num_iterations=5` would give 40,000 pairs (2,500 steps at batch 16) but is flagged deprecated.
- Time on a free Colab GPU (order-of-magnitude estimates, not measurements): starting from 14,200 short sentences/s on a V100 for all-MiniLM-L6-v2, allowing for longer paragraph inputs, a slower free-tier GPU and the roughly 3x cost of a training step, fine-tuning MiniLM on 5,000 paragraphs for 5 epochs should take minutes, a base-size encoder (about 5x slower per the sbert table) some tens of minutes, and a capped SetFit run 5-15 minutes. The team should time the first epoch before planning seeds.

### Gaps
- No measured fine-tuning time on a free Colab GPU was found; Colab's FAQ does not name the free GPU type or publish limits.
- No study was found that compares frozen and fine-tuned encoders specifically under synthetic-train / real-test shift.
- The vendor benchmark has no "frozen all-MiniLM-L6-v2 + logistic regression" row, so the frozen-vs-fine-tuned gap for the exact committed model is not directly evidenced.
- SetFit 1.2.0 was tested by its maintainers only up to transformers 5.16 and sentence-transformers 6.0; behaviour with sentence-transformers 6.3.0 and transformers 5.26.0 is unverified (could not be run here).
- The SetFit paper mentions a 1e-3 learning rate for the embedding stage per the fetched summary, while the library default is 2e-5; I did not resolve which is appropriate and would use the library default.

## 3. Best-practice TF-IDF + logistic regression baseline for short paragraphs

### Takeaway
A tuned word 1-2-gram plus character n-gram TF-IDF feeding L2 logistic regression is a credible, seconds-to-train baseline that published work repeatedly finds within a few points of small neural models at around 1,000 training examples. In scikit-learn 1.9.1 the `penalty` argument is deprecated, so grids must be written with `C` and `l1_ratio`, and the default tokeniser silently drops currency amounts and percent signs.

### Cited Findings

#### Evidence that strong linear baselines rival neural models
- Wang and Manning showed that adding word bigrams consistently helps sentiment-style tasks (trigrams slightly hurt), that Naive Bayes beats SVMs on short snippets while SVMs win on long documents, that an SVM over NB log-count ratios is robust across both, and that logistic regression in place of the SVM performs similarly; these simple models matched or beat most published results of the time — [Wang and Manning, ACL 2012](https://aclanthology.org/P12-2018.pdf)
- An ACL 2023 short paper argues linear classifiers on bag-of-words features are competitive, efficient and robust on many text datasets, that BERT-style models only win when applied properly, and that such a baseline should always be run alongside — [Lin et al., ACL 2023](https://aclanthology.org/2023.acl-short.160)
- Galke and Scherp report that a wide MLP on bag-of-words beats graph-based classifiers such as TextGCN and HeteGCN in the inductive setting, while fine-tuned BERT/DistilBERT remain best overall — [Galke and Scherp, ACL 2022](https://aclanthology.org/2022.acl-long.279/)
- With 1,000 training examples, TF-IDF + LogisticRegressionCV averaged 72.9 weighted F1 over 26 datasets versus 77.1 for fully fine-tuned MiniLM; per dataset it was ahead on IMDB (81.78 vs 81.30), within 0.6 on Enron spam (96.30 vs 96.85), and well behind on SST-2 (72.16 vs 82.26) — [model2vec results README](https://raw.githubusercontent.com/MinishLab/model2vec/main/results/README.md)
- Counter-evidence: over 16 datasets with full training data, a fastText linear baseline averaged 0.505 micro-F1 against 0.727 for fine-tuned RoBERTa-large, though the authors note it is comparable to language models on some problems — [Edwards and Camacho-Collados 2024](https://arxiv.org/pdf/2403.17661)

#### scikit-learn API facts (current stable = 1.9.1)
- `TfidfVectorizer` defaults: `analyzer="word"`, `ngram_range=(1, 1)`, `min_df=1`, `max_df=1.0`, `sublinear_tf=False`, `norm="l2"`, `lowercase=True`, `token_pattern=r"(?u)\b\w\w+\b"` (page read is the 1.10 development documentation; the same parameters behaved as described in the 1.9.1 sandbox) — [TfidfVectorizer docs](https://scikit-learn.org/dev/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- `sublinear_tf=True` swaps raw term frequency for 1 + log(tf); `char_wb` builds character n-grams only inside word boundaries, padding word edges with spaces; `min_df` / `max_df` accept either absolute counts or proportions — [TfidfVectorizer docs](https://scikit-learn.org/dev/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- The default token pattern keeps only tokens of two or more alphanumeric characters and treats punctuation purely as a separator; the docs also warn that the built-in English stop list has known issues and suggest a high `max_df` (0.7-1.0) as an automatic alternative — [TfidfVectorizer docs](https://scikit-learn.org/dev/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- The 1.9.1 `LogisticRegression` signature is `(penalty='deprecated', *, C=1.0, l1_ratio=0.0, ..., class_weight=None, solver='lbfgs', max_iter=100, ...)`; `penalty` was deprecated in 1.8 for removal in 1.10, with `l1_ratio=0` standing for L2, `l1_ratio=1` for L1, values in between for elastic net and `C=np.inf` for no penalty — [LogisticRegression docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- `class_weight="balanced"` weights classes by `n_samples / (n_classes * np.bincount(y))`; only `saga` handles elastic net, `liblinear` handles pure L1 or L2, and the docs call `liblinear` a good choice for small datasets — [LogisticRegression docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- Also deprecated since 1.8: `LogisticRegression(n_jobs=...)` (no effect, removal in 1.10). `LogisticRegressionCV` will switch its default `scoring` from accuracy to `neg_log_loss` in 1.11 — [1.8 changelog](https://scikit-learn.org/stable/whats_new/v1.8.html); [1.9 changelog](https://scikit-learn.org/stable/whats_new/v1.9.html)
- For data with group structure, the user guide calls group-wise cross-validation the safer choice; `StratifiedGroupKFold` keeps each group inside one fold while approximately preserving class proportions; preprocessing belongs inside a `Pipeline` so it is refitted on each training fold — [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)

### Inferences
- Recommended baseline and grid (API verified in the sandbox on scikit-learn 1.9.1; no deprecation warnings):

```python
char = TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2)
pipe = Pipeline([
    ("tfidf", FeatureUnion([
        ("word", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.95)),
        ("char", char)])),
    ("clf", LogisticRegression(l1_ratio=0, max_iter=2000))])      # l1_ratio=0 == L2; do not pass penalty=
grid = {"tfidf__word__ngram_range": [(1, 1), (1, 2)],
        "tfidf__word__min_df": [1, 2, 5],
        "tfidf__word__sublinear_tf": [True, False],
        "tfidf__char": ["drop", char],                             # word-only vs word+char
        "clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
        "clf__class_weight": [None, "balanced"]}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)  # groups = template / prompt / source-document id
search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv).fit(texts, y, groups=groups)
```

- Select on PR-AUC (`average_precision`) rather than accuracy or F1 at 0.5, because the operating threshold is chosen afterwards (section 6).
- Group the folds by whatever generated the paragraph (template id, LLM prompt id, source document). Ordinary stratified K-fold would put near-duplicates from the same template in train and validation and inflate every score.
- Sandbox observation: with the default token pattern, the string "Revenue of $4.5 million, up 12% in Q3" tokenises to `12, in, million, of, q3, revenue, up`; the amount "$4.5" and the percent sign vanish. A pattern such as `r"(?u)[$€£]\d[\d,.]*|\d[\d,.]*%|\b\w\w+\b"` preserved `$4.5` and `12%`. Character n-grams also capture these cues. This choice (default vs. cue-preserving tokeniser, or mapping amounts to a placeholder token so the model learns "a currency amount is present" rather than memorising synthetic values) is a cheap, defensible feature-design ablation.
- Optional variants that ran cleanly in the sandbox: sparse L1 model via `LogisticRegression(l1_ratio=1, solver="liblinear")` (short, inspectable feature list for the report) and elastic net via `l1_ratio=0.5, solver="saga", max_iter=5000`.
- `max_iter=100` is the documented default; I raise it to 2,000 because high-dimensional TF-IDF problems often hit that limit (practical experience, not a cited claim).
- Because scikit-learn 1.10 is due to remove `penalty`, code written with `C`/`l1_ratio` only will keep working if Colab or a teammate's laptop upgrades mid-project.

### Gaps
- No published tuning study for TF-IDF baselines on paragraph-level confidentiality detection was found.
- The benefit of number/currency normalisation or the custom token pattern is untested on real data.
- Galke and Scherp's exact WideMLP configuration was not retrieved (only the abstract).

## 4. Combining lexical and semantic signals: late fusion versus early fusion, and stacking without leakage

### Takeaway
Direct evidence that lexical and contextual features complement each other in classification is real but thin and task-specific: one SemEval system gained 4.4 macro-F1 points by concatenating TF-IDF with BERT, shrinking to 0.4 once class weights were applied. Both late fusion (averaging or stacking out-of-fold probabilities) and early fusion (concatenating reduced TF-IDF, embeddings and cue counts into the MLP) are quick to build and make good ablations, provided the meta-learner only ever sees out-of-fold predictions from group-aware folds.

### Cited Findings
- Lim and Tayyar Madabushi concatenated BERT's sentence representation with TF-IDF features (top 6,000 words, through a single-layer network) ahead of a shared classification layer; development macro-F1 for offensive-language detection rose from 0.7378 (BERT) to 0.7819 without cost weights, but only from 0.8085 to 0.8128 with them; the TF-IDF network alone reached 0.7329 — [Lim and Tayyar Madabushi, SemEval-2020](https://arxiv.org/pdf/2008.08547)
- Prakash and Tayyar Madabushi report that stance detection benefits from feature-based information added to a pre-trained model, particularly for under-performing classes, reaching a then state-of-the-art F1 of 63.94 on RumourEval 2019 — [Prakash and Tayyar Madabushi, NLP4IF 2020](https://aclanthology.org/2020.nlp4if-1.3)
- A 2025 preprint proposes TruncatedSVD-reduced TF-IDF (256-d) concatenated with all-mpnet-base-v2 embeddings (1,024-d total, linear SVM), but it is not peer reviewed and its own text describes the SBERT-only and hybrid numbers as a "simulated" experiment that still has to be run; it should not be cited as evidence — [preprints.org 202510.2427](https://www.preprints.org/manuscript/202510.2427)
- `StackingClassifier` fits the base estimators on all of X but trains the final estimator on cross-validated base predictions obtained with `cross_val_predict`; the default final estimator is logistic regression; `passthrough=True` additionally feeds the original features to it; for binary problems one of the two probability columns is dropped as collinear — [StackingClassifier docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
- With `cv="prefit"` the final estimator is trained on non-cross-validated predictions, which the documentation says carries a very high overfitting risk when the base models saw the same data — [StackingClassifier docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
- Default integer/None `cv` in `StackingClassifier` uses unshuffled stratified folds — [StackingClassifier docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
- FinBERT-FLS is a ready-made three-class classifier (specific / non-specific / not forward-looking) fine-tuned from FinBERT on 3,500 annotated MD&A sentences from Russell 3000 annual reports; its card states testing with transformers 4.18.0 — [finbert-fls card](https://huggingface.co/yiyanghkust/finbert-fls)

### Inferences
- Late fusion, simplest form: average the calibrated probabilities of the TF-IDF model and the embedding model. No extra training, no leakage risk beyond the base models.
- Late fusion, stacked form (sandbox-verified pattern). Because the two base models take different inputs (raw text vs. cached embeddings), manual out-of-fold stacking is easier than `StackingClassifier`:

```python
cv_in = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1)
oof_lex = cross_val_predict(lex_pipe, texts_tr, y_tr, cv=cv_in, groups=g_tr, method="predict_proba")[:, 1]
oof_sem = cross_val_predict(sem_clf,  emb_tr,   y_tr, cv=cv_in, groups=g_tr, method="predict_proba")[:, 1]
meta = LogisticRegression(l1_ratio=0).fit(np.c_[logit(oof_lex), logit(oof_sem)], y_tr)   # 2 weights + bias
lex_pipe.fit(texts_tr, y_tr); sem_clf.fit(emb_tr, y_tr)                                   # refit bases on all training data
p_test = meta.predict_proba(np.c_[logit(lex_pipe.predict_proba(texts_te)[:, 1]),
                                  logit(sem_clf.predict_proba(emb_te)[:, 1])])[:, 1]
```

- Leakage rules for stacking: (1) the meta-learner trains only on out-of-fold predictions; (2) the same group-aware folds are used for both base models; (3) TF-IDF vocabulary, SVD and scalers live inside the pipeline so they are refitted per fold; (4) thresholds and calibration are fitted on a separate real-validation split, never on test. `StackingClassifier` also ran in the sandbox by stacking sparse TF-IDF columns and dense embedding columns into one matrix and selecting column slices per base pipeline, but its built-in folds are not group-aware unless a splitter with precomputed splits is passed.
- Early / intermediate fusion recipe: `[TruncatedSVD(TF-IDF, 100-300 components) | sentence embedding (384-d) | handcrafted cues (5-15 features)]`, each block standardised, into the MLP. Reducing TF-IDF first keeps the lexical block from swamping the embedding block. This ran in the sandbox with `TruncatedSVD` + `StandardScaler` + `MLPClassifier`.
- Candidate cue features (regex counts, all cheap): currency amounts; numbers and percentages; dates, quarters and fiscal years; forward-looking verbs (will, expect, anticipate, plan, intend, forecast, project, target); legal and HR vocabulary hits; markers such as "confidential", "draft", "internal only", "privileged"; capitalised-token ratio (named entities); paragraph length. An ablation table (embeddings only; + TF-IDF-SVD; + cues; all) directly answers "does feature design help", which the grading rubric rewards.
- Expectation management: in the one controlled comparison retrieved, most of the fusion gain disappeared once class weighting was fixed. Fusion is most likely to help on the real test set if the two models fail on different paragraphs; a quick check is the agreement rate and McNemar table between the two base models on real validation data.
- FinBERT-FLS could supply a "forward-looking probability" feature, but it is a BERT-base model (slower than MiniLM) whose card predates transformers v5; a regex cue list is the lower-risk option within three days.
- Analogy from prior work: the lexical model anchors on explicit markers and domain terms that also exist in real documents, while the embedding model generalises across paraphrase; under synthetic-to-real shift, an ensemble hedges against either one having learned generator artefacts. This is a hypothesis to test, not an established result.

### Gaps
- No peer-reviewed head-to-head of late versus early fusion of TF-IDF and sentence embeddings on small datasets was found.
- No evidence was found on handcrafted numeric / currency / date cue features for confidentiality or sensitive-document detection specifically.
- The count-based features and integration architecture in Prakash and Tayyar Madabushi were not retrievable from the abstract page.

## 5. Using context: section headings and neighbouring paragraphs

### Takeaway
Related work on sequential and context-aware sentence classification consistently finds that neighbouring text helps, with gains ranging from about one accuracy point to twelve depending on how context-dependent the labels are. For this project the lowest-risk implementations are feature-level: concatenate separately computed embeddings of the heading and of the adjacent paragraphs to the paragraph's own embedding, rather than stuffing more text into a 256-word-piece window.

### Cited Findings
- Cohan et al. encode all sentences of a document in one BERT pass, separated by [SEP] tokens, and classify each sentence from its [SEP] representation, so self-attention can use every other sentence directly; no hierarchical encoder is needed and a CRF layer did not help — [Cohan et al. 2019](https://ar5iv.labs.arxiv.org/html/1909.04054)
- That joint model reached micro-F1 92.9 / 83.1 / 84.8 on PubMed-RCT / CSAbstruct / NICTA, against 89.6 / 78.8 / 78.4 for a two-step BERT + Transformer baseline; the gap was largest on the small datasets (about 2,200 and 1,000 abstracts) — [Cohan et al. 2019](https://ar5iv.labs.arxiv.org/html/1909.04054)
- In their error analysis, 34 of 134 examples fixed by the joint model were judged to require context, and long documents were split to stay under 10 sentences per pass — [Cohan et al. 2019](https://ar5iv.labs.arxiv.org/html/1909.04054)
- Song, Petrak and Roberts add left and right context sentences (encoded cheaply with a forgetting-factor scheme, then concatenated with the focus-sentence representation before the output layer); accuracy rose from 59.43 to 71.49 on IEMOCAP dialogue emotion and from 89.86 to 90.85 on the binary adverse-drug-effect corpus, at almost unchanged training time — [Song et al., EMNLP 2018](https://aclanthology.org/D18-1107.pdf)
- In that paper's sweep, weighting nearer context sentences more (decay 0.9) worked better than weighting all context equally — [Song et al., EMNLP 2018](https://aclanthology.org/D18-1107.pdf)

### Inferences
- Simple implementations, in increasing effort:
  1. Heading prefix: embed `"{section heading}. {paragraph}"`. One line of code, but the heading must come first and stay short because of the 256-word-piece truncation.
  2. Heading as a separate vector: `[e(paragraph) | e(heading)]` (768-d input for a 384-d encoder). Keeps the paragraph's full token budget.
  3. Neighbour vectors: `[e(paragraph) | e(heading) | mean(e(previous), e(next))]`, or a distance-weighted mean over a window of two or three paragraphs on each side (the decay idea from Song et al.).
  4. Document-level features: relative position in the document, heading depth, and the document's mean paragraph embedding (a crude "what kind of document is this" signal).
  5. Two-pass smoothing: feed the first-pass probabilities of the neighbouring paragraphs as extra features to a second-stage model (using out-of-fold first-pass predictions, as in section 4).
- The size of the benefit depends on how context-dependent the label is. Dialogue emotion (+12 points) is highly contextual; the binary medical sentence task gained about 1 point. Confidentiality is plausibly in between: a bare table-like paragraph of numbers is confidential or not depending on whether the heading says "FY2027 forecast (draft)" or "Results as reported in Form 10-K".
- Main practical obstacle: template- or LLM-generated standalone paragraphs have no heading or neighbours. Options are (a) generate synthetic paragraphs inside synthetic documents with headings, (b) fill missing context with zero vectors plus a binary "has context" flag and randomly drop context during training so the model does not depend on it, or (c) learn the context model only from the real hand-labelled documents. Without one of these, a context feature that exists only at test time is a train/test mismatch.
- Evaluation must split by document: neighbouring paragraphs from one document in both train and test would leak context features directly.

### Gaps
- No study was found on headings or neighbouring paragraphs for confidentiality / sensitive-content classification of business documents.
- The related work retrieved concerns sentences in scientific abstracts, dialogue and biomedical text, where rhetorical order is strong; transfer to business prose is an assumption.
- No ablation on the number of context units for embedding-based (frozen encoder) classifiers was found.

## 6. Class imbalance, calibration and thresholding for a recall >= 0.90 operating point

### Takeaway
The literature favours leaving the class distribution alone (or using class weights), then calibrating and moving the decision threshold, over resampling, which distorts probabilities without improving ranking. Calibration and thresholds fitted on in-distribution data do not carry over reliably under shift, so the threshold for recall >= 0.90 should be chosen on real hand-labelled validation paragraphs, with a safety margin, and reported with a confidence interval.

### Cited Findings

#### Imbalance handling
- In simulations and an ovarian-cancer case study with standard and ridge logistic regression, random undersampling, random oversampling and SMOTE produced no higher AUC than doing nothing, strongly over-estimated minority-class probabilities, and gave a sensitivity/specificity trade-off that simply shifting the probability threshold also achieved — [van den Goorbergh et al., JAMIA 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395)
- Cost weighting was the larger lever in the SemEval system above: BERT's development macro-F1 went from 0.7378 to 0.8085 with class cost weights — [Lim and Tayyar Madabushi, SemEval-2020](https://arxiv.org/pdf/2008.08547)
- Mukhoti et al. find networks trained with focal loss are better calibrated than cross-entropy ones, reach state-of-the-art calibration when followed by temperature scaling, and keep accuracy in almost all cases; their experiments use fixed gamma of 1, 2 or 3 and a sample-dependent schedule — [Mukhoti et al. 2020](https://ar5iv.arxiv.org/html/2002.09437)
- `MLPClassifier` has no `class_weight` parameter; per-sample weighting through `fit(X, y, sample_weight=...)` arrived in version 1.7 — [MLPClassifier docs](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- PyTorch's `BCEWithLogitsLoss` takes a `pos_weight` tensor; the documentation's example sets it to 3 for a class with 100 positives and 300 negatives — [PyTorch 2.15 docs](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html)

#### Calibration methods
- Guo et al. show modern neural networks are poorly calibrated and present temperature scaling, a one-parameter relative of Platt scaling, as usually the most effective fix; on text models it cut expected calibration error from 8.02% to 4.11% on 20 Newsgroups and from 6.63% to 1.84% on binary SST, but slightly worsened an already well-calibrated Reuters model (0.85% to 0.91%) — [Guo et al. 2017](https://ar5iv.labs.arxiv.org/html/1706.04599)
- scikit-learn's `CalibratedClassifierCV` offers `method="sigmoid"` (Platt), `"isotonic"` and, since 1.8, `"temperature"`; isotonic is discouraged when calibration samples number far fewer than 1,000 because it overfits, and sigmoid may be preferable for badly calibrated models on very imbalanced data because it fits an intercept — [CalibratedClassifierCV docs](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
- An already-fitted model is calibrated by wrapping it in `FrozenEstimator` and fitting the calibrator on disjoint data — [CalibratedClassifierCV docs](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)

#### Calibration and thresholds under distribution shift
- Ovadia et al. observe that uncertainty quality degrades with increasing shift for every method tested, that temperature scaling tuned on i.i.d. validation data stops being calibrated on shifted data (and on one tabular task made Brier score worse than no calibration), that good i.i.d. calibration does not predict calibration under shift, and that small deep ensembles (around five members) were the most robust, including on a 20 Newsgroups text model — [Ovadia et al. 2019](https://ar5iv.arxiv.org/html/1906.02530)
- For BERT and RoBERTa with a temperature learned on in-domain development data, in-domain calibration error fell to about 0.8-1.1, while out-of-domain error stayed far higher (for example 12.83 for BERT on HellaSWAG, slightly worse than the unscaled 12.62); label smoothing helped out-of-domain calibration — [Desai and Durrett 2020](https://ar5iv.arxiv.org/html/2003.07892)
- When class priors differ between training data and deployment data, a classifier's posterior estimates are no longer valid for the deployment data; Saerens et al. give an EM procedure that re-adjusts outputs to the new priors without retraining and estimates those priors — [Saerens et al. 2002](https://mlanthology.org/neco/2002/saerens2002neco-adjusting)

#### Threshold selection tooling
- scikit-learn's guide separates learning probabilities from the decision rule and calls the hard-coded 0.5 cut-off unsuitable for most use cases — [scikit-learn threshold guide](https://scikit-learn.org/dev/modules/classification_threshold.html)
- `TunedThresholdClassifierCV` (added in 1.5) picks the cut-off by internal 5-fold stratified cross-validation, maximising balanced accuracy by default or any scorer, optionally constrained by another metric; `cv="prefit"` is only safe when the tuning data differ from the training data — [TunedThresholdClassifierCV docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html)
- A manually chosen cut-off is applied with `FixedThresholdClassifier(FrozenEstimator(model), threshold=...)` — [scikit-learn threshold guide](https://scikit-learn.org/dev/modules/classification_threshold.html)
- Version 1.8 added `metrics.confusion_matrix_at_thresholds` and `metrics.d2_brier_score` — [1.8 changelog](https://scikit-learn.org/stable/whats_new/v1.8.html)

### Inferences
- Recommended order of preference for imbalance: (1) no resampling, select models by PR-AUC, move the threshold; (2) class weights (`class_weight="balanced"` for logistic regression; `sample_weight` for `MLPClassifier`; `pos_weight` in PyTorch); (3) focal loss only as an optional ablation in a PyTorch MLP (gamma 1-3); (4) avoid SMOTE-style resampling of embeddings. Note that weighting, like resampling, shifts predicted probabilities, so calibrate afterwards.
- With only a few hundred real hand-labelled paragraphs, use Platt (`sigmoid`) or temperature calibration; do not use isotonic. In the sandbox toy run, isotonic fitted on 200 samples had much worse log-loss than sigmoid, consistent with the documentation's warning (toy data, illustrative only).
- Platt and temperature scaling are monotone transformations, so they do not change ranking metrics (PR-AUC, ROC-AUC); their role here is to make averaged or stacked probabilities meaningful and the threshold interpretable.
- The synthetic training set's class ratio is an arbitrary design choice, so by the prior-shift argument the model's raw probabilities are biased for real documents regardless of model quality. Fit calibration and the threshold on real paragraphs.
- Threshold recipe for recall >= 0.90: split real hand-labelled documents into real-validation and real-test by document; on real-validation, compute `precision_recall_curve` and take the largest threshold whose recall still meets the target; freeze it; report recall, precision and flagged-fraction on real-test once. Aim the validation target above 0.90 (for example 0.93-0.95) to leave margin. The constrained-scorer route also works: `TunedThresholdClassifierCV(model, scoring=make_scorer(precision_at_recall, min_recall=0.90))` ran in the sandbox, as did `FixedThresholdClassifier(FrozenEstimator(...))`; `sklearn.metrics.confusion_matrix_at_thresholds` and `metric_at_thresholds` both exist in 1.9.1.
- Statistical honesty about the operating point (my computation): an observed recall of 0.90 on 50 real positives has a 95% Wilson interval of about 0.79-0.96; on 100 positives 0.83-0.95; on 200 positives 0.85-0.93. With "a few hundred" labelled real paragraphs, of which perhaps a third are positive, the project can show recall is around 0.90 but cannot certify it is above 0.90. The report should state the interval.
- Transfer expectation: a threshold tuned on synthetic validation data should be assumed not to deliver the same recall on real text; the shifted-calibration studies show even well-calibrated in-domain models drift out of domain. Showing this explicitly (recall at the synthetic-tuned threshold vs. the real-tuned threshold on real test data) is a compact, gradeable experiment.
- A cheap robustness measure with direct support from the shift literature: average 3-5 MLP heads trained with different seeds on the frozen embeddings (a small deep ensemble). It costs seconds and also provides the seed variance needed for significance reporting.

### Gaps
- No paper was found that measures how recall-targeted thresholds transfer specifically from LLM-generated training text to real documents.
- The Guo et al. page was truncated before the formal statement that temperature scaling leaves the predicted class unchanged; I rely on the mathematical fact that it is monotone.
- Mukhoti et al.'s NLP results (20 Newsgroups, SST) were beyond the truncated portion of the page and are not reported here.
- Whether label smoothing or focal loss improves out-of-domain calibration for a small MLP on frozen embeddings is untested.

## 7. Library status as of December 2026: versions, breaking changes, Colab install lines, reproducibility

### Takeaway
As of 4 December 2026 the current stable releases are sentence-transformers 6.3.0, transformers 5.26.0, scikit-learn 1.9.1, PyTorch 2.15.0 and setfit 1.2.0; the whole stack now needs Python >= 3.11 in practice, and Colab's newest runtime (2026.10) ships Python 3.13 with PyTorch 2.11. The breaking changes that matter for this project are sentence-transformers v6 requiring transformers v5, the removal of `warmup_ratio` in transformers v5, and scikit-learn's deprecation of `LogisticRegression(penalty=...)` and removal of `CalibratedClassifierCV(cv="prefit")`.

### Cited Findings

#### Versions and requirements

| Library | Latest stable | Released | Python | Source |
|---|---|---|---|---|
| sentence-transformers | 6.3.0 | 11 Nov 2026 | >= 3.10 | [PyPI](https://pypi.org/project/sentence-transformers) |
| transformers | 5.26.0 | 4 Dec 2026 | >= 3.11 | [PyPI](https://pypi.org/project/transformers) |
| scikit-learn | 1.9.1 | 10 Sep 2026 | >= 3.11 | [PyPI](https://pypi.org/project/scikit-learn/) |
| torch | 2.15.0 | 28 Oct 2026 | >= 3.11 | [PyPI](https://pypi.org/project/torch/) |
| setfit | 1.2.0 | 4 Sep 2026 | >= 3.9 | [PyPI](https://pypi.org/project/setfit) |

- Recent sentence-transformers history: 6.0.0 on 18 Aug 2026, 6.0.1 on 31 Aug, 6.1.0 on 18 Sep, 6.2.0 on 21 Oct, 6.3.0 on 11 Nov; the project page recommends Python 3.10+, PyTorch 2.2+ and transformers v5.0+ — [PyPI: sentence-transformers](https://pypi.org/project/sentence-transformers)
- transformers shipped 5.25.0, 5.25.1 and 5.26.0 on 1, 2 and 4 December 2026, i.e. several releases per week — [PyPI: transformers](https://pypi.org/project/transformers)
- A PyTorch 2.16 release candidate followed the 1 Dec 2026 branch cut, with 2.16.0 planned for 17 Dec 2026 — [PyTorch dev-discuss](https://dev-discuss.pytorch.org/latest.md)
- Conflict: the static text of PyTorch's "get started" page fetched today showed "Stable (2.7.0)", contradicting PyPI, the dev forum and the existence of 2.15 documentation; that page builds its command with a JavaScript selector, so the static text is probably stale — [pytorch.org get-started](https://pytorch.org/get-started/locally/)
- scikit-learn 1.9.0 dates from June 2026 and 1.8.0 from December 2025 — [1.9 changelog](https://scikit-learn.org/stable/whats_new/v1.9.html); [1.8 changelog](https://scikit-learn.org/stable/whats_new/v1.8.html)

#### Breaking or notable API changes
- Sentence Transformers 6.0 raised minimum dependencies to torch >= 2.2 and transformers >= 5.0.0, < 6.0.0 (v4 compatibility code removed), huggingface-hub >= 1.3.0, scikit-learn >= 1.1.0 — [v6.0.0 release notes (newreleases.io mirror)](https://newreleases.io/project/github/huggingface/sentence-transformers/release/v6.0.0)
- Other v6.0 breaks: `model.similarity` is now a method and can no longer be reassigned; custom-code models need `trust_remote_code=True` even from a local path; models saved by v6 with a `Normalize` module cannot be loaded by older versions; `encode()` output dtypes are unchanged — [v6.0.0 release notes (newreleases.io mirror)](https://newreleases.io/project/github/huggingface/sentence-transformers/release/v6.0.0)
- The current `encode` signature is `encode(inputs, prompt_name=None, prompt=None, batch_size=32, show_progress_bar=None, output_value="sentence_embedding", precision="float32", convert_to_numpy=True, convert_to_tensor=False, device=None, normalize_embeddings=False, truncate_dim=None, pool=None, chunk_size=None)`; `max_seq_length` is a property and longer inputs are truncated — [SentenceTransformer API reference](https://sbert.net/docs/package_reference/SentenceTransformer.html)
- Deprecated in the current API reference: `encode_multi_process` (use `encode(pool=...)`), `get_max_seq_length` (use the property), `fit`/`old_fit`, `tokenize` (use `preprocess`); the docs sidebar lists a rename of `tokenizer_kwargs` to `processor_kwargs` — [SentenceTransformer API reference](https://sbert.net/docs/package_reference/SentenceTransformer.html)
- Transformers v5 made PyTorch the sole backend (TensorFlow/Flax support ended) and kept only the `tokenizers`-backed tokenisers — [HF blog: Transformers v5](https://huggingface.co/blog/transformers-v5)
- `warmup_ratio` and `logging_dir` no longer exist as training arguments in transformers v5 — [setfit releases](https://github.com/huggingface/setfit/releases); the Sentence Transformers example now writes `warmup_steps=0.1` — [sbert.net training overview](https://sbert.net/docs/training/overview.html)
- scikit-learn 1.8: `LogisticRegression(penalty=...)` and `n_jobs` deprecated for removal in 1.10; `l1_ratio` default changed to 0.0; temperature scaling added to `CalibratedClassifierCV`; `PassiveAggressiveClassifier` deprecated — [1.8 changelog](https://scikit-learn.org/stable/whats_new/v1.8.html)
- scikit-learn 1.9: lbfgs logistic regression now works in float32 when given float32 data; `SVC(probability=...)` deprecated in favour of `CalibratedClassifierCV`; `MLPClassifier` early stopping no longer fails on string labels; `LogisticRegressionCV` default scoring will change in 1.11 — [1.9 changelog](https://scikit-learn.org/stable/whats_new/v1.9.html)

#### Colab
- Runtime 2026.10 (the newest listed) has Python 3.13.18, PyTorch 2.11.0, numpy 2.1.3, TensorFlow 2.21.0 on Ubuntu 24.04.5; runtime 2026.07 has Python 3.12.13, PyTorch 2.11.0, numpy 2.0.2; older runtimes stay selectable for a year under Runtime > Change runtime type — [Colab runtime versions FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)
- Free-tier resources are not guaranteed, limits are unpublished and fluctuate, GPU types vary over time, notebooks run at most 12 hours and idle runtimes time out — [Colab FAQ](https://research.google.com/colaboratory/faq.html)

#### Reproducibility
- PyTorch's notes state that fully reproducible results are not guaranteed across releases, commits or platforms, nor between CPU and GPU runs even with identical seeds — [PyTorch 2.15 reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- Recommended controls there: `torch.manual_seed`, `random.seed`, `np.random.seed`; `torch.backends.cudnn.benchmark = False`; `torch.use_deterministic_algorithms(True)`; and for `DataLoader`, a seeded `torch.Generator` plus a `worker_init_fn` that seeds NumPy and `random` — [PyTorch 2.15 reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- SetFit's training arguments default to `seed=42` — [SetFit Trainer reference](https://huggingface.co/docs/setfit/reference/trainer)
- Dror et al. document that significance testing is often skipped or misapplied in NLP papers and propose a protocol for choosing a test per evaluation setup — [Dror et al., ACL 2018](https://aclanthology.org/P18-1128/)

### Inferences
- Effective Python floor is 3.11 (set by transformers, scikit-learn and torch); 3.12 or 3.13 are the safe choices because setfit lists support only up to 3.13.
- Suggested Colab cell (keeps Colab's CUDA-matched PyTorch 2.11, which satisfies the torch >= 2.2 requirement). Not executed here because the sandbox has no internet:

```python
!pip install -q "sentence-transformers==6.3.0" "scikit-learn==1.9.1"
# optional extras, only if those experiments are run:
# !pip install -q "setfit==1.2.0"      # maintainers tested up to transformers 5.16 / sentence-transformers 6.0
# !pip install -q model2vec            # version not checked in this research
import sys, torch, sklearn, transformers, sentence_transformers
print(sys.version, torch.__version__, sklearn.__version__, transformers.__version__, sentence_transformers.__version__)
!pip freeze > requirements-lock.txt   # commit this file; restart the runtime if pip replaced an already-imported package
```

- Let pip resolve transformers from sentence-transformers' `>=5.0,<6.0` constraint and record whatever it picks in the lock file, rather than hand-pinning a release that is hours old. Because transformers releases several times a week, every teammate and the final run should install from the same lock file.
- If SetFit fails against the newest stack, run it in a separate Colab session pinned inside the range its maintainers tested (for example `sentence-transformers==6.0.1` with `transformers>=5.16,<5.17`).
- Laptops: Python 3.12 virtual environment, `pip install torch==2.15.0 sentence-transformers==6.3.0 scikit-learn==1.9.1`. On Linux the default torch wheel bundles GPU libraries and is large; PyTorch's CPU-only wheels are served from the `https://download.pytorch.org/whl/cpu` index (pattern known from the selector; the exact command was not shown in the fetched page text, so confirm on pytorch.org).
- Code hygiene implied by the changelogs: never pass `penalty=` to `LogisticRegression` (sandbox: `penalty="l2"` emits a `FutureWarning` on 1.9.1, while `C=..., l1_ratio=0` is silent); never use `CalibratedClassifierCV(cv="prefit")` (sandbox: raises `InvalidParameterError` on 1.9.1; use `FrozenEstimator`); in transformers-v5 training code use `warmup_steps` instead of `warmup_ratio`; do not copy pre-2024 tutorials that call `model.fit()` with `InputExample` objects; scikit-learn 1.10 may appear during the project and will remove `penalty`, another reason to pin 1.9.1.
- Minimal usage that matches the current API reference (not executed here): `model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`, then `E = model.encode(paragraphs, batch_size=64, normalize_embeddings=True, show_progress_bar=True)`, which returns a NumPy array by default.
- Compute requirements summary: TF-IDF + logistic regression and MLP-on-cached-embeddings train in seconds on any laptop CPU; encoding 3,000-6,000 paragraphs with a MiniLM/bge-small class model is CPU-feasible (minutes at worst) and trivial on a GPU; base-size encoders, EmbeddingGemma, fine-tuning and SetFit want the free Colab GPU. Model downloads range from about 80 MB (MiniLM) and 420 MB (mpnet-base), per the sbert table, to roughly 1.2 GB for a 308M-parameter float32 model (my arithmetic at 4 bytes per parameter).
- Sentence-embedding arrays are float32, and from scikit-learn 1.9 `LogisticRegression(solver="lbfgs")` trains at float32 precision on float32 input. Cast embeddings to float64 before fitting if results must match numbers produced on an older scikit-learn.
- Reproducibility checklist: fix `random_state` in every scikit-learn splitter and estimator; seed Python, NumPy and torch; cache embeddings to disk keyed by model name and library version so every experiment reuses identical vectors; compute embeddings on one device type for all experiments (CPU and GPU results can differ slightly); save `pip freeze`; keep the document-level train / real-validation / real-test split in a file under version control; run neural heads with at least 5 seeds and report mean and standard deviation.
- Significance testing that ran in the sandbox with SciPy only: exact McNemar test on paired test-set predictions (`scipy.stats.binomtest` on the discordant counts) for threshold-based comparisons, and a paired bootstrap over test paragraphs (2,000 resamples) for the difference in PR-AUC or recall at the chosen threshold. With a few hundred real test paragraphs, only fairly large differences will reach significance; resampling whole documents rather than paragraphs is the more conservative variant when paragraphs from one document are correlated.

### Gaps
- Colab's runtime FAQ does not list the preinstalled versions of transformers, sentence-transformers or scikit-learn, so whether the pip line upgrades or downgrades them is unknown until the version print is run.
- Release notes for sentence-transformers 6.1-6.3 and for transformers after 5.15 were not read; no additional breaking changes are known to me, but this is unverified.
- The v6.0.0 breaking-change list comes from a release-notes mirror (newreleases.io), not from github.com directly.
- The exact CPU-only pip command for PyTorch 2.15 was not confirmed on an official page.
- How to pin a Hub model revision in `SentenceTransformer(...)` and the default seed of `SentenceTransformerTrainingArguments` were not confirmed in the fetched documentation.
- Whether scikit-learn 1.10 will be released before 13 December 2026 is unknown; only its development documentation was seen.
- The current model2vec version was not checked.

## 8. Would a zero-shot local LLM classifier be a meaningful extra baseline, and what did comparable papers find?

### Takeaway
Yes, as a reference point rather than a contender: every comparison retrieved has fine-tuned small encoders beating zero-shot generative models when trained on real labelled data, usually by wide margins, and small local open models do worst. The twist for SafeDocument is that its training data are mostly synthetic, and in one study a prompted LLM beat a RoBERTa classifier trained only on LLM-generated data on four of six tasks, so the baseline is informative in both directions.

### Cited Findings
- On four tasks, fine-tuned RoBERTa/DeBERTa/ELECTRA/XLNet models beat zero-shot GPT-3.5, GPT-4 and Claude 3 Opus every time: sentiment accuracy 0.92 versus 0.87 for GPT-4; Kavanaugh stance 0.94 versus 0.58; German emotion detection 0.89 versus 0.20; EU-position coding 0.92 versus 0.38. Fine-tuned models were scored on small held-out test sets while zero-shot models labelled full datasets, only zero-shot prompting was tested, and the paper is a preprint — [Bucher and Martini 2024](https://arxiv.org/html/2406.08660v2)
- Across 16 datasets, fully fine-tuned RoBERTa-large averaged 0.727 micro-F1, whereas zero-shot Flan-T5-large averaged about 0.416 and LLaMA-2 7B about 0.309; on binary tasks the best prompting result (one-shot Flan-T5, 0.553) trailed fine-tuned T5 (0.672) by 0.119 — [Edwards and Camacho-Collados 2024](https://arxiv.org/pdf/2403.17661)
- For pathology-report classification, a zero-shot open 12B model (Mistral NeMo Instruct) scored macro-F1 0.76 / 0.54 / 0.65 on three tasks, against 0.95-0.97 / 0.78-0.85 / 0.60-0.78 for fine-tuned 108M-345M encoders; on the smallest task (1,000 training reports) two generic fine-tuned encoders (0.60-0.61) fell below the zero-shot LLM — [Gondara et al. 2025](https://arxiv.org/pdf/2504.21191)
- In a 2026 preprint on nine-class event coding, fine-tuned encoders reached 79.7% and 75.8% accuracy on a 2,000-event sample, the best zero-shot commercial model 65.85%, local Qwen2.5 14B 51.9%, and local Llama 3.1 8B and Gemma 2 9B about 31%; the fetched summary flags internal inconsistencies in that paper (for example its "zero-shot" prompt contains five examples) — [Meher 2026](https://arxiv.org/pdf/2603.09595)
- When the small model's training data were synthetic, the picture changed: averaged over prompting methods, GPT-3.5 used in-context scored F1 0.956 / 0.870 / 0.729 / 0.603 on SST-2 / BoolQ / NYT / Review, above RoBERTa trained on 1,000 synthetic examples (0.845 / 0.641 / 0.604 / 0.475), but below it on RTE (0.345 vs 0.574) and EMO (0.300 vs 0.404) — [Li et al., ICML 2024](https://arxiv.org/html/2407.12813v2)
- An early-2026 practitioner round-up of laptop-sized models lists Phi-3.5 Mini (3.8B, 6-10 GB RAM at 4-bit), Llama 3.2 3B (about 6 GB) and 1B (2-4 GB), Qwen 2.5 7B (about 8 GB), Gemma 2 9B (about 12 GB), Ministral 8B (about 10 GB) and SmolLM2 1.7B (about 4 GB), all runnable through Ollama; it offers no classification benchmarks — [MachineLearningMastery](https://machinelearningmastery.com/top-7-small-language-models-you-can-run-on-a-laptop/)

### Inferences
- A local zero-shot LLM is a meaningful extra baseline for three reasons specific to this project: (1) it honours the local-only constraint, so it is a real deployment alternative; (2) the classifier is trained largely on LLM-written text, so "is the distilled classifier better than simply asking a local LLM?" is a natural question for the report; (3) it needs no training data and so is immune to synthetic-to-real shift, giving a shift-free reference on the real test set.
- Expected outcome from the literature: a 3-9B local model will probably trail a well-trained classifier on real data and be orders of magnitude slower per paragraph, but it may be competitive with, or beat, a classifier trained only on synthetic text. Either result is reportable.
- Keep it cheap: run on the real test set only (a few hundred paragraphs), one fixed prompt containing the project's six confidentiality categories, temperature 0, forced "CONFIDENTIAL / NOT_CONFIDENTIAL" output; use a 4-bit quantised model via Ollama or llama.cpp on a laptop, or the free Colab GPU for a 7-9B model. To get a tunable recall, ask for a 0-100 score or read the log-probability of the positive label token, and choose the threshold on real validation data exactly as for the other models; otherwise report its single precision/recall point.
- Do not send test paragraphs from real internal documents to any hosted API, including for this baseline; that would contradict the project's premise.
- Treat it as a baseline, not as approach innovation, unless combined with the classifier (for example as one more stacked input), which is beyond a three-day modelling budget.

### Gaps
- No comparison was found on confidentiality or data-loss-prevention style classification, nor one in which the LLM was restricted to laptop-class (under 4B) models on business text.
- The list of small local models comes from a secondary early-2026 article; which small open models are best in December 2026 was not verified against primary sources.
- No timing data for local LLM inference per paragraph on student laptops was retrieved.
- The training-size ablation in Bucher and Martini compares only against a BART zero-shot baseline, so the number of real labels at which a fine-tuned model overtakes GPT-4-class zero-shot prompting is not established there.
