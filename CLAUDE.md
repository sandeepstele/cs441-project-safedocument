# SafeDocument — working rules

## Why this file exists

Sessions end. Context windows compact. Agents are replaced mid-task. Every time
that happens, the next session either reads a documented codebase and starts
working, or burns thousands of tokens re-deriving what the code already knew.
Documentation here is a **token-cost control**, not a style preference. Write it
for the agent or teammate who arrives with zero context and nine days of
deadline.

Corollary: the expensive failure is not an undocumented helper. It is a *number
in the report nobody can trace to the script that produced it*, and a *stale
figure that a later session quotes as current*. Prioritise accordingly.

## Documentation rules — document everything

**1. Every module gets a module docstring** stating, in this order:
   - what it produces (the artifact path, if it writes one) or what question it answers;
   - what it reads (input artifact paths);
   - who calls it (CLI entry point, notebook, or another module);
   - any decision baked into it that a reader would otherwise have to guess.
   This includes every `__init__.py`: one line naming what the package holds.

**2. Every function, method and class gets a docstring.** Args, Returns, Raises.
   One line is enough for an obvious helper; do not skip it. No definition ships
   bare.

**3. Comment the WHY, never the WHAT.** The code states what it does. A comment
   earns its tokens only by recording what is *not* recoverable from reading it:
   why this threshold, why this library over the obvious one, why this clause
   that looks redundant is load-bearing. Prefix these `# why:` so they are
   greppable.

**4. Every magic number is either a named constant or carries a `# why:`** giving
   its source — a citation, a measured result, or a decision ID from
   `docs/DECISIONS.md`.

**5. Every script that writes an artifact writes provenance with it.** The
   artifact or its companion manifest records: the git commit, the input paths,
   the parameters, the timestamp, and the row count. A number without provenance
   cannot go in the report.

**6. Every reported number is traceable.** When a figure reaches a report, a
   brief, or `DECISIONS.md`, it carries the script and commit that produced it.

**7. Superseded figures are struck, not left standing.** When a result is
   replaced, edit the old figure out or mark it `SUPERSEDED (<reason>, <commit>)`
   in the same change that lands the new one. A stale number that reads as
   current is the single most expensive artifact in this repo — it gets quoted,
   acted on, and then found out.

**8. Resolved questions get closed in writing.** When a measurement settles an
   open question in `docs/DECISIONS.md`, update its status in the same commit.
   "Still to decide" on a question that data already answered costs the next
   session a full re-investigation.

## Effort discipline

- Do not re-derive what is written down. Read `docs/DECISIONS.md` and
  `docs/handover/` before investigating anything.
- Verify a peer's repo claim with `git` before acting on it; snapshots go stale
  within the hour on this project.
- Say what is blocked immediately rather than working around it.

## Hard constraints — do not violate

- Hosted models may be used as ANNOTATORS, never as BASELINES on test data,
  and corpus text never goes into an agent conversation. Concretely: the
  project's own annotation pipeline (`scripts/40_label_real.py`,
  `scripts/64_label_ucsf.py`) may send real internal paragraphs to the direct
  Anthropic and Google APIs, because that is how every existing label was
  made. Test paragraphs never go to a hosted API to be *scored* — not for the
  zero-shot baseline, not for any other. And no corpus text is ever pasted
  into a Claude Code or agent prompt, including a subagent's.
  # why: ruled by the project owner 2026-12-09, unblocking the 648 unlabelled UCSF
  # paragraphs. The earlier wording ("real internal paragraphs never go into a
  # third-party or hosted API prompt") was stricter than the project's own
  # practice and would have retroactively condemned the headline test labels:
  # the Google exhibits are "Real internal" in DATA_STATEMENT.md and were
  # labelled through Claude Haiku and Gemini Flash. The distinction that
  # actually carries the privacy argument is annotation (controlled, logged,
  # disclosed in the data statement) versus scoring and ad-hoc pasting.
- The corpus contains real employees' names, emails and phone numbers. It stays
  off public repositories. Publish document IDs, paragraph offsets, labels and
  download scripts — never bulk text.
- The frozen test set and the human-human reliability CSVs are not to be read,
  re-run or regenerated. The reliability sample is unreconstructable once model
  labels have been seen.
  **"Read" has no size threshold.** It covers counting, aggregating, computing
  a correlation, and running a regex over the text — anything that puts a
  number derived from those rows in front of you or into a decision. If a
  script touches those rows for any purpose, it needs an explicit flag that
  records the fact in its manifest.
  # why: breached TWICE on 2026-12-09, by two sessions independently, three
  # hours apart, in the identical form: "this read is cheap and aggregate, so
  # the rule cannot mean this." R-26 has both. Neither session was stopped by
  # knowing the rule — each was caught by a third party. One read informed a
  # training-data decision; the other produced a PII estimate that pooling the
  # frozen slice made 20x WORSE than the permitted measurement, so the breach
  # cost accuracy rather than buying it. This clause is a clarification, not a
  # tightening: it spells out what "read" always meant, because two readers
  # inferred a threshold that was never there.
- Human-human agreement is kept rigidly separate from LLM-annotator agreement.
  Only the former supports the reliability claim.
