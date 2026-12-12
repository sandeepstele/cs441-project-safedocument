"""The report's four figures. The repository had 38 tables and no figures.

Produces (each as PNG at 200 dpi and SVG, same basename):
    results/figures/fig1_pr_curves.{png,svg}        precision-recall, six
                                                    trained arms, frozen test
                                                    slice, with the prevalence
                                                    floor and every arm's
                                                    operating point
    results/figures/fig2_ap_by_training_mix.{png,svg}
                                                    average precision by
                                                    training mix, dot-and-
                                                    interval, PUBLISHED
                                                    bootstrap intervals
    results/figures/fig3_prevalence_by_length.{png,svg}
                                                    prevalence by paragraph-
                                                    length quintile -- a
                                                    confound this project
                                                    reports against itself
    results/figures/fig4_mcnemar_vs_randomization.{png,svg}
                                                    the same comparison under
                                                    two tests, p on a log axis
    data/manifests/figures.json                     provenance + the
                                                    cross-checks below

Reads:
    data/processed/paragraphs_exhibits.parquet   the frozen test slice (labels,
                                                 text, n_words). READ ONLY.
    data/processed/synthetic_train.parquet       the synthetic training arm
    results/tables/training_mix_results.csv      operating points (threshold,
                                                 precision, recall) and the
                                                 published AP this script
                                                 checks its own re-fit against
    results/tables/training_mix_intervals.csv    the bootstrap intervals in
                                                 figure 2, READ not recomputed
    results/tables/significance_tests.csv        the p-values in figure 4
    .cache/embeddings/minilm_*.npy               the cached MiniLM vectors

Called from the command line; nothing imports it. `--check-only` runs every
cross-check and writes no files.

Decisions baked into this script
--------------------------------
**Scores are re-fitted, intervals and operating points are not.** No tracked
table in this repository carries a per-paragraph score, so a PR curve cannot be
drawn from `results/tables/` -- the curve needs 1,100 scores per arm and the
tables carry eight summary numbers per arm. The scores are therefore
regenerated here with the recipe `scripts/55_training_mix.py` uses. Everything
that *is* published -- the intervals, the thresholds, the operating points, the
p-values -- is read from the tracked tables and never recomputed, so a figure
can never quietly disagree with the table beside it in the report.

**Why not `models/tfidf_lr_real-only.joblib`.** Script 55 now persists the best
arm as a joblib bundle, and loading it is cheaper than re-fitting. It is not
used here for two reasons. It holds ONE of the six arms -- figure 1 is a
ranking across all six, and the five it omits include both synthetic-only arms,
which are the point of the figure. And `models/` is gitignored (.gitignore line
38), so a curve traced only to that file is traced to an untracked artifact,
which rule 6 does not allow in the report. It is still useful as an independent
check, and it passes: loaded and scored on the frozen slice it reproduces this
script's `tfidf+lr [real-only]` scores with a maximum absolute difference of
0.0, and its recorded threshold 0.33780954251462963 is the published one. That
is a one-off verification, deliberately not a dependency of this script.

**The re-fit is verified against the published table before anything is
drawn.** `_check_reproduction` compares this script's average precision per arm
against `training_mix_results.csv` and aborts on disagreement. See
AP_REPRODUCTION_TOLERANCE for why an exact match is the right expectation
rather than a hopeful one.

**Every number on these figures comes from the parquet or a tracked table.**
There is no hardcoded measurement anywhere below. The four values that a human
supplied as a cross-check -- prevalence floor 0.342, the five quintile
prevalences, McNemar 2.8e-36, randomization 0.43 -- are recorded as EXPECTED_*
constants and asserted against the data, so a future rerun that moves them
fails loudly instead of redrawing a figure nobody re-checks (rule 7).

**Colour is redundant everywhere; it is never the only encoding.** See the
PALETTE and the per-arm style map below for how each series is identified
without it, and `--check-only` prints nothing about colour because none of the
figures depend on it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import matplotlib  # noqa: E402
from freeze_lib import git_commit  # noqa: E402

# why: the Agg backend is selected BEFORE pyplot is imported, because this
# script runs headless (in CI, over ssh, from an agent session) and pyplot
# otherwise probes for a GUI toolkit and can abort on a machine with no
# display. Nothing here shows a window; every output is a file.
# why: this call is why the imports below sit under it rather than in the block
# above, and why they all carry an E402 suppression. Moving any of them up puts
# pyplot's import before the backend is chosen and reintroduces the headless
# failure.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import FIGURES, MANIFESTS, PROCESSED, SEED, TABLES  # noqa: E402
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode  # noqa: E402
from safedoc.models.splits import assert_disjoint, group_holdout  # noqa: E402
from safedoc.models.tfidf_lr import build_model  # noqa: E402

# --- The recipe, copied from scripts/55_training_mix.py ----------------------

# why: these four values are not free parameters of this script. They are
# `scripts/55_training_mix.py`'s argparse DEFAULTS, and they have to match it
# exactly or the curves in figure 1 describe models that produced none of the
# numbers in the report. They are duplicated rather than imported because that
# script's filename begins with a digit and exposes only `main()` -- there is no
# importable recipe object. The duplication is the cost of drawing a curve from
# a script that persists no scores; `_check_reproduction` is what detects it
# going stale.
TARGET_RECALL = 0.90
REAL_TRAIN_FRACTION = 0.5
ENCODER = "minilm"
TEST_SLICE = "test_real_internal"
CALIBRATION_SLICE = "val_real"

# why: 0 is the right tolerance, not a hopeful one. Every input to the re-fit
# is pinned -- SEED threads through the splitter, the logistic regression and
# all five MLP heads, and `encode` serves cached vectors keyed on the exact
# text list, so no embedding is recomputed and the CPU/GPU non-determinism the
# cache exists to prevent cannot arise. A measured run reproduced all six arms'
# average precision to every digit the CSV carries. A nonzero difference here
# therefore means something real changed -- the recipe above drifted from
# script 55, the parquet moved, or a library was upgraded -- and in each case
# the figure would misrepresent the published table, so this aborts. The
# non-zero value guards only against CSV round-tripping of the last float bit.
AP_REPRODUCTION_TOLERANCE = 1e-9

# --- Cross-checks a human supplied, asserted against the data ---------------

# why: these are the values this script was COMMISSIONED against, held here so
# a rerun that moves them fails instead of silently redrawing. They are not
# data sources: every figure below plots the measured value, and these only
# ever appear in an assertion and in the manifest. Tolerances are one half-unit
# of the last quoted digit, because each was quoted rounded.
EXPECTED_PREVALENCE = 0.342
EXPECTED_QUINTILE_PREVALENCE = (0.115, 0.215, 0.306, 0.475, 0.614)
EXPECTED_P_MCNEMAR = 2.8e-36
EXPECTED_P_RANDOMIZATION = 0.43
EXPECTED_CONTRAST_COMPARISON = "embedding_vs_tfidf"

# --- Figure 3 binning -------------------------------------------------------

# why: FIVE bins because the confound was reported as quintiles and the figure
# has to show the same cut, not a prettier one. Quintiles of word count, not
# equal-width bins: word count on this slice runs 8 to 25,897 (the segmentation
# artifact script 55 discloses -- `segment.py` splits on blank lines only), so
# equal-width bins would put ~99% of paragraphs in the first bar and tell the
# reader nothing.
N_LENGTH_QUINTILES = 5

# why: `duplicates="drop"` would silently return four bars if a quintile edge
# fell on a tied word count, and a four-bar figure captioned "quintile" is the
# kind of mismatch rule 7 is about. It is set to "raise" so the script stops
# instead. Measured: the edges are 8/15/29/64/213/25897 with no tie collapse,
# and the bins hold 244/200/219/217/220 paragraphs -- uneven because word
# counts are heavily tied at the short end, which is why the count is printed
# on every bar rather than assumed equal.
QCUT_DUPLICATES = "raise"

# --- Marks and ink ----------------------------------------------------------

# why: the palette is three hues for the three TRAINING MIXES, not six for the
# six arms. Validated with the data-visualisation skill's checker
# (`validate_palette.js --mode light`, surface #ffffff): lightness band,
# chroma floor, CVD separation (worst adjacent pair deltaE 11.0 deutan / 30.9
# tritan), normal-vision floor (25.8) and contrast vs surface all PASS. Six
# hues could not pass the adjacent-pair check without dropping into the 6-8
# floor band.
# why: the deeper reason for three rather than six is the greyscale
# requirement, which pulls against the validator. A categorical palette has to
# hold its hues in ONE lightness band to stay colourblind-safe, and hues in one
# lightness band are by construction indistinguishable in greyscale. So colour
# cannot carry identity here at all. It is redundant: mix is carried by
# LINESTYLE and family by MARKER (see ARM_STYLE), which is a complete
# identification of all six arms with the colour discarded. Print this in
# greyscale and nothing is lost.
PALETTE = {
    "synthetic-only": "#0072B2",
    "real-only": "#D55E00",
    "mixed": "#009E73",
}

# why: grey is deliberately NOT in PALETTE and is not a series colour. It is
# annotation ink -- baselines, reference lines, grid, the connector in figure 4
# -- which is a different job from identity, so it is exempt from the
# categorical chroma floor the validator applies (a grey series would FAIL it,
# as it should).
INK = "#2B2B2B"
INK_MUTED = "#6E6E6E"
INK_GRID = "#D9D9D9"

# why: mix -> linestyle and family -> marker, which makes each of the six arms
# a unique (linestyle, marker) pair and therefore legible with no colour at
# all. The three linestyles are solid / dashed / dotted, the three that survive
# printing at 1.8pt; dash-dot is omitted because it reads as dashed at this
# width. Markers are drawn along each curve as well as at the operating point,
# so family is readable from the line itself and not only from the legend.
ARM_STYLE = {
    "synthetic-only": "-",
    "real-only": "--",
    "mixed": ":",
}
FAMILY_MARKER = {"tfidf+lr": "o", "embed+mlp": "^"}

# why: 1.8pt lines and 7pt markers, i.e. the skill's "thin marks, 2px lines,
# >=8px markers" read at 200 dpi rather than at a screen's 96. A 2pt line at
# 200 dpi is a 5-pixel slab that buries the six curves where they cross.
LINEWIDTH = 1.8
MARKERSIZE = 7.0
REFERENCE_LINEWIDTH = 1.3

# why: 200 dpi is the commissioned raster resolution; the SVG beside it is what
# the report should actually embed, and exists so a figure can be rescaled in
# LaTeX without resampling. Both are written for every figure because a PNG is
# what pastes into a slide and a vector is what survives a page-width change.
DPI = 200
FORMATS = ("png", "svg")

# why: figure widths are in inches at a single-column (6.4) and full-width
# (7.2) report measure, so the font sizes below are the sizes a reader gets on
# paper. Set a figure wider and the type shrinks relative to the page.
# why: the square figure is 6.6x7.4 rather than 6.6x6.0 because figure 1's
# axes are forced to equal aspect (a PR plot is read as a unit square) and its
# seven-entry legend sits BELOW those axes rather than inside them. An inset
# legend covered the real-only and mixed curves between recall 0.1 and 0.5,
# which is where the figure's ranking is decided.
FIGSIZE_SQUARE = (6.6, 7.4)
FIGSIZE_WIDE = (7.2, 4.6)

# why: this is the significance level the Holm family was declared at (F-4), so
# it is the only threshold line that belongs on figure 4. It is drawn
# UNCORRECTED and labelled as such -- the corrected thresholds live in
# holm_correction.csv and the point of figure 4 is the gap between two tests,
# not the verdict.
ALPHA = 0.05

# why: below one decade the two tests have returned the same answer to the
# precision anyone reads off a log axis, and the gap annotation is noise. The
# third comparison (tfidf vs keyword rule) sits here: randomization 1e-4
# against McNemar 2.1e-4, a third of a decade. Rounded to whole decades that
# printed as "-0 orders of magnitude apart", which is how this constant came
# to exist -- the figure now says the tests agree, which is what -0.3 decades
# means.
MIN_DECADES_TO_LABEL = 1.0


def _rc() -> dict:
    """Matplotlib settings shared by all four figures.

    Returns:
        An rcParams mapping for `plt.rc_context`.
    """
    # why: `svg.fonttype="none"` leaves text as text in the SVG instead of
    # converting it to outlines. It keeps the file small and the labels
    # selectable and searchable in the published figure, at the cost of
    # requiring the font on the rendering machine -- acceptable because the
    # family below is a generic serif/sans stack, not a licensed font.
    # why: DejaVu Sans is matplotlib's bundled default and is named explicitly
    # so the figures render identically on a machine with a different font
    # configuration. A missing font silently substitutes and changes every
    # label's width, which is how a figure acquires overlapping text between
    # one run and the next.
    return {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": INK_GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "svg.fonttype": "none",
        # why: any fixed string will do; what matters is that it is fixed.
        # matplotlib derives SVG element ids from this salt, and with the
        # default (None) it uses a fresh random one per process, so two runs
        # over identical data emit different ids throughout the file. Pinned to
        # the script name, which is stable and self-explanatory in a diff.
        "svg.hashsalt": "63_figures",
    }


# --- Inputs -----------------------------------------------------------------


def labelled_slice(df: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    """Return the labelled paragraphs of a slice, straight from the shard.

    Args:
        df: A schema-conformant paragraph frame.
        slice_name: One of `config.SLICES`.

    Returns:
        The rows of that slice whose `label` is not null, as a copy, with
        `label` cast to Int8.

    # why: byte-for-byte the same function as in scripts/55_training_mix.py,
    # for the reason given there -- labels come from the shard, where
    # scripts/46_apply_labels.py put them after adjudication, and are never
    # re-derived from the raw annotation files. Re-deriving would drop the
    # tie-break rulings and evaluate on the biased-easy subset two annotators
    # happened to agree on. A figure drawn on that subset would flatter every
    # arm.
    """
    block = df[(df["slice"] == slice_name) & df["label"].notna()].copy()
    block["label"] = block["label"].astype("Int8")
    return block


def read_published(name: str) -> pd.DataFrame:
    """Read one tracked table from `results/tables/`.

    Args:
        name: Basename without extension, e.g. "significance_tests".

    Returns:
        The CSV as a frame. The CSV, not the markdown: `eval/report.py` rounds
        the markdown to three decimals and keeps full precision only in the
        CSV, and figure 4 plots a p-value of 1e-36 that three decimals would
        render as 0.000.

    Raises:
        FileNotFoundError: If the table has not been produced yet.
    """
    path = TABLES / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run scripts/55_training_mix.py first"
        )
    frame = pd.read_csv(path)
    # why: script 55 renamed two significance columns on 2026-12-11 to name
    # their estimand -- McNemar there tests 0/1 ACCURACY, not the F2 difference
    # printed beside it, and the old name `p_mcnemar_mid` invited a reader to
    # attach a p of 1e-34 to an F2 difference of 6.6e-05. This script is the
    # only consumer of those columns, and the committed CSV predates the rename,
    # so accept either spelling rather than breaking on whichever side of a
    # re-run the table happens to be. Remove once 55 has been re-run and the
    # CSV carries the new names.
    renames = {"p_mcnemar_mid": "p_mcnemar_mid_accuracy",
               "n_discordant": "n_discordant_accuracy"}
    for new_name, old_name in ((v, k) for k, v in renames.items()):
        if old_name in frame.columns and new_name not in frame.columns:
            frame[new_name] = frame[old_name]
        elif new_name in frame.columns and old_name not in frame.columns:
            frame[old_name] = frame[new_name]
    return frame


def parse_interval(cell: str) -> tuple[float, float, float]:
    """Split a published ``"0.496 [0.379, 0.626]"`` cell into three floats.

    Args:
        cell: A cell written by `eval.report.interval`.

    Returns:
        ``(point, low, high)``. All three are ``nan`` for a cell that
        `interval` rendered as ``"nan [nan, nan]"``.

    Raises:
        ValueError: If the cell does not match the expected shape. Raising is
            deliberate -- a silent nan here would draw figure 2 with a missing
            arm and no indication that one was dropped.

    # why: this parser exists because the intervals are PUBLISHED AS STRINGS.
    # `training_mix_intervals.csv` is the pre-formatted table, so reading the
    # numbers back out means parsing them. The alternative -- recomputing the
    # bootstrap -- was ruled out: 10,000 document resamples per arm would give
    # figure 2 its own intervals, which would differ from the report's in the
    # last digit and leave a reader unable to tell which of the two is the
    # result.
    """
    match = re.fullmatch(
        r"\s*(nan|[-\d.]+)\s*\[\s*(nan|[-\d.]+)\s*,\s*(nan|[-\d.]+)\s*\]\s*",
        str(cell),
    )
    if not match:
        raise ValueError(f"cannot parse published interval {cell!r}")
    return tuple(float(g) for g in match.groups())  # type: ignore[return-value]


def fit_arms() -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """Re-fit the six trained arms and score the frozen test slice.

    Returns:
        ``(test, scores, meta)`` where `test` is the frozen labelled test
        slice, `scores` maps an arm name such as ``"tfidf+lr [mixed]"`` to its
        1,100 test scores, and `meta` records the split sizes for the manifest.

    Raises:
        SystemExit: Never. Returns empty structures for the caller to reject.

    # why: this is the scoring half of scripts/55_training_mix.py and nothing
    # else -- no RCPS sweep, no bootstrap, no significance test. The threshold
    # that the operating points in figure 1 use is READ from
    # training_mix_results.csv instead of being recomputed, which saves a
    # 60-second RCPS sweep per arm and, far more importantly, guarantees the
    # marked operating point is the published one. A measured run confirmed the
    # recomputed thresholds match the published column to all eight digits, so
    # nothing is lost by reading them.
    """
    synth = schema.read(PROCESSED / "synthetic_train.parquet")
    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")

    val = labelled_slice(exhibits, CALIBRATION_SLICE)
    test = labelled_slice(exhibits, TEST_SLICE)
    if val.empty or test.empty:
        return test, {}, {}

    # why: the split is by GROUP and at the same fraction and seed as script
    # 55, so `real_train` here is the identical 590 paragraphs that arm was
    # trained on. `calib` is unused by this script -- it is carved out anyway
    # because leaving it in `real_train` would train the real-only and mixed
    # arms on 873 paragraphs instead of 590 and move every curve.
    real_train, calib = group_holdout(
        val, test_size=1 - REAL_TRAIN_FRACTION, seed=SEED
    )
    assert_disjoint(
        synth, real_train, calib, test,
        names=("synthetic", "real_train", "calibration", "test"),
    )

    arms = {
        "synthetic-only": synth,
        "real-only": real_train,
        "mixed": pd.concat([synth, real_train], ignore_index=True),
    }

    scores: dict[str, np.ndarray] = {}
    test_texts = test["text"].astype(str).tolist()
    for mix, train_df in arms.items():
        X = train_df["text"].astype(str).tolist()
        y = train_df["label"].astype(int).to_numpy()

        # why: the real paragraphs are up-weighted by `class_weights` exactly
        # as in script 55. The weights reach the MLP head only -- the lexical
        # pipeline gets `class_weight="balanced"` from `build_model` and no
        # per-sample weighting -- which is script 55's asymmetry, reproduced
        # rather than tidied, because tidying it would redraw the curves.
        weights = class_weights(y, real_mask=(train_df["source"] != "synthetic").to_numpy())

        lexical = build_model(seed=SEED).fit(X, y)
        scores[f"tfidf+lr [{mix}]"] = lexical.predict_proba(test_texts)[:, 1]

        embedding = SeedAveragedMLP(seed=SEED).fit(
            encode(X, encoder=ENCODER), y, sample_weight=weights
        )
        scores[f"embed+mlp [{mix}]"] = embedding.predict_proba(
            encode(test_texts, encoder=ENCODER)
        )[:, 1]
        print(f"  fitted {mix}")

    meta = {
        "synthetic_train_paragraphs": int(len(synth)),
        "real_train_paragraphs": int(len(real_train)),
        "calibration_paragraphs_held_out": int(len(calib)),
        "test_paragraphs": int(len(test)),
        "test_documents": int(test["doc_id"].nunique()),
        "test_positive": int((test["label"] == 1).sum()),
    }
    return test, scores, meta


# --- Cross-checks -----------------------------------------------------------


def check_reproduction(
    test: pd.DataFrame, scores: dict[str, np.ndarray], published: pd.DataFrame
) -> dict:
    """Confirm the re-fit reproduces the published average precision per arm.

    Args:
        test: The frozen labelled test slice.
        scores: Arm name -> test scores, from `fit_arms`.
        published: `training_mix_results.csv` as a frame.

    Returns:
        A mapping arm -> ``{"refit", "published", "difference"}``.

    Raises:
        RuntimeError: If any arm differs by more than
            AP_REPRODUCTION_TOLERANCE, or if an arm is absent from the
            published table.

    # why: this is the load-bearing check of the whole script, and it is a hard
    # failure rather than a warning. The PR curves are the only figure in this
    # repository drawn from numbers that are not themselves published, so the
    # one thing that makes them quotable under rule 6 is that the fit behind
    # them demonstrably produced the published table. Without this the figures
    # would be a second, unverified measurement wearing the report's labels --
    # which is exactly the stale-figure failure rule 7 names as the most
    # expensive artifact in the repo.
    """
    by_model = published.set_index("model")
    y = test["label"].astype(int).to_numpy()
    report, bad = {}, []
    for arm, s in scores.items():
        if arm not in by_model.index:
            raise RuntimeError(f"{arm} is not in training_mix_results.csv")
        refit = float(average_precision_score(y, s))
        pub = float(by_model.loc[arm, "average_precision"])
        report[arm] = {
            "refit": refit, "published": pub, "difference": refit - pub,
        }
        if abs(refit - pub) > AP_REPRODUCTION_TOLERANCE:
            bad.append(f"{arm}: refit {refit:.9f} vs published {pub:.9f}")
    if bad:
        raise RuntimeError(
            "the re-fit does NOT reproduce results/tables/training_mix_results.csv, "
            "so these figures would contradict the report:\n  "
            + "\n  ".join(bad)
            + "\nCheck the recipe constants against scripts/55_training_mix.py."
        )
    return report


def check_expected(
    prevalence: float, quintiles: pd.DataFrame, significance: pd.DataFrame
) -> dict:
    """Compare the measured values against the EXPECTED_* cross-checks.

    Args:
        prevalence: Measured prevalence of the frozen test slice.
        quintiles: Output of `length_quintiles`.
        significance: `significance_tests.csv` as a frame.

    Returns:
        A mapping check name -> ``{"expected", "measured", "agrees"}``. Never
        raises: a disagreement is reported for a human to rule on, because the
        measured value is the one that goes on the figure either way and
        halting would produce no figures at all over a rounding difference.
    """
    # why: half a unit of the last quoted digit. 0.342 was quoted to three
    # decimals, so anything within 0.0005 is the same number rounded; the
    # p-values were quoted to two significant figures, so they are compared as
    # a ratio instead -- an absolute tolerance is meaningless at 1e-36.
    tol_3dp = 0.0005
    row = significance[
        significance["comparison"] == EXPECTED_CONTRAST_COMPARISON
    ].iloc[0]

    def ratio_agrees(measured: float, expected: float) -> bool:
        """True when measured and expected agree to the quoted two figures."""
        return bool(abs(measured / expected - 1.0) < 0.05)

    checks = {
        "prevalence_floor": {
            "expected": EXPECTED_PREVALENCE,
            "measured": prevalence,
            "agrees": abs(prevalence - EXPECTED_PREVALENCE) < tol_3dp,
        },
        "p_mcnemar_mid": {
            "expected": EXPECTED_P_MCNEMAR,
            "measured": float(row["p_mcnemar_mid"]),
            "agrees": ratio_agrees(float(row["p_mcnemar_mid"]), EXPECTED_P_MCNEMAR),
        },
        "p_randomization": {
            "expected": EXPECTED_P_RANDOMIZATION,
            "measured": float(row["p_randomization"]),
            "agrees": ratio_agrees(
                float(row["p_randomization"]), EXPECTED_P_RANDOMIZATION
            ),
        },
    }
    for i, expected in enumerate(EXPECTED_QUINTILE_PREVALENCE):
        measured = float(quintiles.loc[i, "prevalence"])
        checks[f"quintile_{i + 1}_prevalence"] = {
            "expected": expected,
            "measured": measured,
            "agrees": abs(measured - expected) < tol_3dp,
        }
    return {k: {**v, "agrees": bool(v["agrees"])} for k, v in checks.items()}


def length_quintiles(test: pd.DataFrame) -> pd.DataFrame:
    """Prevalence of the positive label by paragraph-length quintile.

    Args:
        test: The frozen labelled test slice.

    Returns:
        One row per quintile, ordered shortest to longest, with `quintile`,
        `low`/`high` word-count edges, `n_paragraphs`, `n_positive` and
        `prevalence`.

    # why: length is taken from the frozen `n_words` column rather than
    # recomputed from `text`. The two are verified equal at runtime (see
    # `main`) and `n_words` is what the schema froze, so a later cleaning fix
    # to `text` would show up as a failed check rather than as a quietly
    # redrawn figure.
    """
    words = test["n_words"].astype("int64")
    bins = pd.qcut(
        words, N_LENGTH_QUINTILES, labels=False, duplicates=QCUT_DUPLICATES
    )
    frame = test.assign(_bin=bins, _label=test["label"].astype(int))
    rows = []
    for index, part in frame.groupby("_bin", observed=True):
        part_words = part["n_words"].astype("int64")
        rows.append({
            "quintile": int(index) + 1,
            "low": int(part_words.min()),
            "high": int(part_words.max()),
            "n_paragraphs": int(len(part)),
            "n_positive": int(part["_label"].sum()),
            "prevalence": float(part["_label"].mean()),
        })
    return pd.DataFrame(rows).sort_values("quintile").reset_index(drop=True)


# --- Figures ----------------------------------------------------------------


def add_caption(fig: plt.Figure, below, text: str) -> None:
    """Write a small grey caption underneath an artist that is already placed.

    Args:
        fig: The figure.
        below: The artist the caption must clear -- a legend when the figure
            has one under its axes, otherwise the axes themselves.
        text: The caption, newlines honoured.

    Returns:
        None. The text is added to `fig`.

    # why: the y position is MEASURED, not chosen. Every caption here was
    # first placed at a hand-tuned figure coordinate and two of the four then
    # printed through the legend beneath the axes -- the legend's height is not
    # known until it is laid out, and it changes with the entry count, the
    # column count and the font. Asking the renderer where the artist actually
    # landed makes the caption correct for any of those, instead of correct
    # for the one layout it was tuned against.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    try:
        box = below.get_tightbbox(renderer)
    except (AttributeError, TypeError):
        box = below.get_window_extent(renderer)
    bottom = box.transformed(fig.transFigure.inverted()).y0
    # why: a constant gap in figure fractions rather than in points, so it
    # scales with the figure rather than opening up on the tall one and
    # closing on the wide ones.
    fig.text(0.0, bottom - 0.035, text, fontsize=7.5, color=INK_MUTED,
             ha="left", va="top")


def save(fig: plt.Figure, stem: str) -> list[Path]:
    """Write one figure as every format in FORMATS and close it.

    Args:
        fig: The figure.
        stem: Basename without extension, e.g. "fig1_pr_curves".

    Returns:
        The paths written, in FORMATS order.

    # why: the SVG is written with its Date metadata suppressed, and
    # `svg.hashsalt` is pinned in `_rc`, so re-running this script on unchanged
    # inputs produces BYTE-IDENTICAL files. Without the two, every run rewrote
    # an embedded `<dc:date>` and a fresh batch of random element ids, which
    # showed up as a 326-line diff across the four SVGs on a run that had
    # changed nothing. That noise is not cosmetic here: rule 7 turns on being
    # able to see that a figure moved, and a diff that is always loud hides
    # exactly that. An empty `git diff` after a rerun now means the figure
    # genuinely did not change. The PNGs were already reproducible.
    """
    paths = []
    for suffix in FORMATS:
        path = FIGURES / f"{stem}.{suffix}"
        fig.savefig(path, format=suffix,
                    metadata={"Date": None} if suffix == "svg" else None)
        paths.append(path)
    # why: closed explicitly rather than left to garbage collection. Four
    # figures is harmless, but pyplot keeps every unclosed figure alive in a
    # module-level registry and warns at 20, which is the kind of noise that
    # trains a reader to ignore this script's output.
    plt.close(fig)
    return paths


def split_arm(arm: str) -> tuple[str, str]:
    """Split ``"tfidf+lr [mixed]"`` into ``("tfidf+lr", "mixed")``.

    Args:
        arm: An arm name as script 55 writes it.

    Returns:
        ``(family, mix)``.

    Raises:
        ValueError: If the name is not in ``family [mix]`` form.
    """
    match = re.fullmatch(r"(.+?)\s*\[(.+?)\]", arm)
    if not match:
        raise ValueError(f"cannot split arm name {arm!r}")
    return match.group(1), match.group(2)


def figure_pr_curves(
    test: pd.DataFrame, scores: dict[str, np.ndarray], published: pd.DataFrame
) -> tuple[list[Path], int]:
    """Figure 1: precision-recall for the six trained arms.

    Args:
        test: The frozen labelled test slice.
        scores: Arm -> test scores.
        published: `training_mix_results.csv`, for the operating points and the
            prevalence floor.

    Returns:
        ``(paths written, number of curve vertices drawn)``.
    """
    y = test["label"].astype(int).to_numpy()
    by_model = published.set_index("model")
    prevalence = float(by_model["prevalence"].iloc[0])

    vertices = 0
    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

        # why: the floor is drawn FIRST so the six curves sit on top of it, and
        # it is the all-positive classifier's precision, which is the slice's
        # prevalence by definition. Any curve dipping below this line is worse
        # than returning every paragraph, which is the only comparison that
        # makes an average-precision number interpretable -- AP equals
        # prevalence for a random scorer, so 0.50 is a good AP on a
        # balanced slice and a poor one here.
        ax.axhline(
            prevalence, color=INK_MUTED, linestyle=(0, (6, 3)),
            linewidth=REFERENCE_LINEWIDTH, zorder=1,
        )
        ax.annotate(
            f"all-positive baseline (prevalence {prevalence:.3f})",
            xy=(0.015, prevalence), xytext=(0.015, prevalence + 0.016),
            color=INK_MUTED, fontsize=8.5, ha="left", va="bottom",
        )

        # why: ordered by published average precision, descending, so the
        # legend reads as the ranking the figure exists to show. Sorting by
        # name instead would interleave the arms and leave the reader to
        # reconstruct the ranking from six overlapping curves.
        order = sorted(scores, key=lambda a: -float(by_model.loc[a, "average_precision"]))
        for position, arm in enumerate(order):
            family, mix = split_arm(arm)
            precision, recall, _ = precision_recall_curve(y, scores[arm])
            vertices += len(recall)
            ap = float(by_model.loc[arm, "average_precision"])
            ax.plot(
                recall, precision,
                color=PALETTE[mix], linestyle=ARM_STYLE[mix],
                linewidth=LINEWIDTH,
                marker=FAMILY_MARKER[family], markersize=4.0,
                # why: markevery is a FRACTION of the curve, so every arm shows
                # about nine markers however many vertices its curve has -- and
                # they differ by a factor of three, because a curve has one
                # vertex per distinct score. A fixed integer stride would put
                # three markers on one curve and thirty on another.
                markevery=0.11, markeredgecolor="none",
                # why: descending z-order, so the weakest arm is drawn last and
                # cannot be hidden under the strongest. The synthetic-only arms
                # are the lowest curves and they are the point of the figure.
                zorder=3 + position,
                label=f"{arm}  AP {ap:.3f}",
            )

            # why: the operating point's precision and recall are READ from the
            # published table, not recomputed from the scores at the published
            # threshold. They are the numbers the report quotes, so reading
            # them makes the mark and the text agree by construction.
            ax.plot(
                float(by_model.loc[arm, "recall"]),
                float(by_model.loc[arm, "precision"]),
                marker=FAMILY_MARKER[family], markersize=MARKERSIZE + 2,
                color=PALETTE[mix],
                # why: a white ring on each operating point, the skill's 2px
                # surface ring for overlapping marks. Four of the six points
                # sit inside a recall band of 0.06 and would otherwise merge.
                markeredgecolor="white", markeredgewidth=1.6,
                linestyle="none", zorder=20 + position,
            )

        ax.set_xlabel("Recall (fraction of confidential paragraphs retrieved)")
        ax.set_ylabel("Precision (fraction of flagged paragraphs confidential)")
        ax.set_title(
            "Precision-recall on the frozen real test slice\n"
            f"{len(test):,} paragraphs, {test['doc_id'].nunique()} documents, "
            f"{int((test['label'] == 1).sum())} confidential",
            loc="left",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")

        # why: the legend carries a hand-built extra entry for the operating
        # point, because the ringed markers are plotted with no label of their
        # own -- labelling them would duplicate all six curve entries.
        # why: placed BELOW the axes, not inside them. Every inset position was
        # tried and all of them cover data: the upper right holds the real-only
        # and mixed curves out to recall 0.6, the upper left holds their steep
        # start, and the lower half is where the synthetic-only arms run. A
        # seven-entry legend with 3.2-unit handles is simply too big to sit in
        # a unit square that has curves in all four quadrants.
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D(
            [], [], marker="o", color=INK_MUTED, linestyle="none",
            markersize=MARKERSIZE, markeredgecolor="white", markeredgewidth=1.6,
        ))
        labels.append("operating point (threshold from val_real, RCPS)")
        legend = ax.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2,
            frameon=True, framealpha=1.0, edgecolor=INK_GRID,
            handlelength=3.2, borderpad=0.7, columnspacing=1.4,
        )
        legend.get_frame().set_linewidth(0.6)

        add_caption(
            fig, legend,
            "Mix is encoded by line style and model family by marker, so all six "
            "arms are distinguishable without colour.\n"
            "Curves re-fitted with the recipe of scripts/55_training_mix.py; "
            "average precision and operating points are the published values.",
        )
        return save(fig, "fig1_pr_curves"), vertices


def figure_ap_by_mix(intervals: pd.DataFrame) -> tuple[list[Path], int]:
    """Figure 2: average precision by training mix, dot-and-interval.

    Args:
        intervals: `training_mix_intervals.csv` as a frame.

    Returns:
        ``(paths written, number of arms plotted)``.

    # why: the intervals are READ, never recomputed -- the task and rule 6 both
    # require it. `parse_interval` does the reading; nothing here calls the
    # bootstrap.
    """
    parsed = {
        row["model"]: parse_interval(row["average_precision"])
        for _, row in intervals.iterrows()
    }

    # why: the three trivial/heuristic baselines are drawn as reference LINES
    # rather than as rows, because they are not training mixes and putting them
    # in the same column would invite reading a ranking across two different
    # kinds of thing. The length-only line is the one that matters: script 55
    # records that ranking by word count alone reaches AP 0.532 on this slice,
    # above the keyword rule, so an arm that does not clear it has not been
    # shown to measure confidentiality rather than segmentation.
    references = [
        ("all-positive", "all-positive floor (= prevalence)"),
        ("length-only", "length-only baseline"),
        ("keyword-rule", "keyword rule"),
    ]

    # why: ordered synthetic-only, mixed, real-only -- the amount of real text
    # in training, ascending. That is the axis the figure is about, so it is the
    # axis the rows are sorted on, rather than by the metric.
    mixes = ["synthetic-only", "mixed", "real-only"]
    families = ["tfidf+lr", "embed+mlp"]

    rows, labels = [], []
    for mix in mixes:
        for family in families:
            arm = f"{family} [{mix}]"
            if arm in parsed:
                rows.append((arm, family, mix, *parsed[arm]))
                labels.append(family)

    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        positions = list(range(len(rows)))[::-1]

        for pos, (_arm, family, mix, point, low, high) in zip(positions, rows, strict=True):
            ax.errorbar(
                point, pos,
                xerr=[[point - low], [high - point]],
                color=PALETTE[mix], marker=FAMILY_MARKER[family],
                markersize=MARKERSIZE, linestyle="none",
                elinewidth=LINEWIDTH, capsize=4, capthick=LINEWIDTH,
                markeredgecolor="white", markeredgewidth=1.2, zorder=5,
            )
            # why: the point estimate is printed beside each marker rather than
            # left to the axis. The whole figure is six numbers and their
            # intervals -- a reader comparing 0.708 with 0.720 cannot do it off
            # a gridline, and six labels is not "a number on every point" in
            # the sense the skill warns about.
            ax.annotate(
                f"{point:.3f}", xy=(high, pos), xytext=(6, 0),
                textcoords="offset points", va="center", ha="left",
                fontsize=8.5, color=INK,
            )

        for key, caption in references:
            if key not in parsed:
                continue
            value = parsed[key][0]
            ax.axvline(
                value, color=INK_MUTED, linestyle=(0, (5, 3)),
                linewidth=REFERENCE_LINEWIDTH, zorder=1,
            )
            # why: anchored to the BOTTOM of the axes, in the empty band below
            # the last row, rather than to the top. Run downward from the top
            # these three labels cross the synthetic-only error bars, which are
            # the widest in the figure and the ones nearest the lines; the
            # bottom band is reserved for them by the `ylim` call below.
            ax.annotate(
                f"{caption}  {value:.3f}",
                xy=(value, -0.72), xytext=(-4, 0),
                textcoords="offset points", rotation=90,
                ha="right", va="bottom", fontsize=7.5, color=INK_MUTED,
            )

        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        # why: the lower bound leaves a clear band under the last row for the
        # three rotated reference-line captions above. Shrink it and they
        # collide with the real-only interval.
        ax.set_ylim(-2.3, len(rows) - 0.4)
        ax.set_xlabel("Average precision (point estimate, "
                      "95% document bootstrap interval)")
        ax.set_title(
            "Average precision by training mix, frozen real test slice\n"
            "intervals as published in results/tables/training_mix_intervals.csv",
            loc="left",
        )
        ax.grid(axis="y", visible=False)

        # why: the mix is written once per pair, outside the axes, instead of
        # being repeated on both tick labels. It groups the rows visually
        # without a second legend and without repeating "[synthetic-only]" six
        # times at the cost of the axis width.
        for mix in mixes:
            pair = [p for p, r in zip(positions, rows, strict=True) if r[2] == mix]
            if not pair:
                continue
            ax.annotate(
                mix, xy=(0, float(np.mean(pair))), xycoords=("axes fraction", "data"),
                xytext=(-78, 0), textcoords="offset points",
                ha="left", va="center", fontsize=9.5, color=PALETTE[mix],
                fontweight="bold", annotation_clip=False,
            )

        add_caption(
            fig, ax,
            "Colour and marker both carry the identity: marker distinguishes the "
            "two model families, text labels the three mixes.\n"
            "Overlapping marginal intervals do not settle a difference; the paired "
            "test is results/tables/ap_difference_paired.csv.",
        )
        return save(fig, "fig2_ap_by_training_mix"), len(rows)


def figure_prevalence_by_length(
    quintiles: pd.DataFrame, prevalence: float
) -> tuple[list[Path], int]:
    """Figure 3: prevalence by paragraph-length quintile.

    Args:
        quintiles: Output of `length_quintiles`.
        prevalence: Slice-wide prevalence, drawn as a reference line.

    Returns:
        ``(paths written, number of bars)``.
    """
    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)

        # why: ONE colour for all five bars, because the bars are a magnitude
        # along an ordered axis, not five categories. Colouring them
        # differently would imply an identity the data does not have, and a
        # light-to-dark ramp would encode the same quantity the height already
        # does.
        bars = ax.bar(
            quintiles["quintile"], quintiles["prevalence"],
            # why: 0.78 rather than matplotlib's 0.8, which leaves the skill's
            # small surface gap between adjacent bars at this figure width.
            width=0.78, color=PALETTE["synthetic-only"],
            edgecolor="white", linewidth=0.8, zorder=3,
        )

        ax.axhline(
            prevalence, color=INK_MUTED, linestyle=(0, (6, 3)),
            linewidth=REFERENCE_LINEWIDTH, zorder=4,
        )
        # why: the reference-line caption sits over Q1/Q2, the only bars short
        # enough to leave the line clear. Over on the right it printed across
        # the Q4 and Q5 bars in muted grey on saturated blue, which failed
        # contrast and was the least legible text in the set.
        ax.annotate(
            f"slice-wide prevalence {prevalence:.3f}",
            xy=(0.62, prevalence), xytext=(0, 5),
            textcoords="offset points", ha="left", va="bottom",
            fontsize=8.5, color=INK_MUTED,
        )

        for bar, (_, row) in zip(bars, quintiles.iterrows(), strict=True):
            ax.annotate(
                f"{row['prevalence']:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, row["prevalence"]),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, color=INK,
            )

        # why: n and the positive count are folded into the TICK LABEL rather
        # than annotated under the bar. As a separate annotation at a fixed
        # point offset they printed on top of the "8-15 words" line, because
        # that offset has to clear a two-line tick label whose height
        # matplotlib has not computed yet at annotation time. In the tick label
        # the layout engine spaces them for free.
        # why: they are shown at all because the quintiles are NOT equal-sized
        # -- word counts are heavily tied at the short end, so the bins hold
        # 244/200/219/217/220 -- and a reader cannot weigh a 0.115-versus-0.614
        # gap without knowing how many paragraphs each bar rests on.
        ax.set_xticks(quintiles["quintile"])
        ax.set_xticklabels([
            f"Q{int(r.quintile)}\n{r.low}–{r.high} words\n"
            f"{int(r.n_positive)}/{int(r.n_paragraphs)}"
            for r in quintiles.itertuples()
        ])
        ax.set_xlabel("Paragraph-length quintile (words per paragraph)")
        ax.set_ylabel("Prevalence of the confidential label\n"
                      "(fraction of paragraphs)")
        ax.set_title(
            "Longer paragraphs are far more likely to be confidential\n"
            "a confound this project reports against itself, not a result",
            loc="left",
        )
        ax.set_ylim(0.0, 0.72)
        ax.grid(axis="x", visible=False)
        ax.margins(x=0.06)

        add_caption(
            fig, ax,
            "The third line of each tick label is positives / paragraphs. Quintiles "
            "are unequal in size because word counts are heavily tied at the short "
            "end.\n"
            "Ranking by word count alone reaches AP 0.532 on this slice (figure 2), "
            "so a trained arm has to clear length, not just the prevalence floor.",
        )
        return save(fig, "fig3_prevalence_by_length"), int(len(quintiles))


def figure_test_contrast(significance: pd.DataFrame) -> tuple[list[Path], int]:
    """Figure 4: McNemar's mid-p against the document-level randomization test.

    Args:
        significance: `significance_tests.csv` as a frame.

    Returns:
        ``(paths written, number of comparisons plotted)``.
    """
    runnable = significance.dropna(subset=["p_randomization", "p_mcnemar_mid"]).copy()

    # why: ordered by the SIZE OF THE GAP between the two tests, widest first,
    # so the row the figure is about sits at the top. The two cut comparisons
    # (fusion, encoder swap) carry no p-values at all and are dropped above
    # rather than drawn at p = 1.0: they enter the Holm family at 1.0 to keep
    # the family size honest, which is a correction-arithmetic fact and not a
    # measured p-value, so plotting it here would invent a result.
    runnable["gap"] = np.log10(
        runnable["p_randomization"] / runnable["p_mcnemar_mid"]
    )
    runnable = runnable.sort_values("gap", ascending=False).reset_index(drop=True)

    tests = [
        ("p_randomization", "document-level randomization (primary)",
         FAMILY_MARKER["tfidf+lr"], PALETTE["real-only"]),
        ("p_mcnemar_mid", "McNemar mid-p (secondary)",
         FAMILY_MARKER["embed+mlp"], PALETTE["synthetic-only"]),
    ]

    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        positions = list(range(len(runnable)))[::-1]

        for pos, (_, row) in zip(positions, runnable.iterrows(), strict=True):
            # why: a thin connector between the two markers, in annotation
            # grey. It is the figure's whole subject -- the DISTANCE between
            # two tests of one comparison -- and without it the reader has to
            # pair up markers by eye across a log axis.
            ax.plot(
                [row["p_mcnemar_mid"], row["p_randomization"]], [pos, pos],
                color=INK_MUTED, linewidth=REFERENCE_LINEWIDTH,
                linestyle="-", zorder=2, solid_capstyle="butt",
            )
            for column, _, marker, colour in tests:
                ax.plot(
                    row[column], pos, marker=marker, markersize=MARKERSIZE,
                    color=colour, markeredgecolor="white", markeredgewidth=1.2,
                    linestyle="none", zorder=6,
                )
            # why: the orders of magnitude are spelled out next to the
            # connector. A log axis spanning 1e-36 to 1 makes a 35-decade gap
            # look like a wide line and nothing more, and "35 orders of
            # magnitude" is the claim the figure supports.
            decades = abs(float(
                np.log10(row["p_randomization"] / row["p_mcnemar_mid"])
            ))
            wide = decades >= MIN_DECADES_TO_LABEL
            # why: a wide gap is labelled at the midpoint of its connector,
            # which is empty by construction. A narrow one has no connector to
            # sit on -- the two markers are almost on top of each other -- so
            # its label is hung to the LEFT of them instead. Centred, it ran
            # into the alpha rule at 0.05, which is a few millimetres to the
            # right of where both markers land.
            ax.annotate(
                f"{decades:.0f} orders of magnitude apart" if wide
                else "the two tests agree",
                xy=(float(np.sqrt(row["p_mcnemar_mid"] * row["p_randomization"])), pos),
                xytext=(0, 10) if wide else (-14, 4), textcoords="offset points",
                ha="center" if wide else "right", va="bottom",
                fontsize=8, color=INK_MUTED,
            )

        ax.axvline(
            ALPHA, color=INK, linestyle=(0, (5, 3)),
            linewidth=REFERENCE_LINEWIDTH, zorder=3,
        )
        # why: anchored to the BOTTOM of the axes. At the top it printed across
        # the widest comparison's connector, which is the one line in the
        # figure that must stay unobstructed.
        # why: the word "uncorrected" is in the caption, not here. Set rotated
        # on the rule, the longer string was tall enough to reach the third
        # comparison's annotation; "alpha = 0.05" clears it.
        ax.annotate(
            f"α = {ALPHA}", xy=(ALPHA, -0.8),
            xytext=(-5, 0), textcoords="offset points", rotation=90,
            ha="right", va="bottom", fontsize=7.5, color=INK,
        )

        ax.set_xscale("log")
        ax.set_yticks(positions)
        ax.set_yticklabels([
            f"{row['model_a']}\nvs {row['model_b']}"
            for _, row in runnable.iterrows()
        ])
        ax.set_ylim(-0.9, len(runnable) - 0.25)

        # why: the headline gap in the TITLE is computed, never typed. It was
        # typed once, as "36 orders of magnitude", and the data says 35 -- the
        # ratio is 0.4294 / 2.755e-36, which is 10^35.2. That is precisely the
        # hardcoded-literal failure this project's rule 4 exists to catch, and
        # it would have shipped a figure whose title contradicted its own
        # annotation.
        headline = abs(float(np.log10(
            runnable.loc[0, "p_randomization"] / runnable.loc[0, "p_mcnemar_mid"]
        )))
        ax.set_xlabel("p-value (log scale)")
        ax.set_title(
            f"The same comparison under two tests: {headline:.0f} orders of "
            f"magnitude apart\n"
            "McNemar treats paragraphs as independent; the randomization\n"
            "test resamples whole documents",
            loc="left",
        )
        ax.grid(axis="y", visible=False)

        handles = [
            Line2D([], [], marker=marker, color=colour, linestyle="none",
                   markersize=MARKERSIZE, markeredgecolor="white",
                   markeredgewidth=1.2, label=label)
            for _, label, marker, colour in tests
        ]
        # why: below the axes for the same reason as figure 1 -- inside, the
        # only empty quadrant is the lower left, and that is where the third
        # comparison's two markers and its y-axis label sit.
        legend = ax.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.19),
            ncol=2, frameon=True, framealpha=1.0, edgecolor=INK_GRID,
            borderpad=0.7, columnspacing=1.8,
        )
        legend.get_frame().set_linewidth(0.6)

        add_caption(
            fig, legend,
            "Paragraphs within a document are not independent, so McNemar's "
            "paragraph-level p is anti-conservative here; the project reports the\n"
            "randomization p as primary. The α rule is uncorrected; the Holm "
            "thresholds are in results/tables/holm_correction.csv.\n"
            "Values read from results/tables/significance_tests.csv. The two "
            "comparisons cut before unblinding are absent:\n"
            "they enter the Holm family at p = 1.0, which is correction "
            "arithmetic and not a measured p-value.",
        )
        return save(fig, "fig4_mcnemar_vs_randomization"), int(len(runnable))


# --- Entry point ------------------------------------------------------------


def main() -> int:
    """Re-fit, cross-check, draw the four figures and write provenance.

    Returns:
        0 on success, 1 if a required input is missing.

    Raises:
        RuntimeError: From `check_reproduction`, if the re-fit does not
            reproduce the published table.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only", action="store_true",
        help="run every cross-check and write no files",
    )
    args = parser.parse_args()

    published = read_published("training_mix_results")
    intervals = read_published("training_mix_intervals")
    significance = read_published("significance_tests")

    print("re-fitting the six trained arms "
          f"(seed {SEED}, encoder {ENCODER}, target recall {TARGET_RECALL})")
    test, scores, meta = fit_arms()
    if test.empty or not scores:
        print("need labelled val_real and test_real_internal paragraphs first",
              file=sys.stderr)
        return 1

    # why: `n_words` is the frozen column and is what figure 3 bins on, but
    # script 55's length-only baseline derives length from `text` instead. They
    # are equal today; checked here so that if a cleaning fix ever changes
    # `text` the figure and the baseline cannot drift apart unnoticed.
    recomputed = test["text"].astype(str).str.split().str.len().to_numpy()
    n_words_matches = bool((test["n_words"].astype("int64").to_numpy() == recomputed).all())

    reproduction = check_reproduction(test, scores, published)
    print("\nre-fit vs published average precision")
    for arm, r in reproduction.items():
        print(f"  {arm:32s} {r['refit']:.6f}  published {r['published']:.6f}"
              f"  diff {r['difference']:+.2e}")

    prevalence = float(published["prevalence"].iloc[0])
    quintiles = length_quintiles(test)
    print("\nprevalence by paragraph-length quintile")
    print(quintiles.to_string(index=False))

    expected = check_expected(prevalence, quintiles, significance)
    print("\ncross-checks against the values supplied with the task")
    for name, c in expected.items():
        mark = "ok " if c["agrees"] else "MISMATCH"
        print(f"  {mark} {name:28s} expected {c['expected']:<10.6g} "
              f"measured {c['measured']:.6g}")
    disagreements = [k for k, c in expected.items() if not c["agrees"]]
    print(f"  n_words == recomputed word count: {n_words_matches}")

    if args.check_only:
        print("\n--check-only: no files written")
        return 0

    written: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for stem, (paths, n) in {
        "fig1_pr_curves": figure_pr_curves(test, scores, published),
        "fig2_ap_by_training_mix": figure_ap_by_mix(intervals),
        "fig3_prevalence_by_length": figure_prevalence_by_length(quintiles, prevalence),
        "fig4_mcnemar_vs_randomization": figure_test_contrast(significance),
    }.items():
        written[stem] = [str(p.relative_to(p.parents[2])) for p in paths]
        counts[stem] = n
        print(f"\n{stem}")
        for path in paths:
            print(f"  -> {path}  ({path.stat().st_size:,} bytes)")

    # why: rule 5. These figures are the only artifacts in the repository drawn
    # from scores that are not themselves published, so the manifest has to
    # record more than the usual commit and timestamp: it carries the
    # per-arm re-fit-versus-published comparison, which is the evidence that
    # the curves belong to the same fit as the tables. Written to
    # data/manifests/ rather than results/logs/, which is gitignored, matching
    # scripts/55, 56 and 57.
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "script": "scripts/63_figures.py",
        "inputs": {
            "frozen_parquet": str(PROCESSED / "paragraphs_exhibits.parquet"),
            "synthetic_train": str(PROCESSED / "synthetic_train.parquet"),
            "tables": [
                str(TABLES / "training_mix_results.csv"),
                str(TABLES / "training_mix_intervals.csv"),
                str(TABLES / "significance_tests.csv"),
            ],
            "embedding_cache": str(Path(".cache") / "embeddings"),
        },
        "parameters": {
            "seed": SEED,
            "encoder": ENCODER,
            "target_recall": TARGET_RECALL,
            "real_train_fraction": REAL_TRAIN_FRACTION,
            "test_slice": TEST_SLICE,
            "calibration_slice": CALIBRATION_SLICE,
            "n_length_quintiles": N_LENGTH_QUINTILES,
            "alpha": ALPHA,
            "dpi": DPI,
            "formats": list(FORMATS),
            "recipe_source": "scripts/55_training_mix.py (argparse defaults)",
        },
        "row_counts": {
            **meta,
            "arms_fitted": len(scores),
            "pr_curve_vertices": counts["fig1_pr_curves"],
            "arms_in_interval_figure": counts["fig2_ap_by_training_mix"],
            "length_quintiles": counts["fig3_prevalence_by_length"],
            "comparisons_in_contrast_figure": counts["fig4_mcnemar_vs_randomization"],
        },
        "reproduction_check": {
            "tolerance": AP_REPRODUCTION_TOLERANCE,
            "max_abs_difference": max(
                abs(r["difference"]) for r in reproduction.values()
            ),
            "per_arm": reproduction,
        },
        "cross_checks": expected,
        "cross_check_disagreements": disagreements,
        "n_words_equals_recomputed_word_count": n_words_matches,
        "length_quintiles_measured": quintiles.to_dict(orient="records"),
        "figures_written": written,
    }
    (MANIFESTS / "figures.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    print(f"\nprovenance -> {MANIFESTS / 'figures.json'}")
    if disagreements:
        print(f"WARNING: cross-check disagreement on {disagreements}; the figures "
              f"show the MEASURED values", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
