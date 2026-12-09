# Post-Pruning Recovery in Text-to-Audio Diffusion Depends on Requested Duration and Prompt Set

Research code, pre-registrations, provenance and results for the ICASSP 2027 submission
*Post-Pruning Recovery in Text-to-Audio Diffusion Depends on Requested Duration and Prompt Set*
(G. Bibbó, A. Singh, M. D. Plumbley; paper #7536). It is an evaluation study of **structured
pruning followed by recovery fine-tuning** in text-to-audio latent diffusion, using the released
pruned and fine-tuned [AudioLDM](https://arxiv.org/abs/2301.12503)-M checkpoints of
[Singh et al.](https://arxiv.org/abs/2607.13330) as a controlled case study.

The repository name records the hypothesis the project started from, modality-swap-aware pruning.
It was rejected at its pre-registered gates (§4). An earlier working title, "Recovery Fine-Tuning
Recovers Where It Was Trained", is retired: at the tested budget, the paper's own training-duration
test does not support a simple specialization reading (Finding 2).

## Abstract

This is the abstract of the submitted manuscript, as submitted on 2026-09-15.

Fine-tuning after pruning is commonly used to recover performance, but recovery is often summarized
by a single score. We investigate whether recovery remains stable across evaluation conditions in
AudioLDM-M. We show that it depends strongly on duration and prompt set. At 83% pruning, the
fine-tuned model improves CLAP text–audio alignment over a reconstructed pruned baseline by 0.244
for 10.24 s clips but only 0.085 for 3.84 s clips, closing 82% and 44% of the gap to the unpruned
reference. We show that scored length alone does not explain this contrast, since cropped long
generations retain a larger recovery gain than directly generated short clips. We test duration
specialization with matched 20,000-update fine-tunes and find the opposite contrast to the
prediction. Recovery extends to Clotho but is much smaller on the tested hip-hop/rap prompts. These
results demonstrate post-pruning recovery is evaluation-dependent and should not be summarized by
one score.

*Version note.* The submitted PDF (sha256 `ae012a12…`) corresponds to no commit. The latest
manuscript in Git is Draft 17,
[`icassp/icassp_operating_point.tex`](icassp/icassp_operating_point.tex), titled "…Depends on the
Inference Setting". Its headline numbers match the submission (checked against `xsev_result.json`,
ledger REBUTTAL-7536-RESTORE), but its wording differs.

The evaluated checkpoints are the **object of study, not an adversary**. This is an
evaluation-methodology study, and no claim of error or misconduct is made anywhere in this
repository. Our only training is the short test of the training-duration explanation: 20 000-update
fine-tunes of the pruned model and of the dense model. Two of the manuscript's authors released the
evaluated checkpoints; the operating points, batteries, estimands and gates were specified
independently of that work.

The manuscript in Git (Draft 17, ICASSP 2027 format, ready for Overleaf) is
[`icassp/icassp_operating_point.tex`](icassp/icassp_operating_point.tex), with its
[PDF](icassp/icassp_operating_point.pdf). The **listening** page has the examples and the clips we
listened to: [gbibbo.github.io/audioldm-modality-swap-pruning](https://gbibbo.github.io/audioldm-modality-swap-pruning).
For the checks run during the author-response period, see
[Rebuttal checks](#rebuttal-checks-icassp-2027-paper-7536-december-2026).

---

## Overview

### Systems under study

These are released checkpoints of the same text-to-audio latent diffusion model, with verified
provenance, **evaluated as released**. Our only training is the 20 000-update test of Finding 2.

| System | Definition | U-Net parameters |
|---|---|---|
| **dense** | AudioLDM-M-Full (public release; itself AudioCaps-fine-tuned by its authors) | 415.96 M |
| **P, severity 1** | released L1 channel selection at the `(1,2,3,1)` budget applied to the dense EMA weights (bit-exact to the released raw weights); pure prune-and-merge, never fine-tuned | 145.67 M (−65.0 %) |
| **P+FT, severity 1** | the same budget after the released 10⁶-step AudioCaps recovery fine-tune (EMA) | 145.67 M |
| **P, severity 2** | `(1,2,1,1)` budget; the release differs from the dense-EMA selection in three decoder-seam tensors, so both conventions are evaluated (A′ primary, B′ sensitivity) | 71.08 M (−82.9 %) |
| **P+FT, severity 2** | the released recovery fine-tune at `(1,2,1,1)` (EMA) | 71.08 M |

"Recovery" names the fine-tuning stage, not an achieved restoration.

Rebuttal check E1 adds the two released 83 % files in their raw (non-EMA) training weights:

* `pruned2_raw`: the released pruned U-Net, never fine-tuned;
* `recovered2_raw`: the released P+FT.

### The question

Does the gain of recovery fine-tuning over the pruned checkpoint depend on the operating point at
which it is evaluated? Operating points: clip **duration** (3.84 s, and — at severity 2 — 5.12,
7.68 and the native 10.24 s, the fine-tuning duration), prompt **domain** (in-domain AudioCaps
versus held-out hip-hop/rap captions from MusicCaps), and the **sampler recipe** (the frozen DDIM-50
/ guidance-2.5 setting versus the published DDIM-200 / guidance-3.5 one). Every score is read
against two anchors: a shuffled-caption **chance floor** and the **real audio** of the same prompts.

### Findings

1. **Duration.** The recovery gain is several times larger at the fine-tuning duration than at
   3.84 s, at both severities (severity 2: R = +0.085 → +0.244, interaction J = +0.159
   [+0.131, +0.187], pre-specified gate passed on a disjoint 192-prompt set). A four-point sweep
   shows the gain **growing monotonically** with duration — R = +0.085, +0.139, +0.201, +0.244 at
   3.84, 5.12, 7.68, 10.24 s, every step resolved — while the pruned checkpoint stays flat to
   5.12 s. It is not a scale or scorer effect: the chance floor moves by at most 0.025 between
   durations and the interaction survives chance correction (J_c = +0.191 [+0.162, +0.220]).
   A matched 96-prompt extension to 15.36 s gives R = +0.264, against +0.242 at 10.24 s on the same
   prompts. The paired difference, +0.021 [−0.023, +0.067], does not resolve a further increase, so
   no peak or plateau is established (`configs/research/r2_E1c_result.json`).
2. **Training duration (pilot).** If recovery simply specialised to its training duration,
   fine-tuning on long clips should raise the long-minus-short gain. We fine-tuned the same 83 %
   pruned baseline for 20 000 updates on 3.84 s or on 10.24 s crops, one run each. Both
   checkpoints improve long generation more: J = +0.065 [+0.044, +0.087] when trained short and
   +0.031 [+0.010, +0.052] when trained long. The contrast, ΔJ = −0.035 [−0.064, −0.004], is
   opposite to the specialization prediction at this budget. The same recipe lowers the dense
   model's CLAP scores by 0.17 to 0.23, so it gives no dense-recovery analogue
   (`configs/research/r2_EXT2x2_result.json`).
3. **Domain.** On held-out hip-hop/rap captions the gain is much smaller than in-domain.
   * Original 64 prompts: the gain is absent or negative at both severities at 3.84 s and at both
     durations at severity 2. Alignment after fine-tuning sits 0.02–0.03 above the chance floor,
     against 0.32 in-domain.
   * Extended 127-prompt set: R = +0.026 at 3.84 s and +0.027 at 10.24 s, about nine times
     smaller than AudioCaps at 10.24 s. There is no duration contrast: J = +0.001 [−0.026, +0.028]
     (`r2_E7_result.json`, `r2_posthoc_pooled_anchors.json`).
   * Clotho (n = 96), a second sound-event caption set, shows recovery at both durations: R =
     +0.098 and +0.210, closing 74 % of the dense gap at 10.24 s, with J = +0.112 [+0.078, +0.145]
     (`r2_E5_result.json`).
4. **Recovery ratios, not one restored score.** At 83 % pruning, fine-tuning closes 44 / 63 / 78 /
   82 % of the gap to the unpruned model at 3.84 / 5.12 / 7.68 / 10.24 s and 33 / 48 / 66 / 63 % of
   the gap to real audio; P+FT is not restored to dense at any duration (dense leads by +0.055
   [+0.021, +0.088] at 10.24 s). At 65 %: 8 % versus 52 % of the gap to dense.
5. **Where the gain lives.** A frame-level grounding model (FineLAP) shows the native-duration gain
   spread uniformly over the clip, not back-loaded; a crop analysis shows the short-duration deficit
   arises from *generating* short clips, not from scoring short excerpts.
6. **Robustness.** The duration interaction holds at the published sampler recipe (DDIM 200 /
   guidance 3.5, 64-prompt subset: J = +0.184 [+0.126, +0.243]); it is reproduced by Human-CLAP and
   by two event-level metrics outside the CLAP family (KL to real references, PANNs top-10 capture)
   at both durations; every severity-2 conclusion survives a Holm correction over 19 contrasts. On
   the four-point sweep the three corroborating scorers also show R rising at every step, with the
   first two steps resolved and the last (7.68 → 10.24 s) not — Human-CLAP is flat there (+0.004
   [−0.033, +0.041]) — so off the primary scorer most of the gain has accrued by 7.68 s
   (`configs/research/draft5_sweep_hc.json`, `draft5_sweep_secondary_metrics.json`, post-hoc).
7. **What we heard.** We listened blind (opaque clip ids, sealed key, seeded prompt draw) to 8
   AudioCaps and 8 hip-hop prompts at severity 2. At 10.24 s the recovery gain is plainly audible:
   the 83 %-pruned checkpoint mostly produces noise and we preferred P+FT on 6/8 prompts. At
   3.84 s both checkpoints sound like noise (P+FT preferred on 0/8), so the short-duration gain that
   CLAP resolves is one the ear does not. On music we preferred P+FT on 8/8 pairs and heard it as
   music on 5/8 (P on 1/8) although neither follows the long captions: the scorer's music null is
   no tie to the ear. The same clips, at all four durations, are on the
   [companion page](https://gbibbo.github.io/audioldm-modality-swap-pruning/#listen)
   (`configs/research/author_listening_1_result.json`; responses in `docs/review/`).
8. **Pre-specified negatives, kept.** These accounts failed or did not replicate:
   * "Trade in-domain for out-of-domain alignment" fails: severity 1 has no in-domain gain at 3.84 s.
   * The severity-1 music penalty did not replicate at severity 2.
   * FineLAP rejects a "late allocation" account of the duration effect.
   * The two hypotheses the project started from were rejected at their own gates (§4).
9. **Rebuttal checks (December 2026).** Both checks leave the main result unchanged (details
   [below](#rebuttal-checks-icassp-2027-paper-7536-december-2026)).
   * Against the released raw-weight pruned U-Net, instead of our EMA reconstruction:
     J = +0.162 [+0.133, +0.189]; the paper reports +0.159.
   * Over three generation seeds: J̄ = +0.165 [+0.144, +0.186].

**Limitations, as declared in the paper.** One model family, two severities, two domains.
Mechanistic attribution is blocked: the matched control (the dense model given the same AudioCaps
fine-tune) no longer exists, so the dependence cannot be attributed to pruning rather than to
fine-tuning in general. Primary inference rests on CLAP-family scorers; our listening is informal and disagrees with CLAP at
3.84 s. Best-of-3 selection of the published recipe was not reproduced.

Beyond the fine-tuning duration the sweep has only the 96-prompt 15.36 s extension, which resolves
no further increase. It therefore cannot separate "largest at the training duration" from "larger
for longer clips".

The training-duration test is a pilot: one run per condition, 20 000 updates, and raw exports from
an EMA-derived start.

AudioLDM's CLAP text conditioner keeps its 10 % training-time caption dropout at inference. We found
this during the rebuttal reruns. It applies equally to every compared system (see
[Rebuttal checks](#rebuttal-checks-icassp-2027-paper-7536-december-2026)).

---

![Fig. 1](icassp/figs/fig1_operating_points.png)

**Fig. 1 (expanded overview, Draft 6).** This figure predates the submitted manuscript. The
submitted Figure 1 has two panels:

* [`icassp/fig1a_duration.pdf`](icassp/fig1a_duration.pdf): the duration response, with the 15.36 s
  extension;
* [`icassp/fig1b_intervention.pdf`](icassp/fig1b_intervention.pdf): the training-duration test.

Both are built by
[`scripts/research/paper_figs/make_draft16_fig1.py`](scripts/research/paper_figs/make_draft16_fig1.py).

This overview shows the recovery gain across the operating points we measure. **Duration:** mean CLAP cosine
of the pruned (P) and fine-tuned (P+FT) checkpoints against generated clip duration at (a) severity 1
and (b) severity 2, with the real audio of the same prompts, each cell's chance floor and the matched
dense control; whiskers are the 95 % CI of the paired gain R. **Domain:** (c) the same two checkpoints
on in-domain AudioCaps and on held-out hip-hop captions, per (severity, duration) cell, each against
its own chance floor. **Where the gain sits:** (d) FineLAP frame-level grounding gain (P+FT − P)
versus time in the 10.24 s clip — uniform, not back-loaded — and (e) R on the generated 3.84 s clip,
on the first 3.84 s of the 10.24 s clip and on the full clip: a generation-length, not a
scoring-window, effect. Regenerated from committed result artifacts by
[`scripts/research/paper_figs/make_draft6_figs.py`](scripts/research/paper_figs/make_draft6_figs.py);
the superseded Draft-5 figures are in
[`icassp/figs/archive/`](icassp/figs/archive/).

### Project status (2026-12-09)

* **Submitted:** the manuscript went to ICASSP 2027 as paper #7536 and has received three reviews.
* **Rebuttal checks complete:** during the author-response period we ran the two checks requested
  in review, E1 (released raw pruned baseline) and E2 (generation-seed robustness). Both were
  pre-registered before any clip was generated, and both leave the main result unchanged (see
  [Rebuttal checks](#rebuttal-checks-icassp-2027-paper-7536-december-2026)).
* **Response:** the author response was submitted on 2026-12-09. Its drafts and the claim-by-claim checks are in
  [`docs/rebuttal_7536_draft.md`](docs/rebuttal_7536_draft.md).
* **Listening panel:** a blinded six-listener expert perceptual panel is designed, powered,
  loudness-normalised and platform-built but **not launched** (§5). It remains the one
  corroboration the paper lacks.

History, as of 2026-09-04: the manuscript was complete in the ICASSP 2027 format, with 4 content
pages plus references. Paid GPU work had closed after the duration sweep and the published-recipe
check: two T4 jobs, 4.558 credits.

---

## Rebuttal checks (ICASSP 2027 paper #7536, December 2026)

During the author-response period one review asked for two checks of the main result: E1 (released
raw pruned baseline) and E2 (generation-seed robustness).

**Pre-registration.** Both checks were pre-registered before any clip was generated. These documents
are frozen, each with a `.sha256` sidecar:

* the protocols [`docs/rebuttal_7536_e1_raw_baseline.md`](docs/rebuttal_7536_e1_raw_baseline.md) and
  [`docs/rebuttal_7536_e2_seed_robustness.md`](docs/rebuttal_7536_e2_seed_robustness.md);
* the [analysis addendum](docs/rebuttal_7536_analysis_addendum.md);
* Amendments [1](docs/rebuttal_7536_amendment_1.md), [2](docs/rebuttal_7536_amendment_2.md) and
  [3](docs/rebuttal_7536_amendment_3.md).

**What is reused from the paper.** Both checks reuse the paper's:

* 192 AudioCaps prompts;
* two primary durations, 3.84 s and 10.24 s;
* sampler: DDIM 50, guidance 2.5, η 0, fp32;
* initial noise of the submitted clips, as common random numbers;
* scorer: `laion/clap-htsat-fused` rev `365dea6e`, in the frozen CPU environment.

**Statistics.** Intervals are 95 % percentile intervals from a paired prompt bootstrap with
B = 10 000. Both checks are supplementary: they cannot change any frozen result of the paper.

**E1: released raw pruned baseline.** The paper rebuilds its pruned baseline P from the dense EMA
weights, because AudioLDM generates with EMA weights and the released pruned file has no usable
pruned EMA weights. E1 replaces P with the released 83 % pruned U-Net in its raw weights,
`pruned2_raw`.

| estimand | point | 95 % CI | reading |
|---|---:|---:|---|
| **J_rawP** = R_rawP(10.24 s) − R_rawP(3.84 s) (primary) | **+0.1619** | [+0.1332, +0.1890] | the duration interaction holds |
| R_rawP(3.84 s) = P+FT − `pruned2_raw` | +0.0823 | [+0.0637, +0.1018] | |
| R_rawP(10.24 s) | +0.2442 | [+0.2152, +0.2727] | |
| ΔJ = J_rawP − J (paper's P, +0.1594) | +0.0025 | [−0.0041, +0.0092] | no difference detected; whole CI within ±0.025 |
| J_raw2, both released files raw (secondary) | +0.1669 | [+0.1399, +0.1937] | positive |
| O_R(3.84 s) = `recovered2_raw` − P+FT (EMA) | −0.0255 | [−0.0380, −0.0135] | raw recovered weights score lower at 3.84 s |
| O_R(10.24 s) | −0.0205 | [−0.0478, +0.0071] | unresolved |

**E2: generation-seed robustness.** E2 adds two new generation seeds, r1 and r2, for P and P+FT on
the same prompts. r0 is the submitted draw.

| estimand | point | 95 % CI | reading |
|---|---:|---:|---|
| J_r0 (submitted seed) | +0.1594 | [+0.1313, +0.1875] | > 0 |
| J_r1 | +0.1726 | [+0.1375, +0.2068] | > 0 |
| J_r2 | +0.1643 | [+0.1312, +0.1956] | > 0 |
| **J̄, three seeds pooled** (primary) | **+0.1654** | [+0.1441, +0.1861] | **robust to generation seed** |
| R̄(3.84 s) | +0.0790 | [+0.0637, +0.0951] | |
| R̄(10.24 s) | +0.2445 | [+0.2206, +0.2688] | |
| J(r1, r2) − J_r0 | +0.0090 | [−0.0245, +0.0422] | no difference detected; no equivalence claim |

**Scorer gate.** Before any verdict, each scoring host rescored the 768 submitted clips. It had to
match the paper's frozen per-prompt scores within 1e-5. All four hosts passed, with a largest
difference of 8.8e-7.

**Found while rerunning: CLAP caption dropout at inference.** AudioLDM's CLAP text conditioner keeps
its training-time caption dropout active at generation:

* The conditioner's `unconditional_prob = 0.1` is not reached by the inference setting
  `unconditional_prob_cfg = 0.0`.
* As a result, about one clip in ten is generated from the empty-text embedding instead of its
  caption.
* It applies equally to every compared system, in the paper's clips and in the new runs.
* Every new clip records the decision (`clap_text_dropped`): 227 of the 2 304 new clips (9.9 %).

The probes that found it are in the ledger (REBUTTAL-7536-DETERMINISM-PROBE). It is to be disclosed
in the revised paper (Amendment 3 §1.8).

**Compute.**

* Generation ran on Colab Pro (Tesla T4, high-RAM) through the project's GPU queue.
* On 2026-12-07, while the queue's dispatcher was offline,
  [`scripts/ops/rebuttal_colab_direct.py`](scripts/ops/rebuttal_colab_direct.py) drove the same
  worker code directly from the workstation.
* Scoring ran on Colab CPU in the frozen scorer environment, and the verdicts on the workstation
  CPU.
* The final runs used 8.78 Colab Pro compute units; see
  [`docs/compute_budget.md`](docs/compute_budget.md).

**Where the evidence is.**

* [`docs/rebuttal_7536_results.md`](docs/rebuttal_7536_results.md): all estimands, the provenance
  and the per-host gate.
* `configs/research/rebuttal_7536_e1_result.json` and `rebuttal_7536_e2_result.json`: the verdicts.
  The superseded partial verdicts are kept as `*_e1a_only.json` and `*_r0r1.json`.
* [`configs/research/rebuttal_7536_data/`](configs/research/rebuttal_7536_data/): the per-prompt
  scores of every host, the per-clip generation manifests (seed, dropout decision, WAV sha256), the
  frozen reference scores and the raw log of every Colab attempt.
* [`configs/research/paper_score_outputs/`](configs/research/paper_score_outputs/): the per-prompt
  scorer outputs behind the submitted paper's numbers.
* [`docs/rebuttal_7536_status.md`](docs/rebuttal_7536_status.md): the execution log.
* [`docs/experiment_ledger.md`](docs/experiment_ledger.md): every run, including the failed and
  stopped ones.

The generated WAVs stay on the project's storage, not in Git. The commands are under
[Reproducibility](#reproducibility).

---

## Extended description

<details open>
<summary><b>1. Experimental design and statistical methodology</b></summary>

The methodological contribution is the evaluation design rather than a pruning criterion.
Aggregate benchmark tables over compressed generative models conceal precisely the interactions
reported above. The design therefore specifies:

* **Common random numbers.** For each prompt, the initial latent `x_T` is a deterministic
  function of `(ytid, replicate)` under a fixed salt and is *shared across the compared systems*,
  so between-system differences are not confounded with sampling noise.
* **Prompt as the unit of analysis.** Replicates are averaged within prompt, and inference
  proceeds by **prompt-clustered percentile bootstrap** (B = 10 000, PCG64, recorded seed) over
  prompts rather than over clips, which would overstate the effective sample size.
* **Paired contrasts throughout.** Every reported estimand has the form
  `mean_i [ score(recovered, i) − score(pruned, i) ]` with its interval; unpaired comparisons of
  aggregate scores are not used.
* **Revision-pinned scorers.** The CLAP checkpoint revision, batching order and RNG convention
  are part of the endpoint definition, since they measurably perturb the score.
* **Pre-registration.** Protocols, prompt manifests, gates, smallest effect sizes of interest and
  decision rules are written to disk, SHA-256 stamped and committed *before* generation; result
  artifacts record the protocol hash under which they were produced. Gates are honoured when they
  fail (§4).
* **Power analysis preceding compute.** Minimum detectable effects and CPU power simulations are
  computed before authorising a GPU job, so that a null outcome is interpretable rather than
  merely underpowered.

</details>

<details open>
<summary><b>2. Results</b></summary>

All numbers below are those printed in the manuscript and are reproduced from committed artifacts
(`configs/research/*.json`) by `verify_draft5_numbers.py`. CLAP = fused CLAP cosine
(`laion/clap-htsat-fused`, rev. 365dea6e); R = CLAP(P+FT) − CLAP(P), paired per prompt, 95 %
prompt-level percentile-bootstrap intervals (B = 10⁴); W = fraction of prompts on which P+FT beats P.
DDIM 50, guidance 2.5, η = 0, fp32, single generation, EMA weights, common generation noise per
prompt across the compared systems.

**Table 1 — recovery gain in CLAP alignment.**

| Setting | P | P+FT | R [95 % CI] | W |
|---|---|---|---|---|
| *Severity 1, (1,2,3,1)* | | | | |
| AudioCaps 3.84 s (n = 80) | 0.104 | 0.111 | +0.008 [−0.023, +0.039] | 0.44 |
| AudioCaps 10.24 s (n = 80) | 0.253 | 0.304 | **+0.052** [+0.009, +0.093] | 0.64 |
| music 3.84 s (n = 64) | 0.117 | 0.023 | **−0.094** [−0.124, −0.065] | 0.20 |
| duration s(·); J | +0.149 | +0.193 | +0.044 [−0.001, +0.087] | |
| domain 3.84 s (n = 96) | | | **+0.092** [+0.054, +0.131] | |
| *Severity 2, (1,2,1,1)* | | | | |
| AudioCaps 3.84 s (n = 192) | 0.015 | 0.100 | **+0.085** [+0.066, +0.105] | 0.72 |
| AudioCaps 5.12 s (n = 192) | 0.015 | 0.154 | **+0.139** [+0.115, +0.164] | 0.79 |
| AudioCaps 7.68 s (n = 192) | 0.029 | 0.231 | **+0.201** [+0.175, +0.227] | 0.89 |
| AudioCaps 10.24 s (n = 192) | 0.055 | 0.299 | **+0.244** [+0.215, +0.273] | 0.87 |
| music 3.84 s (n = 64) | 0.005 | 0.014 | +0.009 [−0.013, +0.032] | 0.48 |
| music 10.24 s (n = 64) | 0.089 | 0.094 | +0.005 [−0.028, +0.039] | 0.53 |
| duration s(·); J (3.84 → 10.24 s) | +0.040 | +0.200 | **+0.159** [+0.131, +0.187] (pre-specified gate passes) | |
| domain 3.84 s | | | **+0.076** [+0.047, +0.105] | |
| domain 10.24 s | | | **+0.239** [+0.195, +0.283] | |

Sweep steps at severity 2 (pre-specified shape rule → *monotone increasing*): D1 = +0.054
[+0.032, +0.077], D2 = +0.062 [+0.037, +0.087], D3 = +0.043 [+0.013, +0.073]. Published sampler
recipe (DDIM 200 / guidance 3.5, first 64 prompts, pre-specified gate lo95(J) > 0): J = +0.184
[+0.126, +0.243]; the frozen recipe on the same prompts gives +0.168 (difference +0.016
[−0.040, +0.072], descriptive). Every severity-2 conclusion survives a Holm correction over the
19-contrast family (`configs/research/draft5_holm_extension.json`).

**Table 2 — anchors and recovery ratios.** Chance floor of the P / P+FT cells (shuffled captions
from the same embeddings), mean CLAP of the real AudioCaps audio of the same prompts, and the
fraction ρ of the pruned checkpoint's gap to dense and to real audio closed by fine-tuning.

| Setting | floor P / P+FT | real | ρ_dense [%] | ρ_real [%] |
|---|---|---|---|---|
| sev. 1 AC 3.84 s | −0.031 / −0.033 | 0.264 | 8 [−30, 36] | 5 [−16, 24] |
| sev. 1 AC 10.24 s | −0.012 / −0.036 | 0.442 | 52 [11, 103] | 27 [6, 46] |
| sev. 2 AC 3.84 s | −0.005 / −0.015 | 0.274 | 44 [36, 53] | 33 [26, 39] |
| sev. 2 AC 5.12 s | −0.005 / −0.025 | 0.307 | 63 [52, 74] | 48 [40, 55] |
| sev. 2 AC 7.68 s | +0.003 / −0.037 | 0.333 | 78 [68, 88] | 66 [59, 74] |
| sev. 2 AC 10.24 s | +0.020 / −0.022 | 0.440 | 82 [72, 92] | 63 [56, 71] |
| sev. 1 music 3.84 s | +0.055 / +0.001 | – | – | – |
| sev. 2 music 3.84 s | −0.013 / −0.004 | – | – | – |
| sev. 2 music 10.24 s | +0.070 / +0.061 | – | – | – |

The matched dense control separates the systems' duration response from the scorer's: at
severity 2 the dense model's response s(dense) = +0.147 [+0.117, +0.177] (0.207 → 0.354) sits
between the pruned checkpoint's (−0.107 [−0.137, −0.076] below it) and the fine-tuned checkpoint's
(+0.053 [+0.017, +0.089] above it). ρ_real dips at 10.24 s only because the real clip itself gains
+0.108 once it fills the scorer's 10 s window without repeat-padding.

**Corroboration outside the primary scorer (severity 2).** Human-CLAP: R_nat = +0.375
[+0.340, +0.408], J = +0.185. Event-level metrics against the real references of the same prompts:
KL 2.23 vs 4.45 (Δ = +2.22 [+1.93, +2.53]) and PANNs top-10 captured labels 1.46 vs 0.60
(Δ = +0.86 [+0.70, +1.02]) at 10.24 s; rescored at 3.84 s both gains shrink (KL +0.66
[+0.42, +0.92], PANNs +0.19 [+0.06, +0.32]), so the interaction holds outside the CLAP family
(J_KL = +1.56 [+1.19, +1.92], J_PANN = +0.67 [+0.49, +0.86]). FAD agrees descriptively (6.92 vs
27.4).

**Where the gain lives.** FineLAP frame-level grounding: the P+FT − P gain is spread over the whole
10.24 s clip (semantic mass +0.27 [+0.22, +0.33]; D_early = +0.275 vs D_late = +0.273,
T = −0.002 [−0.024, +0.020]), rejecting a "late allocation" account. Crop analysis: scoring the
first 3.84 s of each 10.24 s generation gives R_crop = +0.172 [+0.150, +0.194] at severity 2,
+0.087 above the separately generated 3.84 s clips — the short-duration deficit is a generation
effect, not a scoring-window effect.

</details>

<details>
<summary><b>3. Baseline reproduction and provenance</b></summary>

The published baseline was reproduced from artifacts rather than from prose before any new
experiment was run:

* **Bit-exact reconstruction, 690/690 tensors.** From the base AudioLDM-M-Full weights and the
  published ranking file, the materializer reconstructs the released `(1,2,3,1)` checkpoint tensor
  for tensor.
* **The released pruned artifact is pre-recovery.** All 2061 same-shape tensors are bit-identical
  to the base model, establishing pure prune-and-merge output and validating its use as the
  `pruned-only` control.
* **Closed provenance chain.** The base checkpoint carries identical md5 in the official AudioLDM
  Zenodo record and in the pruning record; all public artifacts are fetched and md5-verified by
  script.
* **Structural compatibility of the recovered checkpoint** was audited independently: identical
  layout (2299 keys, zero shape mismatches), strict U-Net load 690/690, and fine-tuning confined
  to the U-Net and its EMA — the VAE and CLAP conditioner are byte-identical to the dense release,
  so the conditioning pathway is unchanged between the compared systems.
* **An open question regarding pruning direction.** The released artifact retains, per pruned
  layer, the filters of *lowest* L1 magnitude, inverting the conventional
  [magnitude criterion](https://arxiv.org/abs/1608.08710); Spearman = −1.000000 between the
  released ranking and a conventional L1 ranking across all 28 ranked layers. This is **not
  asserted to be an error** — it may be deliberate or reflect a convention we have not
  reconstructed, and the question stands with the original authors. Since the baseline *is* that
  artifact, its convention is reproduced exactly and conventional keep-highest-L1 is reported
  alongside, so that criterion *direction* and criterion *quality* are never conflated.
  Write-up: [`l1_pruning_direction_finding.md`](docs/m0_baseline_reproduction/l1_pruning_direction_finding.md).

</details>

<details>
<summary><b>4. Pre-registered negative results</b></summary>

**Modality-swap-aware pruning — rejected at both gates.** AudioLDM is trained conditioned on a
CLAP *audio* embedding and sampled conditioned on a CLAP *text* embedding; both enter the U-Net
through the same `[B, 1, 512]` FiLM interface, verified by test rather than assumed from the
paper. The hypothesis was that structured pruning damages the two conditioning pathways
asymmetrically, and that a paired audio+text Taylor criterion would consequently prune better at
matched gradient-evaluation budget.

* **Gate A — modality-dependent damage against a matched random-mask null** (20 pre-registered
  masks): Δ_swap = 0.0007, CI95 [−0.0025, +0.0028]. The null is matched *at equal generic damage*
  by regressing `R_mod ~ f(D_gen)` across the random controls and taking the residual, so an
  effect counts only if it survives the fact that random pruning inflicts more generic damage
  overall. **FAIL.**
* **Gate B — paired versus faithful text-only Taylor saliency at matched budget:** weighted
  kept-set overlap 0.9475 against a ≤ 0.80 threshold, with mean per-layer
  ρ(S_audio, S_text) = 0.980 against a discriminating control ρ(S_audio, L1) = 0.571. The two
  saliencies are near-identical, so the paired criteria collapse onto text-only. **FAIL at the
  saliency stage, before generation compute was committed.**

**Differential legacy-adapter fragility — refuted by its own falsifier.** A subsequent thesis
held that pruning may preserve standalone generation quality while disproportionately destroying
the utility of a [LoRA](https://arxiv.org/abs/2106.09685) adapter trained on the *dense* backbone
and transferred by deterministic mask-induced slicing (no adapter retraining, no access to adapter
training data). Gate 0 passed: the dense-trained adapter uplift replicates on the target backbone,
ΔCLAP = +0.0464 [+0.0221, +0.0720], n = 64 held-out prompts. The pre-registered falsifier then
failed its dual gate — standalone non-inferiority is violated (E = 0.174 [0.145, 0.204], far
exceeding the 0.025 margin), so the observed differential fragility (D = 0.044 [0.019, 0.069])
cannot be separated from generic capacity loss. **Phenomenon FALSE; pre-registered stop, no rescue
experiment.** The transfer algebra survives as reusable infrastructure:
`B'A' = (BA)[K_out, K_in]` holds exactly for Linear and Conv layers, bit-exact in fp32 and fp16,
with exact nested-ladder composition
([`test_lora_mask_transfer.py`](tests/research/test_lora_mask_transfer.py)).

Both closures, and the permissible paper wording for each, are recorded in
[`docs/claims_matrix.md`](docs/claims_matrix.md).

</details>

<details>
<summary><b>5. Perceptual evaluation protocol (frozen, not launched)</b></summary>

Model-based scores are not perceptual measurements, so the intended corroboration is a blinded
expert panel, designed after the computational results were known but **prospectively frozen
before any human data collection**:

* 540 previously generated waveforms, all SHA-256 reconciled against their manifests with seeds
  paired across systems; no new generation and no GPU.
* Design selected by CPU power simulation (D1: 80 prompts × 1 rater × 2 durations dominates
  40 × 2 on every scenario and endpoint). H1 (`A_native`) is well powered, MDE₈₀ ≈ 0.35 on a
  ±2 comparative scale; H2, the perceptual analogue of the duration interaction, is powered only
  for a sizeable interaction, which is declared in advance so that a null H2 is *inconclusive*
  rather than evidence of absence.
* Loudness normalisation per [ITU-R BS.1770-4](https://www.itu.int/rec/R-REC-BS.1770). The
  conventional −23 LUFS target proved **infeasible**: 92 files would clip, because near-silent
  failed-pruned outputs drive crest factors to ≈34 dB and those items must *not* be excluded, as
  they constitute the phenomenon under study. The frozen target is −36.0 LUFS with a −1 dBFS
  ceiling, applied as a single fixed gain with no limiting, yielding zero unsafe items.
* Estimands, scale mapping, bootstrap procedure and stopping rule are frozen in
  [`docs/listening_study_protocol.md`](docs/listening_study_protocol.md); assignments are frozen
  and blinded; post-freeze audio-bundle QA passes 68/68. Unblinding keys and audio are excluded
  from version control.

</details>

<details>
<summary><b>6. Implementation and compute methodology</b></summary>

* **Environment** rebuilt from an unmodified frozen `poetry.lock`: 155 packages, no pin relaxed
  (`torch 1.13.1+cu117`, `transformers 4.30.2`, `pytorch-lightning 2.1.1`, `numpy 1.23.5`), on a
  `uv`-provisioned standalone CPython 3.10.20. See
  [`docs/environment_report.md`](docs/environment_report.md).
* **Upstream AudioLDM is vendored unmodified** except for a single deliberate, reviewed patch
  (1 file, +16/−2): gradient checkpointing differentiates with respect to frozen parameters, which
  is incompatible with parameter-efficient recovery. The patch is auditable with
  `git diff upstream-frozen -- audioldm_train/` and justified in the ledger under `DECISION-F10`.
* **`audioldm_peft/`** implements parameter-efficient recovery: LoRA Linear/Conv2d with bit-exact
  merge and unmerge, an order-safe injector guarded by `assert_peft_ready`, EMA, and exact
  optimizer and training-state resume. Injection wraps 284 modules on the real pruned U-Net
  (185 Linear + 99 Conv2d), numerically invariant to 1.0 × 10⁻⁷ on a real forward pass. **LoRA is
  not claimed as a contribution**: with biases and GroupNorm affine parameters also trainable the
  mechanism is termed *parameter-efficient recovery*, and the budget is reported decomposed rather
  than as a single headline figure — LoRA 3,718,784 · bias 108,680 · GroupNorm affine 48,768 ·
  **3,876,232 trainable of 149,392,648 total**.
* **CPU-first compute policy.** GPU execution is reserved for computations that genuinely require
  CUDA, i.e. waveform generation. CLAP, Human-CLAP, PANNs, FAD and FD scoring, every bootstrap and
  verdict, all manifest and SHA validation, and all checkpoint inspection execute on CPU at zero
  credit cost, in stages explicitly split from the GPU pipeline.
* **Per-job compute accounting.** A single NVIDIA T4, ephemeral cloud jobs launched only from a
  clean, committed, pushed tree behind a fail-fast preflight (commit / working tree / checkpoint /
  CUDA / manifest SHA). Settled costs are recorded in
  [`docs/compute_budget.md`](docs/compute_budget.md) — e.g. the severity-2 replication at 3.688
  credits (≈208 min of T4 generation), the duration discriminator at 0.577, the adapter chain at
  4.55, the severity-2 dense control at 1.263, the duration sweep at 2.645 and the published-recipe
  check at 1.913 — including the runs that failed and the reason (a preempted job, a dirty-tree
  refusal, an out-of-funds termination mid-generation). Every generation job is followed by a
  device-consistency check (four clips regenerated and compared with the frozen ones: reproducible
  to within 1 int16 LSB across T4 jobs, ΔCLAP ~ 10⁻⁶).
* **27 CPU test modules** behind a single command, covering the LoRA algebra, mask-induced
  slicing, channel-multiplier materialization, the conditioning paths, the random-mask null, the
  Gate-B statistic, the clustered bootstrap, the power simulations and the manifest validator.

</details>

---

## Reproducibility

Each claim above is backed by an executable command.

```bash
# full research test suite (CPU, 27 modules, all passing)
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/run_research_tests.py --all

# regenerate the manuscript figures from the committed result artifacts
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/paper_figs/make_draft5_figs.py

# check that every number printed in Draft 5 is reproduced from a committed artifact (historical;
# the submitted manuscript's sections are mapped to their artifacts in icassp/PAPER_COMPANION.md)
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/paper_figs/verify_draft5_numbers.py

# severity-2 primary verdict, dense control, crop control, sweep and published-recipe verdicts
# (CPU, offline: --verdict modes read only the committed per-prompt scorer outputs)
mkdir -p artifacts/icassp_gate0/_score_tmp
cp configs/research/paper_score_outputs/score_tmp/*.json artifacts/icassp_gate0/_score_tmp/
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/xsev_score_verdict.py
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/native_crop_analysis.py --verdict
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/draft5_opsweep_verdict.py --exp sweep --verdict
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/draft5_opsweep_verdict.py --exp pubrecipe --verdict

# bit-exact reconstruction of the released pruned checkpoint
.venv/bin/python scripts/research/verify_l1_bitexact.py

# pruning-direction finding (Spearman = -1 against a conventional L1 ranking)
.venv/bin/python scripts/research/verify_l1_direction.py

# audio and text conditioning reach the same FiLM interface
.venv/bin/python tests/research/test_conditioning_paths.py

# exact mask-induced LoRA slicing: B'A' == (BA)[K_out, K_in]
.venv/bin/python tests/research/test_lora_mask_transfer.py

# review every local patch applied to upstream code
git diff upstream-frozen -- audioldm_train/

# Figure 1 of the submitted manuscript (two vector panels) from the committed result artifacts
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/paper_figs/make_draft16_fig1.py

# rebuttal checks E1 and E2: scorer gate and verdicts from the committed scores
# (CPU, offline; rewrites the committed result files byte for byte)
mkdir -p artifacts/rebuttal_7536/scores artifacts/icassp_gate0/_score_tmp
cp -r configs/research/rebuttal_7536_data/scores/* artifacts/rebuttal_7536/scores/
cp configs/research/rebuttal_7536_data/frozen_reference/*.json artifacts/icassp_gate0/_score_tmp/
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/rebuttal_verdict.py --validate-scorer --host aldm7536-score-E1-direct-1.a1
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/rebuttal_verdict.py --verdict E1 --host aldm7536-score-E1-direct-1.a1
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/rebuttal_verdict.py --validate-scorer --host aldm7536-score-E2-direct-2.a1
OPENBLAS_CORETYPE=Haswell .venv/bin/python scripts/research/rebuttal_verdict.py --verdict E2 --host aldm7536-score-E2-direct-2.a1
```

The rebuttal clips were produced as follows:

* **Generation** (GPU, T4 high-RAM): `bash scripts/research/rebuttal_setup_env.sh`, then
  `scripts/research/rebuttal_fetch_inputs.py`, then
  `scripts/research/rebuttal_gen.py --stage {e1a,e1b,e2r1,e2r2}`.
* **Scoring** (CPU): `bash scripts/research/rebuttal_setup_metrics_env.sh`, then
  `scripts/research/rebuttal_score_job.py --set {E1,E2}`.

Each stage skips the shards already stored, and each records its manifests and stage record on the
project remote. The committed copies are in `configs/research/rebuttal_7536_data/`.

Public checkpoints and the AudioCaps corpus are fetched and md5-verified by
`bash scripts/research/fetch_public_artifacts.sh`; they are not redistributed here.

Generated WAVs are not in Git. The paper's frozen clips are on the Lightning Studio, and the rebuttal clips are on
the project remote. Every clip can be regenerated from the seed, recipe and code SHA in its manifest; see
[`configs/research/paper_score_outputs/README.md`](configs/research/paper_score_outputs/README.md).

## Repository structure

```text
audioldm_train/     upstream AudioLDM, one reviewed patch (DECISION-F10)
audioldm_peft/      parameter-efficient recovery: LoRA, injector, EMA, exact resume
research_pruning/   diagnostics/ · taylor/ · paired_modality/ · eval/ · lora_mask_transfer
scripts/research/   reproducible entrypoints, verification scripts, figure builders
scripts/ops/        operations: Studio idle guard, job watchdog, direct Colab driver (rebuttal runs)
tests/research/     CPU test suite (27 modules; stdlib runner, pytest is not in the lock)
configs/research/   frozen manifests, pre-registrations, SHA-stamped result artifacts
  paper_score_outputs/  per-prompt scorer outputs behind the paper's numbers (input of every --verdict)
  rebuttal_7536_data/   per-prompt scores, per-clip manifests, frozen reference scores, job logs (rebuttal E1, E2)
listening_study/    static blinded listening platform (audio and keys excluded from VCS)
docs/               execution contract, protocols, ledger, claims matrix, budget, audits, draft
data/ artifacts/ _external/                                            [not versioned]
```

Documents carrying the project state:

* [`docs/master_plan_v4.md`](docs/master_plan_v4.md) — the scientific execution contract
* [`docs/claims_matrix.md`](docs/claims_matrix.md) — every candidate claim, its status and the
  exact wording the evidence permits
* [`docs/experiment_ledger.md`](docs/experiment_ledger.md) — every experiment and gate, including
  the failed and stopped runs
* [`docs/compute_budget.md`](docs/compute_budget.md) — measured throughput, VRAM, GPU-hours, cost
* [`icassp/icassp_operating_point.tex`](icassp/icassp_operating_point.tex) — the manuscript
  (`icassp/MANUSCRIPT_NOTES.md` records every editorial decision; `icassp/README_OVERLEAF.md` the
  upload procedure)
* [`docs/review/`](docs/review/) — hostile-review rounds and the external-reviewer simulation with
  its action list
* [`docs/rebuttal_7536_results.md`](docs/rebuttal_7536_results.md) — the rebuttal checks E1 and E2:
  estimands, provenance, scorer gate; protocols and amendments in `docs/rebuttal_7536_*.md`
* [`docs/rebuttal_7536_status.md`](docs/rebuttal_7536_status.md) — rebuttal execution log and
  hand-over state
* [`PROGRESS.md`](PROGRESS.md) — living state

## Frozen upstream references

| Reference | Commit | Preserved as |
|---|---|---|
| [`haoheliu/AudioLDM-training-finetuning`](https://github.com/haoheliu/AudioLDM-training-finetuning) | `702a638d023b008a2d9a45cdf1e1f4fcdc590dfc` | branch `upstream-frozen`, merged into `main` |
| [`Arshdeep-Singh-Boparai/PruningAudioLDM`](https://github.com/Arshdeep-Singh-Boparai/PruningAudioLDM) | `6f65f628fabc4ad27770753698fc81944e820f9f` | branch `pruning-reference-frozen` |

This work builds directly on both. The pruning baseline, the published `(1,2,3,1)` checkpoint, the
recovered checkpoint and the layer ranking are Arshdeep Singh's
([Zenodo 10.5281/zenodo.21376822](https://doi.org/10.5281/zenodo.21376822), superseded by record
21977996); AudioLDM is Haohe Liu's.

## References

Text-to-audio generation and evaluation — AudioLDM
([2301.12503](https://arxiv.org/abs/2301.12503)), LAION-CLAP
([2211.06687](https://arxiv.org/abs/2211.06687)), PANNs
([1912.10211](https://arxiv.org/abs/1912.10211)), Fréchet Audio Distance
([1812.08466](https://arxiv.org/abs/1812.08466)), AudioCaps (Kim et al., NAACL 2019), HiFi-GAN
([2010.05646](https://arxiv.org/abs/2010.05646)).
Diffusion sampling — DDIM ([2010.02502](https://arxiv.org/abs/2010.02502)), classifier-free
guidance ([2207.12598](https://arxiv.org/abs/2207.12598)).
Pruning, quantization and compression of diffusion models — L1 filter pruning
([1608.08710](https://arxiv.org/abs/1608.08710)), Taylor importance
([1906.10771](https://arxiv.org/abs/1906.10771)), Diff-Pruning
([2305.10924](https://arxiv.org/abs/2305.10924)), BK-SDM
([2305.15798](https://arxiv.org/abs/2305.15798)), PTQD
([2305.10657](https://arxiv.org/abs/2305.10657)), MixDQ
([2405.17873](https://arxiv.org/abs/2405.17873)), Q-Sched
([2509.01624](https://arxiv.org/abs/2509.01624)), and the AudioLDM pruning work under study
([2607.13330](https://arxiv.org/abs/2607.13330)).
Parameter-efficient adaptation — LoRA ([2106.09685](https://arxiv.org/abs/2106.09685)).

## License and data availability

Upstream code is MIT. Pretrained AudioLDM checkpoints are **CC-BY-NC-4.0 (non-commercial)** per
the upstream README and are **not** redistributed here; the fetch script retrieves them from their
original records and verifies md5. Upstream usage instructions are preserved verbatim in
[`UPSTREAM_README.md`](UPSTREAM_README.md).
