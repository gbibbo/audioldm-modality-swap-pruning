# ICASSP 2027 #7536 — rebuttal, first draft (for Arshdeep)

Status: DRAFT ready for co-author review (2026-12-07: E1 full, E2 three replicates, response text v2 395/400 words). Numbers marked `{{…}}` are filled in from `docs/rebuttal_7536_results.md` once the
verdicts exist; nothing here is a result until then. The reviewer-by-reviewer structure is added when the reviews are in hand.
Length limit: 400 words, text only (ICASSP 2027 author-response box).

---

## Response to the raw-weight baseline concern (E1)

*Concern:* the pruned baseline P in the paper is reconstructed from the dense model's EMA weights, not the originally released
raw-weight 83 % pruned checkpoint, so the recovery gains might reflect the baseline construction.

*New evidence (pre-registered before any output; protocol, amendments and code are public in the repository):* we generated
the released raw-weight 83 % pruned U-Net (`l1_audioldm-m-full_p1_dp1.ckpt`, loaded with its raw weights, hash-checked) on the
same 192 AudioCaps prompts, both durations (3.84 s and 10.24 s), with the same initial noise as every frozen system (common
random numbers), DDIM 50, guidance 2.5, and scored it with the frozen CLAP scorer; the scoring host reproduces the frozen
per-prompt scores of the paper's clips to within 9e-7 (pre-registered tolerance 1e-5).

* Against the released raw pruned baseline, the duration interaction is J_rawP = 0.162 (95 % CI 0.133, 0.189; n = 192),
  compared with J = 0.159 (0.130, 0.187) against the EMA reconstruction used in the paper: the interaction holds against the
  released raw baseline (pre-registered criterion: lower 95 % bound > 0).
* Replacing the EMA reconstruction with the raw baseline changes J by ΔJ = +0.003 (−0.004, 0.009): no difference detected, and
  the whole interval lies inside our pre-registered smallest effect size of interest (±0.025). (We do not claim equivalence.)
* The raw and EMA-reconstructed pruned baselines score alike at both durations (offsets +0.003 and +0.000; all 95 % intervals within
  ±0.01), and the dense-gap recovery ratio is unchanged (0.43 vs 0.44 at 3.84 s; 0.82 vs 0.82 at 10.24 s).
* Secondary: we also loaded the released recovered checkpoint with its raw weights, so both released files are in their raw
  convention. The interaction is then J_raw2 = 0.167 (0.140, 0.194). With raw weights the recovered model scores somewhat lower
  at 3.84 s than with the EMA weights used in the paper: −0.026 (−0.038, −0.014). At 10.24 s the difference is unresolved:
  −0.021 (−0.048, 0.007). The interaction holds in both conventions.

## Response to the single-sample concern (E2)

*Concern:* one generated sample per prompt and condition leaves variation across diffusion seeds unresolved.

*New evidence (pre-registered):* we drew two further replicates (r1, r2) of the pruned (P) and recovered models at 83 %.
They use the same 192 prompts and both durations; only the generation randomness changed: the initial noise, and the
conditioner's stochastic caption dropout (see the note below). The submitted clips are replicate r0. All clips were scored with
the frozen CLAP scorer, on a host that reproduces the paper's per-prompt scores to within 7.2e-7 (tolerance 1e-5).

* Per replicate: J_r0 = 0.159 (95 % CI 0.131, 0.187), J_r1 = 0.173 (0.138, 0.207), J_r2 = 0.164 (0.131, 0.196).
* Pooled over the three replicates: J̄ = 0.165 (0.144, 0.186), n = 192 prompts. Under our pre-registered criterion (lower 95 %
  bound of J̄ > 0 and every J_r > 0), the duration interaction is robust to the generation seed.
* The recovery gain is positive at both durations in every draw. Pooled: R(3.84 s) = 0.079 (0.064, 0.095) and
  R(10.24 s) = 0.244 (0.221, 0.269).
* New draws against the submitted draw: J(r1, r2) − J_r0 = +0.009 (−0.024, 0.042). No difference was detected: the new draws
  give a J consistent with the submitted one. (We do not claim equivalence.)
* Across seeds, the recovered model's per-clip CLAP score varies more within a prompt than across prompts (descriptive; SD
  0.10–0.17 vs 0.07). This is why every comparison in the paper is paired by prompt and bootstrapped over prompts. With that
  design the interval for J stays well clear of zero.

## Disclosure: stochastic caption dropout at generation

While re-running the generation we found that AudioLDM's CLAP conditioner keeps its training-time text dropout at inference in
our pipeline: each clip has an independent 10 % chance of being generated with the empty-text embedding instead of its caption.
This applied identically to every system and condition in the paper (same procedure, same rate), and the new runs keep it so
that new clips are generated exactly as the clips they are compared with. It attenuates absolute CLAP levels and adds noise to
paired differences; it does not favour any system. The new runs record the decision for every clip: 227 of the 2,304 new
clips analysed here (9.9 %) were generated without their caption. {{Gabriel to decide wording, and whether to add a dropout-free sensitivity in the camera-ready.}}

---

## Response text for the submission box (v2, 395 of 400 words, text only)

**Title:** *Why it matters, then what we will change: a reviewer-by-reviewer response led by motivation and ICASSP relevance.*

v2 (2026-12-07) follows Arshdeep's advice from the meeting with Gabriel: motivation before numbers, ICASSP fit, revision and
future-work commitments, and a text a fourth reviewer can read on its own. v1 (396 words, closer to Gabriel's 2026-12-03 draft)
is in git history (commit f40c04e). Changes from v1:
* New opening paragraph: the contribution in one sentence, the key spread (44 to 82 %, 12 % on hip-hop/rap), and the fact that
  752C's two requested checks were run and confirm it.
* 6696: a motivation for short clips (pruning exists to cut cost; trimming a 10.24 s generation needs a 2.7 times longer latent)
  replaces the crop-score numbers. Added: we study the released models of [3], not a new one; the methodological insight and ICASSP
  fit; the revision promises.
* 752C: the same E1 and E2 results, shorter. ΔJ and the gains are left out (in the results file). The 65 % caution and the
  dropout disclosure are kept (Amendment 3 §1.8).
* AAA3: future work (other models incl. AudioLDM 2 and diffusion transformers; a controlled listening test) replaces the
  ethics-approval sentence. The pilot is called preliminary instead of promising an abstract change.

Checks before sending:
* (a) Arshdeep: the 83 % file has no usable pruned EMA weights.
* (b) Arshdeep: this is the only public pruned and recovered pair.
* (c) The short-clip motivation (sound effects, notifications) matches what the paper's Introduction can support.
* (d) AudioLDM 2's diffusion backbone is a U-Net (with GPT-2 and AudioMAE conditioning), so the text does not call it
  transformer-based. "Diffusion transformers" covers DiT models.
* (e) The rebuttal admits new results. If it does not, the E1 and E2 sentences become commitments.
* (f) Gabriel's wording of the dropout sentence.

```text
We thank the reviewers. Pruned text-to-audio models are fine-tuned to recover quality, usually judged by one score at one duration. On the only public pruned and recovered pair (AudioLDM-M), the recovered share of the pruning gap ranges from 44% to 82% across requested durations and falls to 12% on hip-hop/rap prompts, so a single score misleads. Two pre-registered checks requested by 752C confirm this.

Reviewer 6696

Motivation and fit. Pruning exists to cut generation cost, and many uses request short clips (sound effects, notifications). Generating 10.24 s and trimming needs a 2.7 times longer latent, offsetting the pruning saving. Our crop control shows trimming helps alignment: a cost-quality trade-off that a single-duration score hides. We study the released models of [3], not a new one; the insight is methodological: recovery of compressed generative models should be reported across durations and prompt sets, relevant to ICASSP as these models spread. In the revised manuscript, we will state this motivation, rewrite Sec. 2.1, define Reconstructions A and B before use, and add a schematic of models and conditions.

Reviewer 752C

Baseline. We rebuilt P from dense EMA weights because AudioLDM generates with EMA weights and the released pruned checkpoint lacks usable pruned EMA weights. We evaluated the released pruned U-Net (raw weights; same prompts, durations, noise): J = 0.162 [0.133, 0.189] vs. 0.159 in the paper; with both released checkpoints raw, J = 0.167 [0.140, 0.194].

Duration response. We agree with your reading: of J = 0.159, 0.107 [0.076, 0.137] restores the dense duration response that pruning removed, and 0.053 [0.017, 0.089] goes beyond it. We will discuss this, with the pilot, in the revised manuscript.

Stability. Two more seeds give J = 0.173 and 0.164 (submitted: 0.159), each 95% interval above zero; pooled J = 0.165 [0.144, 0.186]. The 65% samples differ in prompts, eligibility rules and seeds, so we report their disagreement as a caution on effect size. We will add both experiments to the final manuscript and disclose that AudioLDM's CLAP conditioner keeps its 10% caption dropout at inference, equally for all systems.

Reviewer AAA3

In future work, we will extend the study to other models, such as AudioLDM 2 and diffusion transformers, and conduct a controlled listening test; we make no perceptual claims here. We agree the training-duration pilot is preliminary (one run per condition, smaller budget) and will present it as such.
```

## Alternative response text (v3, written from scratch; optional, a source of ideas; 395 of 400 words)

**Title:** *Evidence first: two pre-registered checks confirm the result, followed by a candid answer to each reviewer.*

Written independently of v2 at Gabriel's request, giving Arshdeep's advice less weight. Structure:
* the new evidence first, since it is what 752C asked for and what a fourth reviewer weighs most;
* the dropout disclosure next to that evidence;
* then one paragraph per reviewer: 752C (agreement with the duration-response reading, the 65 % samples), 6696 (concede that
  trimming works, turn it into a practical recommendation and restate the measurement claim with the 44/82/12 % spread, concrete
  presentation fixes) and AAA3 (scope and exploratory pilot, without future-work promises).
Every number is taken from the committed result files or from Gabriel's draft (paper numbers). The pre-send checks of v2 apply.

```text
We thank the reviewers. First, two new checks requested by 752C, both pre-registered (protocols and code in the repository); neither changes the main result.

(1) Released checkpoint. With the released 83% pruned U-Net in its raw weights as the baseline (same 192 prompts, durations and noise), the duration interaction is J = 0.162 [0.133, 0.189], vs. 0.159 [0.131, 0.187] in the paper. With both released checkpoints raw, J = 0.167 [0.140, 0.194].

(2) Seeds. Two further seeds for P and P+FT give J = 0.173 and 0.164 (submitted seed: 0.159), each 95% interval above zero; pooled over three seeds, J = 0.165 [0.144, 0.186].

While rerunning, we found that AudioLDM's CLAP conditioner keeps its 10% training-time caption dropout at inference. It affected every system equally, in the paper and the new runs; we will report it.

752C. We agree with your reading of the dense duration response. Of J = 0.159, 0.107 [0.076, 0.137] restores the duration response that pruning removed and 0.053 [0.017, 0.089] exceeds it; the revised Discussion will say so and connect it to the pilot. The two 65% samples differ in prompts, eligibility rules and seeds, so we present their gap as a caution on effect size, not as a second estimate.

6696. We agree that trimming works: in our crop control, the first 3.84 s of a 10.24 s generation scores 0.191 vs. 0.100 for direct 3.84 s generation. We will give this as a practical recommendation, noting that it needs a 2.7 times longer latent, the cost pruning is meant to cut. Our claim is about measurement, not about which duration to request: the same checkpoints close 44% of the dense-pruned gap at 3.84 s, 82% at 10.24 s and 12% on hip-hop/rap prompts, so a recovery figure from one duration and one prompt set is not a property of the model. We evaluate the public checkpoints of [3] and do not propose a new model. We will rename Reconstructions A and B so they are not confused with Table 1's test configurations, define them before use, rewrite Sec. 2.1, and add a schematic of models and conditions.

AAA3. Our claims are scoped to AudioLDM-M because it is, to our knowledge, the only public pruned and recovered text-to-audio pair, and we make no perceptual claims. The training-duration pilot (one run per condition, smaller budget) will be presented as exploratory.
```

## Alternative response text (v4, plain language, almost no numbers; 396 of 400 words)

**Title:** *The same story in plain words: what the paper shows and why the new checks confirm it, with almost no numbers.*

For a reader who follows explanations rather than figures. Same evidence as v2 and v3, in words. Mappings:
* "less than half / more than four-fifths / very little" = 44 % / 82 % / 12 % of the dense-pruned gap closed.
* "practically unchanged" = J_rawP 0.162 vs 0.159.
* "every seed leads to the same clear conclusion" = J_r 0.159, 0.173, 0.164, all lo95 > 0; pooled 0.165 [0.144, 0.186].
* "about two-thirds" = 0.107 of 0.159.
* "almost three times the computation" = a 2.67 times longer latent (10.24 s / 3.84 s).
* "about one in ten generations" = CLAP text dropout p = 0.1.

The pre-send checks of v2 apply.

```text
We thank the reviewers.

What the paper shows. A pruned text-to-audio model is usually fine-tuned to recover, and the recovery is reported as a single number. We show that this number depends strongly on how long the requested audio is and on which prompts are used. For the same released models, fine-tuning recovers less than half of what pruning lost for short clips, more than four-fifths for long clips, and very little for hip-hop/rap prompts. A single number hides this.

New evidence (752C). Reviewer 752C asked for two checks; we ran both, following a plan fixed before seeing any result. First, we repeated the main comparison against the released pruned model instead of our reconstruction: the result is practically unchanged. Second, we generated every clip again with two new random seeds: every seed leads to the same clear conclusion. While rerunning, we found that a setting inherited from training stays active in the AudioLDM code we used, so in about one in ten generations the model receives an empty prompt instead of the text. This affects all systems equally and favours none; we will report it.

752C also suggested that fine-tuning may mainly restore the full model's ability to benefit from longer durations. We agree: about two-thirds of the effect is exactly that, and the rest goes beyond it. We will state this and relate it to our training pilot. The two 65% prompt samples differ in several ways, so we treat their disagreement as a warning about the size of the effect.

6696. We agree that generating a long clip and cutting it works; our own control experiment confirms this, and we will recommend it. However, it needs almost three times the computation, the very cost pruning aims to cut. Our main point is about measurement, not about which duration to use: a recovery figure taken at one duration and on one prompt set describes the evaluation, not the model. We study released models and do not propose one. We will rewrite Section 2.1, rename the two reconstructions so they are not confused with the test conditions of Table 1, and add a diagram of models and conditions.

AAA3. Our conclusions are limited to AudioLDM-M because it is, to our knowledge, the only released pruned and fine-tuned text-to-audio pair, and we make no claims about perceived quality. The training-duration pilot will be presented as exploratory.
```

## Response text v5 (evidence-first v3 plus the three answers; built on a misreading of Arshdeep's choice; 395 of 400 words)

**Title:** *The case first, then the evidence: why the result matters, what the paper contributes and why it fits ICASSP, followed by the new checks and an answer to each reviewer.*

**Superseded by v6.** Arshdeep's reply chose "Version 3" of Gabriel's email, which is v4 here (see the numbering map before v6).
v5 was built on v3 by mistake; it is kept as an alternative. Arshdeep also asked that the response answer three questions: why the
paper is scientifically interesting, what the contributions are and why they matter, and why it fits ICASSP. Changes from v3:
* Three new labelled paragraphs open the text: "Scientific interest", "Contributions" and "ICASSP fit". The 44/82/12 % spread
  moved there from the 6696 paragraph.
* The contributions follow the submitted abstract:
  * paired measurement anchored to the unpruned model;
  * scored length alone does not explain the contrast;
  * the training-duration pilot goes against the specialization prediction, worded as a pilot;
  * a reporting practice.
* To make room:
  * J_raw2 and the paper's interval for J are dropped;
  * the crop control is reduced to its two scores;
  * the "not confused with Table 1" clause is dropped;
  * several sentences are shortened.
* AAA3: "beyond Sec. 3.5's informal check, we make no perceptual claims". The submitted paper has a Sec. 3.5 "Informal listening
  observations", so a bare "no perceptual claims" could read as inconsistent.
* References checked against the submitted PDF: [3] is Singh et al. and [9] is the companion repository.

Number sources:
* 44/82/12 % and the 752C decomposition (0.107, 0.053): the submitted paper.
* E1 and E2: `configs/research/rebuttal_7536_e1_result.json` and `rebuttal_7536_e2_result.json`.
* Crop control 0.191 vs. 0.100: `configs/research/native_crop_analysis_result.json` (crop_postft 0.1914, short_postft 0.0995).
* Word count: whitespace count, 395. The pre-send checks of v2 apply.

```text
We thank the reviewers.

Scientific interest. Pruning cuts the cost of text-to-audio models; fine-tuning afterwards ("recovery") restores quality and is usually judged by one score in one setting. We show this score is not a property of the model: on the only public pruned and recovered pair, the same checkpoints close 44% of the gap to the unpruned model at 3.84 s, 82% at 10.24 s, and 12% on hip-hop/rap prompts.

Contributions. (i) Paired, per-prompt measurement of recovery across requested duration and prompt set, anchored to the unpruned model. (ii) Controls: scored length alone does not explain the contrast, and a training-duration pilot goes against the specialization prediction. (iii) A reporting practice needing only paired per-prompt scores: baseline, final score and gain at the durations and prompts of intended use.

ICASSP fit. Audio generation, compression and evaluation are core ICASSP topics, and cost-driven deployments often need short clips (sound effects, notifications), where a 10.24 s score overstates recovery.

New evidence (752C), pre-registered [9]; neither check changes the main result. (1) Against the released 83% pruned U-Net in raw weights (same prompts, durations, noise), J = 0.162 [0.133, 0.189], vs. 0.159 in the paper. (2) Two more seeds give J = 0.173 and 0.164 (submitted: 0.159), each interval above zero; pooled, J = 0.165 [0.144, 0.186]. Rerunning showed AudioLDM's CLAP conditioner keeps its 10% training caption dropout at inference, equally for all systems; we will report it.

752C. We agree with your reading: of J = 0.159, 0.107 [0.076, 0.137] restores the dense duration response that pruning removed and 0.053 [0.017, 0.089] exceeds it; the Discussion will say so. The 65% samples differ in prompts, eligibility rules and seeds, so their gap is a caution on effect size.

6696. We agree that trimming works (crop control: 0.191 vs. 0.100 for direct 3.84 s generation) and will recommend it, noting its 2.7 times longer latent, the cost pruning aims to cut. Our claim concerns measurement, not which duration to request. We evaluate the public checkpoints [3] rather than propose a model, and will rename and define Reconstructions A and B, rewrite Sec. 2.1, and add a schematic of models and conditions.

AAA3. Claims are scoped to AudioLDM-M, to our knowledge the only public pruned and recovered pair; beyond Sec. 3.5's informal check, we make no perceptual claims. The pilot (one run per condition) will be labelled exploratory.
```

## Numbering in Gabriel's email of 2026-12-07 (11:43 MVD) to Arshdeep and Mark

| email | this file | note |
|---|---|---|
| Version 1 | v2 | with Gabriel's own edits (e.g. "Our crop control shows trimming helps alignment: a cost-quality trade-off…"); the sent text is in the email, not here |
| Version 2 | v3 | |
| Version 3 | v4 | identical word for word (checked) |

Arshdeep's reply (12:14 MVD) chose **Version 3**, the plain-language v4. He asked that the response also answer three questions:
* why the paper is scientifically interesting;
* what the contributions are and why they matter;
* why it fits ICASSP.

## Response text v6 (v4 plus the three answers; plain language, almost no numbers; 397 of 400 words)

**Title:** *The plain-language version with the case made first: why the result is interesting, what we contribute and why it fits ICASSP, then the new checks and an answer to each reviewer.*

v6 is v4 (email Version 3) with three opening paragraphs that answer Arshdeep's questions: "Scientific interest", "Contributions
and why they matter" and "Why ICASSP".

To make room:
* "What the paper shows" became "Scientific interest";
* "our own control experiment confirms this" and "We will state this and relate it to our training pilot" were dropped;
* the Table 1 clause was dropped;
* "favours none" was dropped;
* several sentences were shortened.

AAA3 now says "beyond an informal listening check", because the submitted paper has Sec. 3.5 "Informal listening observations".

Words mapped to numbers. The v4 mappings still hold; the new ones are:
* "the gap is not only a matter of scoring longer audio" = the crop control: cropped long generations keep a larger gain than direct
  short ones (0.172 vs. 0.085), and the submitted abstract says "scored length alone does not explain this contrast";
* "even short-clip fine-tuning improved long clips more" = the pilot fine-tuned on 3.84 s clips gains +0.075 [+0.053, +0.097] at
  10.24 s vs. +0.009 [-0.006, +0.024] at 3.84 s (`configs/research/r2_EXT2x2_result.json`);
* "report scores before and after recovery at the clip lengths and prompts the application needs" = the reporting practice in the
  paper's Discussion.

Word count: whitespace count, 397. The pre-send checks of v2 apply.

```text
We thank the reviewers.

Scientific interest. Pruned text-to-audio models are fine-tuned to win back quality, a recovery usually reported as one number. We show it depends on how the model is used: for the same released models, fine-tuning recovers less than half of what pruning lost for short clips, more than four-fifths for long clips, and very little for hip-hop/rap prompts. Recovery is therefore not a fixed property of a model.

Contributions and why they matter. First, a same-prompt comparison of released AudioLDM-M models across clip lengths and prompt types. Second, controls against simple explanations: the gap is not only a matter of scoring longer audio, and in a training pilot even short-clip fine-tuning improved long clips more. Third, a practical rule: report scores before and after recovery at the clip lengths and prompts the application needs. Otherwise a compressed model can look recovered when, for its real use, it is not.

Why ICASSP. Audio generation, compression and evaluation are central ICASSP topics, and many uses need short sounds (sound effects, notifications), exactly where a long-clip score misleads most.

New evidence (752C). We ran both requested checks, with a plan fixed before seeing results. Against the released pruned model instead of our reconstruction, the result is practically unchanged. With two new random seeds, every seed leads to the same clear conclusion. We also found that a training setting stays active in AudioLDM's code, so about one generation in ten receives an empty prompt; this affects all systems equally, and we will report it.

752C suggested that fine-tuning mainly restores the full model's benefit from longer clips. We agree: about two-thirds of the effect is that, and the rest goes beyond it. The two 65% samples differ in several ways, so their disagreement is a warning about effect size.

6696. We agree that generating a long clip and cutting it works, and will recommend it, but it costs almost three times the computation pruning aims to save. Our point concerns measurement, not which duration to use. We study released models and do not propose one. We will rewrite Section 2.1, rename the two reconstructions, and add a diagram of models and conditions.

AAA3. Our conclusions are limited to AudioLDM-M, to our knowledge the only released pruned and fine-tuned pair; beyond an informal listening check, we make no claims about perceived quality. The training pilot will be labelled exploratory.
```

## Gabriel's version (2026-12-08; 385 of 400 words) and its verification

Gabriel wrote this version himself. It is stored verbatim, followed by a claim-by-claim check (CPU, no new run) and a proposal of
three minimal edits (395 words).

```text
The gains from fine-tuning the same pruned AudioLDM-M model varied with the requested duration and prompt set. At 83% U-Net pruning, fine-tuning closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps. At 10.24 s, it closed 12% on the tested hip-hop/rap prompts.

We compared scores before and after fine-tuning on matched prompts. The larger gain for long generations persisted when we scored only their first 3.84 s. In a separate pilot, training on longer clips narrowed the difference in gain between long and short generations.

For ICASSP, this gives a way to assess compressed audio generators under their intended conditions. A score on long clips can overstate recovery for applications that need short sounds. We recommend reporting the pruned and fine-tuned scores alongside the gain for the intended durations and prompts.

752C. We specified both requested checks before running them. Using the released pruned checkpoint's raw weights, the difference in recovery gain between long and short clips was 0.162, compared with 0.159 using the reconstructed baseline. Two additional generation seeds reproduced the larger gain at 10.24 s. Across all three seeds the difference was 0.165 (95% CI 0.144 to 0.186). In the submitted experiments and these checks, AudioLDM used an empty caption during generation with 10% probability for each clip. We will report this setting.

About two-thirds of the extra recovery on long clips corresponds to restoring the unpruned model's increase in alignment with duration. The remaining third is the amount by which the fine-tuned model exceeds that increase. At 65% pruning, the two AudioCaps samples differed in prompts, eligibility rules and seeds. The estimated duration effect varied across draws.

6696. Generating 10.24 s and keeping the first 3.84 s improved the fine-tuned model's alignment over direct short generation. We will present trimming as an option that uses a latent sequence 2.7 times as long as the one for direct short generation. We will rewrite Section 2.1, rename the baseline reconstructions to distinguish them from the conditions in Table 1, and add a diagram.

AAA3. Our conclusions concern measured alignment on AudioLDM-M. Section 3.5 describes informal listening. A controlled study would test perceived quality. We will label the training pilot exploratory because it used one run per training duration at a smaller budget.
```

**Verification.** Every factual claim matches the submitted PDF (sha256 `ae012a12…`), the committed result files or the code.

| claim | source | status |
|---|---|---|
| 44 % at 3.84 s, 82 % at 10.24 s (AudioCaps), 12 % on hip-hop/rap at 10.24 s | submitted Table 1: 44.2, 81.7, 11.9 [1.5, 21.5] | correct |
| larger gain persists when only the first 3.84 s are scored | crop control 0.172 [0.150, 0.194] vs. 0.085 direct; the submitted Conclusion uses the same wording. The full window adds a further 0.072 | correct |
| training on longer clips narrowed the long-minus-short difference | ΔJ = −0.035 [−0.064, −0.004]; the comparison is with training on shorter clips | correct (implicit comparator) |
| long-clip scores can overstate recovery for short-sound applications; reporting practice | submitted Discussion ("the gain at 10.24 s here overstates that at 3.84 s"; three reporting practices) | correct |
| checks specified before running | frozen protocols and amendments with sha256 sidecars, dated before generation | correct |
| 0.162 with the released raw pruned weights vs. 0.159 | J_rawP 0.1619 [0.1332, 0.1890]; paper J 0.159 [0.131, 0.187] | correct |
| two more seeds reproduce the larger gain at 10.24 s; three seeds 0.165 (0.144 to 0.186) | J_r1 0.1726, J_r2 0.1643, both lo95 > 0; R(10.24) 0.243 and 0.246 vs. R(3.84) 0.071 and 0.082; J̄ 0.1654 [0.1441, 0.1861] | correct |
| empty caption with 10 % probability per clip in the submitted experiments and the checks | `audioldm_train/conditional_models.py` draws per clip on every call, independent of training or inference mode; it substitutes the embedding of `""`; no paper script overrides `unconditional_prob` (0.1); the submitted r0 references contain caption-less clips (probes, Amendment 3) | correct |
| about two-thirds restores the dense duration response; the remaining third exceeds it | 0.107 [0.076, 0.137] and 0.053 [0.017, 0.089] of J = 0.159 (submitted Sec. 3.1) | correct |
| the 65 % samples differ in prompts, eligibility rules and seeds | submitted Sec. 3.4: disjoint samples; "eligibility rules and generation seeds differ between draws" | correct |
| trimming improves P+FT alignment over direct short generation; latent 2.7 times as long | crop P+FT 0.1914 vs. 0.0995 (`native_crop_analysis_result.json`); 10.24 / 3.84 = 2.67 | correct |
| Sec. 3.5 describes informal listening; pilot = one run per training duration at a smaller budget | submitted Sec. 3.5 and Sec. 2.3 (one fine-tune per duration, 20 000 vs. 10^6 updates) | correct |

**Points to consider, not errors.**
* Rename clause: in the submitted paper, Table 1 has panels A to D and the reconstructions are named A and B. If the reviewer's
  confusion is with panel letters, "panels of Table 1" is more precise than "conditions in Table 1".
* Pilot sentence: its comparator (training on shorter clips) and its meaning (it runs counter to training-duration
  specialization, submitted Sec. 3.2) are left implicit.
* Dropout sentence: it does not say that the dropout applies to every system alike.
* 6696: it does not say why the 2.7 times longer latent matters, namely the computation pruning is meant to save.
* Arshdeep's three questions are answered implicitly, without labels:
  * scientific interest: paragraph 1;
  * contributions: paragraph 2;
  * ICASSP fit and importance: paragraph 3.
* The text is more numeric than the plain-language v4 that Arshdeep preferred.

**Proposed minimal edits (395 words):** comparator and meaning of the pilot; "and every system" for the dropout; the reason for
the latent length.

```text
The gains from fine-tuning the same pruned AudioLDM-M model varied with the requested duration and prompt set. At 83% U-Net pruning, fine-tuning closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps. At 10.24 s, it closed 12% on the tested hip-hop/rap prompts.

We compared scores before and after fine-tuning on matched prompts. The larger gain for long generations persisted when we scored only their first 3.84 s. In a separate pilot, training on longer instead of shorter clips narrowed the difference in gain between long and short generations, contrary to simple training-duration specialization.

For ICASSP, this gives a way to assess compressed audio generators under their intended conditions. A score on long clips can overstate recovery for applications that need short sounds. We recommend reporting the pruned and fine-tuned scores alongside the gain for the intended durations and prompts.

752C. We specified both requested checks before running them. Using the released pruned checkpoint's raw weights, the difference in recovery gain between long and short clips was 0.162, compared with 0.159 using the reconstructed baseline. Two additional generation seeds reproduced the larger gain at 10.24 s. Across all three seeds the difference was 0.165 (95% CI 0.144 to 0.186). In the submitted experiments and these checks, AudioLDM used an empty caption during generation with 10% probability for each clip and every system. We will report this setting.

About two-thirds of the extra recovery on long clips corresponds to restoring the unpruned model's increase in alignment with duration. The remaining third is the amount by which the fine-tuned model exceeds that increase. At 65% pruning, the two AudioCaps samples differed in prompts, eligibility rules and seeds. The estimated duration effect varied across draws.

6696. Generating 10.24 s and keeping the first 3.84 s improved the fine-tuned model's alignment over direct short generation. We will present trimming as an option whose latent sequence is 2.7 times as long, offsetting part of the computation pruning saves. We will rewrite Section 2.1, rename the baseline reconstructions to distinguish them from the conditions in Table 1, and add a diagram.

AAA3. Our conclusions concern measured alignment on AudioLDM-M. Section 3.5 describes informal listening. A controlled study would test perceived quality. We will label the training pilot exploratory because it used one run per training duration at a smaller budget.
```

## Gabriel's version with persuasion changes (2026-12-08; 397 of 400 words)

Gabriel asked whether his version maximises the chance of acceptance. Claude's view: it is the most accurate and defensible
version, but it undersells the paper and leaves two concerns partly open. This proposal keeps his text and structure and makes
these changes:
1. The first line says that both requested checks leave the main result unchanged. That is the strongest point, and the track
   chair reads it first.
2. Paragraph 1 states the consequence: "A single recovery score does not describe the model."
3. The pilot sentence names its comparator and its meaning.
4. 752C stability no longer ends on "varied across draws". It now gives the evidence that the 83 % effect is consistent across
   seeds (E2) and across prompt halves (0.159, 0.160; post-hoc, submitted Sec. 3.4), and states that the 65 % difference will
   be reported as a caution.
5. "We agree with your reading" acknowledges 752C's proposal.
6. The dropout applies to "each clip and every system". "In all our experiments" means the submitted experiments plus the
   checks; this was checked in the code.
7. 6696: the reason the 2.7 times longer latent matters.
8. AAA3: the reason for the single model, "to our knowledge the only public pruned and fine-tuned text-to-audio pair". This is
   still pending Arshdeep's factual check.
9. To make room: "We compared scores before and after fine-tuning on matched prompts" is dropped, and several clauses are
   shortened.

```text
We thank the reviewers. Both checks requested by 752C leave the main result unchanged.

Recovery of the same pruned AudioLDM-M model depended on requested duration and prompt set. At 83% U-Net pruning, it closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps, but 12% on hip-hop/rap prompts at 10.24 s. A single recovery score does not describe the model.

The larger gain for long generations persisted when we scored only their first 3.84 s. In a separate pilot, training on longer instead of shorter clips narrowed the long-minus-short difference, contrary to simple training-duration specialization.

For ICASSP, this gives a way to assess compressed audio generators under their intended conditions: a score on long clips can overstate recovery for applications that need short sounds. We recommend reporting pruned and fine-tuned scores with the gain at the intended durations and prompts.

752C. We specified both checks before running them. With the released pruned checkpoint's raw weights, the long-minus-short difference in recovery gain was 0.162, versus 0.159 with the reconstructed baseline. Two more seeds reproduced the larger gain at 10.24 s; across three seeds the difference was 0.165 (95% CI 0.144 to 0.186). In all our experiments, AudioLDM used an empty caption with 10% probability for each clip and every system; we will report this.

We agree with your reading: about two-thirds of the extra long-clip recovery restores the unpruned model's increase in alignment with duration, and the remaining third exceeds it. At 83%, the effect is consistent across seeds and across prompt halves (0.159, 0.160). The two 65% samples, which differed in prompts, eligibility rules and seeds, gave different estimates; we will report this as a caution on effect size.

6696. Generating 10.24 s and keeping the first 3.84 s improved the fine-tuned model's alignment over direct short generation. We will present trimming as an option whose latent sequence is 2.7 times as long, offsetting part of the computation pruning saves. We will rewrite Section 2.1, rename the baseline reconstructions to distinguish them from the conditions in Table 1, and add a diagram.

AAA3. Our conclusions concern measured alignment on AudioLDM-M, to our knowledge the only public pruned and fine-tuned text-to-audio pair. Section 3.5 describes informal listening; a controlled study would test perceived quality. We will label the training pilot exploratory (one run per duration, smaller budget).
```

## Gabriel's updated version (2026-12-08 13:25 MVD; 385 of 400 words) and its verification

This is the text of `ICASSP2027_7536_rebuttal.txt`, revised by Gabriel after the persuasion review and stored verbatim. The
working file lives outside this repository.

```text
The same audio generator can yield different recovery scores across durations and prompt sets. At 83% U-Net pruning, fine-tuning AudioLDM-M closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps. It closed 12% on the hip-hop/rap prompts at 10.24 s. Both checks requested by 752C confirmed the larger gain at 10.24 s on AudioCaps.

We compared gains on the same prompts at both durations. The larger gain persisted when we scored only the first 3.84 s of each long clip. In the pilot, longer training clips narrowed the difference in gains. If fine-tuning mainly helped at the training duration, the difference would have widened.

Evaluating compressed audio generators connects two ICASSP topics, audio signal processing and generative AI. Scoring only long clips can overstate recovery for applications that need short sounds. We recommend reporting the pruned and fine-tuned scores and their difference for the durations and prompts the application needs.

752C. We specified both checks before running them. The released raw pruned checkpoint gave almost the same duration effect as our reconstructed baseline. Fine-tuning improved alignment more at 10.24 s with each of the three seeds. In the submitted experiments and both checks, each system had a 10% chance per clip of receiving an empty caption during generation. We will report this setting.

About two-thirds of the extra gain on long clips restored the alignment benefit of longer durations that pruning had removed. The rest increased that benefit beyond the unpruned model's. At 65% pruning, estimates differed across samples with different prompts, eligibility rules and seeds. At 83%, the two halves of the AudioCaps sample gave nearly identical estimates (Section 3.4).

6696. After fine-tuning, trimming a 10.24 s generation to 3.84 s improved alignment over generating 3.84 s directly. The longer generation requires denoising a latent sequence 2.7 times as long, adding to the cost that pruning aims to reduce. We will rewrite Section 2.1, rename and define the baseline reconstructions, and add a diagram.

AAA3. The released AudioLDM-M checkpoints let us compare the model before and after fine-tuning. Our results concern measured alignment. Section 3.5 reports informal listening. A controlled listening study would test perceived quality. The pilot used a smaller budget and one run per duration, and we will label it exploratory.
```

**Verification (CPU, no new run).** Every claim is correct:

| claim | source |
|---|---|
| 44 % / 82 % on AudioCaps, 12 % on hip-hop/rap at 10.24 s | submitted Table 1 (44.2, 81.7, 11.9) |
| both 752C checks confirmed the larger gain at 10.24 s | E1: R_rawP 0.244 vs. 0.082, J_rawP 0.162 [0.133, 0.189]; E2: J_r > 0 for every seed, lo95 > 0 |
| the larger gain persisted when scoring only the first 3.84 s | crop control 0.172 vs. 0.085 (submitted Sec. 3.1 and Conclusion) |
| longer training clips narrowed the difference; specialization predicts widening | ΔJ = −0.035 [−0.064, −0.004]; the prediction is ΔJ > 0 (submitted Sec. 2.3 and 3.2) |
| "two ICASSP topics, audio signal processing and generative AI" | the ICASSP 2027 call for papers lists "Audio & Acoustic Signal Processing" and "Machine Learning & Generative AI" |
| raw pruned checkpoint gives almost the same duration effect | 0.1619 vs. 0.1594; ΔJ +0.0025 [−0.0041, +0.0092] |
| larger improvement at 10.24 s with each of the three seeds | J_r0 0.159, J_r1 0.173, J_r2 0.164, all lo95 > 0 |
| each system had a 10 % chance per clip of an empty caption, in the submitted experiments and both checks | `audioldm_train/conditional_models.py` (per-clip draw on every call, any mode; no script overrides it) |
| two-thirds restored the benefit pruning removed; the rest exceeded the unpruned model's | 0.107 and 0.053 of 0.159 (submitted Sec. 3.1) |
| 65 % estimates differed across samples with different prompts, eligibility rules and seeds | submitted Sec. 3.4 |
| the two halves of the 83 % sample gave nearly identical estimates (Sec. 3.4) | J = 0.159 and 0.160, difference 0.001 [−0.056, 0.057]. Post-hoc; it is in Sec. 3.4 "Sensitivity to prompt sampling" |
| trimming improved P+FT alignment over direct 3.84 s generation; latent 2.7 times as long | 0.1914 vs. 0.0995; 10.24 / 3.84 = 2.67 |
| the released checkpoints allow a before/after comparison; Sec. 3.5 informal listening; pilot = smaller budget, one run per duration | submitted Sec. 2.1, 3.5 and 2.3 |

The text no longer depends on any fact still unconfirmed: "only public pair" and "no usable EMA weights" are gone.

**Optional, within the limit:**
* "post-hoc" before the split-halves sentence. It is post-hoc in the paper, and the same paragraph stresses pre-specification.
* Give the two key numbers 752C asked about: "(0.162 vs. 0.159)" and "by a similar amount".
* "We thank the reviewers."

## FINAL response text (2026-12-08, Gabriel; 397 of 400 words, plain ASCII)

This is Gabriel's updated version with the three optional edits applied: "We thank the reviewers.", "(0.162 vs. 0.159)" with
"by a similar amount", and "post-hoc". It was checked word by word against the verified 385-word version: only those edits
differ, and every claim is in the verification table above. Possible wording tweak, same length: "With each of the three seeds,
fine-tuning improved alignment more at 10.24 s, by a similar margin." Still open before sending: whether the authenticated
ICASSP form adds conditions.

```text
We thank the reviewers.

The same audio generator can yield different recovery scores across durations and prompt sets. At 83% U-Net pruning, fine-tuning AudioLDM-M closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps. It closed 12% on the hip-hop/rap prompts at 10.24 s. Both checks requested by 752C confirmed the larger gain at 10.24 s on AudioCaps.

We compared gains on the same prompts at both durations. The larger gain persisted when we scored only the first 3.84 s of each long clip. In the pilot, longer training clips narrowed the difference in gains. If fine-tuning mainly helped at the training duration, the difference would have widened.

Evaluating compressed audio generators connects two ICASSP topics, audio signal processing and generative AI. Scoring only long clips can overstate recovery for applications that need short sounds. We recommend reporting the pruned and fine-tuned scores and their difference for the durations and prompts the application needs.

752C. We specified both checks before running them. The released raw pruned checkpoint gave almost the same duration effect as our reconstructed baseline (0.162 vs. 0.159). Fine-tuning improved alignment more at 10.24 s, by a similar amount, with each of the three seeds. In the submitted experiments and both checks, each system had a 10% chance per clip of receiving an empty caption during generation. We will report this setting.

About two-thirds of the extra gain on long clips restored the alignment benefit of longer durations that pruning had removed. The rest increased that benefit beyond the unpruned model's. At 65% pruning, estimates differed across samples with different prompts, eligibility rules and seeds. At 83%, the two halves of the AudioCaps sample gave nearly identical estimates (post-hoc, Section 3.4).

6696. After fine-tuning, trimming a 10.24 s generation to 3.84 s improved alignment over generating 3.84 s directly. The longer generation requires denoising a latent sequence 2.7 times as long, adding to the cost that pruning aims to reduce. We will rewrite Section 2.1, rename and define the baseline reconstructions, and add a diagram.

AAA3. The released AudioLDM-M checkpoints let us compare the model before and after fine-tuning. Our results concern measured alignment. Section 3.5 reports informal listening. A controlled listening study would test perceived quality. The pilot used a smaller budget and one run per duration, and we will label it exploratory.
```

## Gabriel's clarity rewrite (2026-12-08; 391 of 400 words) and its review

Gabriel rewrote the final text for clarity and asked whether it is equally exact. It is stored verbatim:

```text
We thank the reviewers.

Pruning makes audio generation cheaper. Fine-tuning can restore some lost alignment with text prompts. We ask how much it restores across clip lengths and prompt sets.

We measured fine-tuning gains at two lengths using the same AudioCaps prompts. After 83% U-Net pruning, fine-tuning AudioLDM-M closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s. At 10.24 s, it closed 12% on hip-hop/rap prompts. The gain was still larger for long AudioCaps clips when we scored only their first 3.84 s.

Testing only long clips can hide weaker recovery on short sounds. This is an evaluation problem for audio signal processing and generative AI at ICASSP. We recommend reporting scores before and after fine-tuning, with the gain, for the intended durations and prompts.

752C. We planned both requested checks in advance. The gap between gains at the two durations was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstructed baseline. All three seeds gave a larger gain at 10.24 s, with a similar gap. In the submitted experiments and both checks, every system had a 10% chance per clip of getting an empty caption during generation. We will report this setting.

Pruning reduced the alignment benefit of generating longer clips. Restoring that benefit accounted for about two-thirds of the extra gain on long clips. Fine-tuning increased the benefit further, accounting for the rest. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4). At 65%, estimates varied across samples with different prompts, eligibility rules and seeds.

6696. After fine-tuning, generating 10.24 s and keeping the first 3.84 s improved alignment over generating 3.84 s directly. The longer clip needs a latent sequence 2.7 times as long, adding to the denoising cost pruning aims to cut. We will rewrite Section 2.1, rename and define the baseline reconstructions, and add a diagram.

AAA3. The released AudioLDM-M checkpoints let us compare the model before and after fine-tuning. Our scores measure alignment with the prompt. Section 3.5 describes informal listening. A controlled listening study would test perceived quality. In the pilot, longer training clips narrowed the gap in gains. If fine-tuning helped most at the training length, that gap would have grown. We will label the pilot exploratory (one run per duration, smaller budget).
```

**Accuracy.** Every statement is true. The sources are the same as in the verification table above. The new decomposition
wording also matches the paper's own numbers: dense response 0.147, P 0.040, P+FT 0.200.

**Precision lost relative to the final text:**
* "gap" is used with two meanings:
  * the CLAP gap to the unpruned model;
  * the long-minus-short difference in gains (four uses).
  The two are different quantities.
* "Fine-tuning increased the benefit further" drops the fact that P+FT exceeds the unpruned model's duration benefit
  (0.200 vs. 0.147).
* "planned in advance" is vaguer than "specified before running them".
* "measured fine-tuning gains at two lengths" can read as if only two lengths were studied; the paper has a four-point sweep.

**Persuasion lost:**
* The up-front statement that both 752C checks confirm the result is gone.
* The stability paragraph again ends on the 65 % variation.

**Clearer:**
* the opening question;
* "the difference between gains at the two durations" as the definition of J;
* the three-step decomposition;
* the pilot moved to AAA3, which raised it.

**Fixed version (394 words):**
* "difference" for J;
* "raised it beyond the unpruned model's";
* 65 % before 83 %;
* "specified … before running them";
* "compared".

```text
We thank the reviewers.

Pruning makes audio generation cheaper. Fine-tuning can restore some lost alignment with text prompts. We ask how much it restores across clip lengths and prompt sets.

We compared fine-tuning gains at two lengths on the same AudioCaps prompts. After 83% U-Net pruning, fine-tuning AudioLDM-M closed 44% of the CLAP alignment gap to the unpruned model at 3.84 s and 82% at 10.24 s. At 10.24 s, it closed 12% on hip-hop/rap prompts. The gain was still larger for long AudioCaps clips when we scored only their first 3.84 s.

Testing only long clips can hide weaker recovery on short sounds. This is an evaluation problem for audio signal processing and generative AI at ICASSP. We recommend reporting scores before and after fine-tuning, with the gain, for the intended durations and prompts.

752C. We specified both requested checks before running them. The difference between gains at the two durations was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstructed baseline. All three seeds gave a larger gain at 10.24 s, with a similar difference. In the submitted experiments and both checks, every system had a 10% chance per clip of getting an empty caption during generation. We will report this setting.

Pruning reduced the alignment benefit of generating longer clips. Restoring that benefit accounted for about two-thirds of the extra gain on long clips. Fine-tuning raised it beyond the unpruned model's, accounting for the rest. At 65%, estimates varied across samples with different prompts, eligibility rules and seeds. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4).

6696. After fine-tuning, generating 10.24 s and keeping the first 3.84 s improved alignment over generating 3.84 s directly. The longer clip needs a latent sequence 2.7 times as long, adding to the denoising cost pruning aims to cut. We will rewrite Section 2.1, rename and define the baseline reconstructions, and add a diagram.

AAA3. The released AudioLDM-M checkpoints let us compare the model before and after fine-tuning. Our scores measure alignment with the prompt. Section 3.5 describes informal listening. A controlled listening study would test perceived quality. In the pilot, longer training clips narrowed the difference in gains. If fine-tuning helped most at the training length, that difference would have grown. We will label the pilot exploratory (one run per duration, smaller budget).
```

## Scannable version after Arshdeep's and Mark's comments (2026-12-09)

Arshdeep (2026-12-08 20:50) sent a reviewer-oriented draft with four sections: contribution, music quality, generation duration
and clarity. Mark (2026-12-09 05:19) asked for a text the Area Chair can scan in about 5 minutes, with each negative comment
visibly answered. Gabriel's scannable version (393 words) is stored verbatim:

```text
We thank the reviewers.

6696. Contribution and ICASSP fit
Pruning cuts generation cost. We ask how much alignment fine-tuning restores at different clip lengths and with different prompts.

At 83% U-Net pruning, fine-tuning AudioLDM-M closed 44% of the CLAP gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps. It closed 12% on hip-hop/rap prompts at 10.24 s.

Human-CLAP and PANNs also showed larger gains at 10.24 s than at 3.84 s. Scoring only the first 3.84 s of longer clips still gave a larger CLAP gain than direct short generation (0.172 vs. 0.085).

Long-clip scores can hide weaker recovery for short sounds. In audio signal processing and generative AI, we recommend reporting scores before and after fine-tuning, with the gain, for the intended durations and prompts.

752C. Baseline and seeds
We specified both checks before running them. The difference between gains at 10.24 s and 3.84 s was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstruction. All three seeds showed a larger gain at 10.24 s.

We will report the 10% chance per clip of an empty caption during generation for every system in the paper and both checks.

752C. Interpretation and prompt samples
About two-thirds of the extra gain on long clips restored the duration benefit that pruning removed. The rest took that benefit above the unpruned model's. At 65% pruning, estimates varied between samples with different prompts, eligibility rules and seeds. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4).

6696. Trimming
Generating 10.24 s and keeping the first 3.84 s improved alignment over direct short generation. The longer generation needs a latent sequence 2.7 times as long, adding to the cost pruning aims to cut.

6696. Reconstruction labels
We will rewrite Section 2.1, distinguish the reconstruction names from the panels in Table 1, and add a diagram of the models and evaluation conditions.

AAA3. Scope and listening
The released checkpoints let us measure alignment on AudioLDM-M before and after fine-tuning. Section 3.5 describes informal listening. A controlled study would test perceived quality.

AAA3. Training pilot
Longer training clips narrowed the difference between gains at the two test lengths. If fine-tuning helped most at the training length, the difference would have grown. We will label the pilot exploratory (one run per duration, smaller budget).
```

**Accuracy.** Every claim is correct. The one new claim is "Human-CLAP and PANNs also showed larger gains at 10.24 s than at
3.84 s", and it matches the submitted Table 1B. J for Human-CLAP is 0.185 [0.151, 0.220]. The two PANNs measures give KL
1.56 [1.20, 1.92] and capture 0.67 [0.49, 0.85]. The other claims are covered by the earlier verification tables.

**Coverage against the reviews.** The reviews are the text Gabriel pasted on 2026-12-07.

| reviewer comment | answered in Gabriel's version? |
|---|---|
| 6696: limited contribution, low scientific interest | yes ("Contribution") |
| 6696: music results far from usable | **no** |
| 6696: trimming is trivial and the 10 s cost acceptable | yes ("Trimming") |
| 6696: not fit for ICASSP because the text is confusing (Sec. 2.1, A/B vs. Table 1 A-C, no diagram) | yes ("Reconstruction labels"). But 6696, like the others, marked the work "clearly within scope", so the heading "ICASSP fit" answers a scope question nobody raised |
| 752C: released raw pruned baseline; seeds ("would settle most of my concerns") | yes, but it does not say these are the two checks 752C named |
| 752C: dense duration response; the pilot "mentioned but not really discussed" | the duration response yes; the pilot is answered only under AAA3, with no commitment to discuss it |
| 752C: 65 % samples disagree | yes |
| AAA3: one model family | yes (released checkpoints) |
| AAA3: no controlled human evaluation | yes |
| AAA3: pilot with one run and a small budget | yes |

**Proposed version (398 words, ASCII).** It is grouped by reviewer: all 6696 items first, then 752C, then AAA3. It adds the
missing music answer, states that the two checks are the ones 752C named, attaches the pilot to both 752C and AAA3, and renames
the headings after the reviewers' own complaints. Every claim is either from the verified versions or is "they are far from
usable" (agreement with the reviewer, no measurement).

```text
We thank the reviewers.

6696. Significance
We ask how much alignment fine-tuning restores across clip lengths and prompts.

At 83% U-Net pruning, fine-tuning AudioLDM-M closed 44% of the CLAP gap to the unpruned model at 3.84 s and 82% at 10.24 s on AudioCaps. It closed 12% on hip-hop/rap prompts at 10.24 s.

Human-CLAP and PANNs also showed the larger gain at 10.24 s. Scoring only the first 3.84 s of longer clips still gave a larger CLAP gain than direct short generation (0.172 vs. 0.085).

Long-clip scores can hide weaker recovery for short sounds. We recommend reporting scores before and after fine-tuning, with the gain, for the intended durations and prompts.

6696. Music outputs
We agree they are far from usable and make no music-quality claim. The hip-hop/rap set tests whether recovery transfers beyond sound-event captions: it transferred much less (12%).

6696. Trimming
Trimming a 10.24 s generation improved alignment over direct 3.84 s generation, but needs a 2.7 times longer latent, adding to the cost pruning aims to cut.

6696. Clarity
We will rewrite Section 2.1, distinguish the reconstruction names from the panels in Table 1, and add a diagram of models and conditions.

752C. Baseline and seeds
We pre-specified both checks 752C said would settle most concerns. The difference between gains at 10.24 s and 3.84 s was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstruction. All three seeds showed a larger gain at 10.24 s.

We will report that every system, in the paper and both checks, had a 10% chance per clip of an empty caption.

752C. Duration response and samples
About two-thirds of the extra gain on long clips restored the duration benefit that pruning removed. The rest took that benefit above the unpruned model's. At 65%, estimates varied between samples with different prompts, eligibility rules and seeds. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4).

AAA3. Scope and listening
The released checkpoints let us measure alignment on AudioLDM-M before and after fine-tuning. Section 3.5 describes informal listening. A controlled study would test perceived quality.

AAA3, 752C. Training pilot
Longer training clips narrowed the difference between the two gains. If fine-tuning helped most at the training length, the difference would have grown. We will discuss it with the duration response and label it exploratory (one run per duration, smaller budget).
```


## Gabriel's scannable version 2 (2026-12-09; 399 words, ASCII)

Gabriel's text, stored verbatim:

```text
We thank the reviewers.

6696. What one recovery score misses
At 83% U-Net pruning, fine-tuning AudioLDM-M recovered 44% of the CLAP gap to the unpruned model at 3.84 s and 82% at 10.24 s on the same AudioCaps prompts. Human-CLAP and PANNs also showed larger gains at 10.24 s. At equal scoring lengths, CLAP gains were 0.172 for cropped long clips and 0.085 for direct short generation.

Scoring only long clips can hide weaker recovery for short sounds. We recommend reporting scores before and after fine-tuning and the gain for the intended lengths and prompts.

6696. Musical quality
We share the concern about musical quality. The hip-hop/rap test measures alignment beyond sound-event captions. Fine-tuning closed 12% of the CLAP gap at 10.24 s.

6696. Cost of trimming
Keeping the first 3.84 s of a 10.24 s generation improved alignment over generating 3.84 s directly. The longer run denoises a latent sequence 2.7 times as long, adding to the cost pruning aims to cut.

6696. Presentation
We will rewrite Section 2.1, give the reconstructions names distinct from the Table 1 panels, and add a diagram of the models and evaluation.

752C. Released baseline and seeds
We set protocols before running 752C's two requested checks. The difference between gains at 10.24 s and 3.84 s was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstruction. The gain was larger at 10.24 s for all three seeds.

For each system in the paper and both checks, an empty caption was used with 10% probability per clip during generation. We will report this.

752C. Duration response and prompt samples
Pruning reduced the benefit of longer clips. Restoring it accounts for about two-thirds of the extra gain on long clips. The rest goes beyond the unpruned model's benefit. At 65% pruning, estimates varied between samples with different prompts, eligibility rules and seeds. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4).

AAA3. Model scope and listening
We used AudioLDM-M because it provides checkpoints before and after fine-tuning. Section 3.5 reports informal listening. A controlled study would test perceived quality.

AAA3 and 752C. Training pilot
Longer training clips narrowed the difference in gains. If fine-tuning helped most at the training length, the difference would have grown. We will discuss this alongside the duration response and label the pilot exploratory (one run per duration, smaller budget).
```

**Verification (every claim correct).**

| Claim | Source | Status |
|---|---|---|
| 44% at 3.84 s, 82% at 10.24 s, same AudioCaps prompts, 83% | submitted abstract and Sec. 3.1 (rho 44.2 / 81.7 %); same 192 prompts at both durations | correct |
| Human-CLAP and PANNs larger gains at 10.24 s | submitted Table 1B (Human-CLAP J 0.185 [0.151, 0.220]; PANNs KL 1.56 [1.20, 1.92]) | correct |
| equal scoring lengths: 0.172 cropped vs 0.085 direct | submitted Sec. 3.1 crop control; `native_crop_analysis_result.json` R_crop 0.1724, R_short 0.0849 | correct |
| hip-hop/rap: closed 12% at 10.24 s | submitted Sec. 3.3 (11.9 %) | correct |
| trimming improved alignment over direct 3.84 s | `native_crop_analysis_result.json`: P+FT 0.1914 vs 0.0995 (P 0.0191 vs 0.0146); the sentence no longer says "after fine-tuning", and it holds for both measured systems | correct |
| latent 2.7 times as long | 10.24 / 3.84 = 2.67 | correct |
| protocols set before the two checks | frozen protocols committed before generation (see `docs/rebuttal_7536_status.md`) | correct |
| 0.162 released raw vs 0.159 reconstruction; larger at 10.24 s for all three seeds | E1 J_rawP 0.1619; E2 J_r 0.1594 / 0.1726 / 0.1643, each CI above 0 | correct |
| 10% empty caption per clip, every system, paper and both checks | `audioldm_train/conditional_models.py` (`unconditional_prob=0.1`, per-clip `torch.rand` in every mode) | correct |
| two-thirds restores the pruned-away duration response; rest goes beyond dense | submitted Sec. 3.1: 0.107 of J = 0.159; 0.053 beyond dense | correct |
| 65 % samples varied; 83 % halves nearly equal (post-hoc, Sec. 3.4) | submitted Sec. 3.4 | correct |
| AudioLDM-M chosen because checkpoints exist before and after fine-tuning | released pruned and recovered checkpoints of [3] | correct |
| pilot: longer training clips narrowed the difference; specialization predicts growth | submitted Sec. 3.2 (Delta J -0.035 [-0.064, -0.004]) | correct |

**Coverage.** Every negative comment in the three reviews has a labelled answer: 6696 (insight, music, trimming, clarity),
752C (baseline, seeds, duration response, 65 % samples, pilot), AAA3 (one model, no listening test, pilot). The four gaps of the
393-word version are closed, except that the text no longer says these are the two checks 752C said "would settle most of my
concerns" (it says "752C's two requested checks", which carries most of it).

**One suggested edit (keeps 399 words).** The music paragraph gives 12% without the AudioCaps contrast, so a reader who jumps
to that heading sees a bad number, not the finding (recovery transferred much less). Edit: "We share the concern about musical
quality." -> "We share this concern."; append ", versus 82% on AudioCaps" to the 12% sentence; "a diagram of the models and
evaluation" -> "a diagram of models and evaluation".

```text
We thank the reviewers.

6696. What one recovery score misses
At 83% U-Net pruning, fine-tuning AudioLDM-M recovered 44% of the CLAP gap to the unpruned model at 3.84 s and 82% at 10.24 s on the same AudioCaps prompts. Human-CLAP and PANNs also showed larger gains at 10.24 s. At equal scoring lengths, CLAP gains were 0.172 for cropped long clips and 0.085 for direct short generation.

Scoring only long clips can hide weaker recovery for short sounds. We recommend reporting scores before and after fine-tuning and the gain for the intended lengths and prompts.

6696. Musical quality
We share this concern. The hip-hop/rap test measures alignment beyond sound-event captions. Fine-tuning closed 12% of the CLAP gap at 10.24 s, versus 82% on AudioCaps.

6696. Cost of trimming
Keeping the first 3.84 s of a 10.24 s generation improved alignment over generating 3.84 s directly. The longer run denoises a latent sequence 2.7 times as long, adding to the cost pruning aims to cut.

6696. Presentation
We will rewrite Section 2.1, give the reconstructions names distinct from the Table 1 panels, and add a diagram of models and evaluation.

752C. Released baseline and seeds
We set protocols before running 752C's two requested checks. The difference between gains at 10.24 s and 3.84 s was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstruction. The gain was larger at 10.24 s for all three seeds.

For each system in the paper and both checks, an empty caption was used with 10% probability per clip during generation. We will report this.

752C. Duration response and prompt samples
Pruning reduced the benefit of longer clips. Restoring it accounts for about two-thirds of the extra gain on long clips. The rest goes beyond the unpruned model's benefit. At 65% pruning, estimates varied between samples with different prompts, eligibility rules and seeds. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4).

AAA3. Model scope and listening
We used AudioLDM-M because it provides checkpoints before and after fine-tuning. Section 3.5 reports informal listening. A controlled study would test perceived quality.

AAA3 and 752C. Training pilot
Longer training clips narrowed the difference in gains. If fine-tuning helped most at the training length, the difference would have grown. We will discuss this alongside the duration response and label the pilot exploratory (one run per duration, smaller budget).
```


## Gabriel's scannable version 3 (2026-12-09; 399 words, ASCII) -- approved

Only the music answer changed from version 2. It now reads "At 10.24 s, fine-tuning closed 12% of the CLAP alignment gap on
hip-hop/rap prompts and 82% on AudioCaps" (submitted Secs. 3.1 and 3.3: 11.9 % and 81.7 %, both at 83 % pruning), and the
sentence on what the hip-hop/rap test measures was dropped. This puts the AudioCaps contrast next to the 12 %, which was the
suggested edit. Every other sentence is identical to version 2, already verified claim by claim above. No further change
recommended.

```text
We thank the reviewers.

6696. What one recovery score misses
At 83% U-Net pruning, fine-tuning AudioLDM-M recovered 44% of the CLAP gap to the unpruned model at 3.84 s and 82% at 10.24 s on the same AudioCaps prompts. Human-CLAP and PANNs also showed larger gains at 10.24 s. At equal scoring lengths, CLAP gains were 0.172 for cropped long clips and 0.085 for direct short generation.

Scoring only long clips can hide weaker recovery for short sounds. We recommend reporting scores before and after fine-tuning and the gain for the intended lengths and prompts.

6696. Musical quality
We share the concern about musical quality. At 10.24 s, fine-tuning closed 12% of the CLAP alignment gap on hip-hop/rap prompts and 82% on AudioCaps.

6696. Cost of trimming
Keeping the first 3.84 s of a 10.24 s generation improved alignment over generating 3.84 s directly. The longer run denoises a latent sequence 2.7 times as long, adding to the cost pruning aims to cut.

6696. Presentation
We will rewrite Section 2.1, give the reconstructions names distinct from the Table 1 panels, and add a diagram of the models and evaluation.

752C. Released baseline and seeds
We set protocols before running 752C's two requested checks. The difference between gains at 10.24 s and 3.84 s was 0.162 with the released raw pruned checkpoint and 0.159 with our reconstruction. The gain was larger at 10.24 s for all three seeds.

For each system in the paper and both checks, an empty caption was used with 10% probability per clip during generation. We will report this.

752C. Duration response and prompt samples
Pruning reduced the benefit of longer clips. Restoring it accounts for about two-thirds of the extra gain on long clips. The rest goes beyond the unpruned model's benefit. At 65% pruning, estimates varied between samples with different prompts, eligibility rules and seeds. At 83%, both halves of the AudioCaps sample gave nearly the same estimate (post-hoc, Section 3.4).

AAA3. Model scope and listening
We used AudioLDM-M because it provides checkpoints before and after fine-tuning. Section 3.5 reports informal listening. A controlled study would test perceived quality.

AAA3 and 752C. Training pilot
Longer training clips narrowed the difference in gains. If fine-tuning helped most at the training length, the difference would have grown. We will discuss this alongside the duration response and label the pilot exploratory (one run per duration, smaller budget).
```


## SUBMITTED (2026-12-09)

Gabriel submitted the author response on 2026-12-09. The last text reviewed and approved here is "Gabriel's scannable
version 3" (399 words, above). The exact submitted text is held in the ICASSP system. The local working file
`ICASSP2027_7536_rebuttal.txt` (2026-12-08 13:25) is an older 385-word version and is not the submitted text.
