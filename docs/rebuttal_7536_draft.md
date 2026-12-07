# ICASSP 2027 #7536 — rebuttal, first draft (for Arshdeep)

Status: DRAFT ready for co-author review (2026-12-07: E1 full, E2 three replicates, response text 396/400 words). Numbers marked `{{…}}` are filled in from `docs/rebuttal_7536_results.md` once the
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

## Response text for the submission box (396 of 400 words, text only)

Built from Gabriel's draft of 2026-12-03 (359 words with two slots). Changes:
* The [E1] and [E2] slots are filled with the pre-registered results above.
* Two sentences are removed to fit: the indirect baseline checks (J = 0.161 with EMA weights; dense raw vs EMA at most 0.02),
  now superseded by the direct E1 result, and "our intervals reflect prompt and seed variation jointly", superseded by E2.
* One sentence on pre-registration and the caption-dropout disclosure is added (Amendment 3 §1.8 requires the disclosure;
  its wording is Gabriel's decision).
* Trims: "explicitly" and "Finally," dropped.

Checks before sending:
* (a) Arshdeep: the 83 % file has no usable pruned EMA weights.
* (b) Arshdeep: this is the only public pruned and recovered pair.
* (c) Arshdeep and Mark: they are comfortable with the ethics-approval sentence.
* (d) The rebuttal admits new results. If it does not, the E1 and E2 sentences become commitments to add them to Table 1.
* (e) Gabriel's wording of the dropout sentence.

```text
Reviewer 752C

Baseline. We rebuilt P from dense EMA weights because AudioLDM generates with EMA weights and the released pruned checkpoint lacks usable pruned EMA weights. We ran the released pruned U-Net with raw weights (same prompts, durations, noise). Gains against it are 0.082 (3.84 s) and 0.244 (10.24 s); J = 0.162 [0.133, 0.189] vs. 0.159 (difference +0.003 [-0.004, 0.009]). With both released checkpoints raw, J = 0.167 [0.140, 0.194].

Duration response. We agree with your reading. Of J = 0.159, 0.107 [0.076, 0.137] is the part of the dense duration response that pruning removed and fine-tuning restored, while 0.053 [0.017, 0.089] goes beyond the dense response. This aligns with our pilot, where both fine-tunes gained mainly at 10.24 s, even the one trained only on 3.84 s clips. We will state this in the Discussion.

Stability. Two more seeds give J = 0.173 and 0.164 (submitted: 0.159), each 95% interval excluding zero; pooled J = 0.165 [0.144, 0.186]. The 65% samples differ in prompts, eligibility rules and seeds, so we report their disagreement as a caution on effect size.

Both checks were pre-registered (protocols in the repository). Rerunning generation revealed that AudioLDM's CLAP conditioner keeps its 10% caption dropout at inference, equally for all systems; we will disclose this.

Reviewer 6696

Trimming. Our crop control tests this directly. The first 3.84 s of a 10.24 s generation scores 0.191 for the recovered model vs. 0.100 for direct generation, with a gain over P of 0.172 [0.150, 0.194] vs. 0.085. Trimming improves alignment here at a higher generation cost, and we will report both. Our claim is about measurement. The gap closed spans 44% to 82% across durations and drops to 12% on hip-hop/rap prompts, which a single score at one duration would hide. We evaluate the public checkpoints of [3] rather than proposing a new model.

Presentation. We will rename Reconstructions A and B and define them before use, rewrite Sec. 2.1, and add a schematic of the models and evaluation conditions.

Reviewer AAA3

Our claims are scoped to AudioLDM-M, the only public pruned and recovered pair we know of. We make no perceptual claims because a controlled listening test requires ethics approval we did not have. The abstract will label the pilot as such and frame its opposite-sign contrast as an observation at this budget, since it has only one run per condition.
```
