# ICASSP 2027 #7536 — rebuttal, first draft (for Arshdeep)

Status: DRAFT in progress (2026-12-07 05:55Z: E1 and E2 (r0, r1) filled; e2r2 running). Numbers marked `{{…}}` are filled in from `docs/rebuttal_7536_results.md` once the
verdicts exist; nothing here is a result until then. The reviewer-by-reviewer structure is added when the reviews are in hand.
Length limit: {{to be confirmed}}.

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
* {{Secondary, if e1b is in: both released files in their raw convention, J_raw2 = …}}

## Response to the single-sample concern (E2)

*Concern:* one generated sample per prompt and condition leaves variation across diffusion seeds unresolved.

*New evidence (pre-registered):* we drew a new replicate (r1) of the pruned (P) and recovered models at 83 %, with the same
192 prompts and both durations. Only the generation randomness changed: the initial noise, and the conditioner's stochastic
caption dropout (see the note below). The submitted clips are replicate r0. The new clips were scored by the frozen CLAP scorer
on a host that reproduces the paper's per-prompt scores to within 9e-7 (tolerance 1e-5).
{{If e2r2 finishes before submission, the three-replicate numbers replace these, whatever they show; the pre-registered rule
is to report (r0, r1) only if r2 does not finish.}}

* Per replicate: J_r0 = 0.159 (95 % CI 0.131, 0.187) and J_r1 = 0.173 (0.138, 0.207). Pooled over the two replicates,
  J̄ = 0.166 (0.142, 0.190), n = 192 prompts. Under our pre-registered criterion (lower 95 % bound of J̄ > 0 and every J_r > 0),
  the duration interaction is robust to the generation seed.
* The recovery gain is positive at both durations in both draws. Pooled: R(3.84 s) = 0.078 (0.061, 0.095) and
  R(10.24 s) = 0.244 (0.218, 0.269).
* New draw against the submitted draw: J_r1 − J_r0 = +0.013 (−0.029, 0.055). No difference was detected, so the submitted
  number is not an unusually favourable draw. (We do not claim equivalence.)
* Across seeds, the recovered model's per-clip CLAP score varies more within a prompt than across prompts (descriptive; SD
  0.10–0.17 vs 0.055–0.066). This is why every comparison in the paper is paired by prompt and bootstrapped over prompts; with that
  design the interval for J stays well clear of zero.

## Disclosure: stochastic caption dropout at generation

While re-running the generation we found that AudioLDM's CLAP conditioner keeps its training-time text dropout at inference in
our pipeline: each clip has an independent 10 % chance of being generated with the empty-text embedding instead of its caption.
This applied identically to every system and condition in the paper (same procedure, same rate), and the new runs keep it so
that new clips are generated exactly as the clips they are compared with. It attenuates absolute CLAP levels and adds noise to
paired differences; it does not favour any system. The new runs record the decision for every clip: 122 of the 1,152 new
clips analysed here (10.6 %) were generated without their caption. {{Gabriel to decide wording, and whether to add a dropout-free sensitivity in the camera-ready.}}

---

## Reviewer-by-reviewer responses

{{Pending: reviews of #7536 and the length limit.}}
