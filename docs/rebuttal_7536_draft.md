# ICASSP 2027 #7536 — rebuttal, first draft (for Arshdeep)

Status: DRAFT in progress (2026-12-07 08:55Z: E1 (full, with J_raw2) and E2 (three replicates) filled). Numbers marked `{{…}}` are filled in from `docs/rebuttal_7536_results.md` once the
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

## Reviewer-by-reviewer responses

{{Pending: reviews of #7536 and the length limit.}}
