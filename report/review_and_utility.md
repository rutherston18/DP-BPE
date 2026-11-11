# DP-BPE: proposal vs outcome, a task-independent utility measure, and an audit of the end-semester report

Prepared 11 Nov 2026. Numbers marked *(seed 1)* come from single runs in this pass; everything else is
from the end-semester report (ENDSEM) or the repository.

> **Superseded in part.** This was the first-pass memo. Sections 2-4 propose the unigram code length
> (UCL) as the utility measure; validation against converged language models replaced it with the
> trigram code length at a stated data budget (TCL@N). The current write-up, with validation, claim
> checks and all proofs, is the project doc "DP-BPE: a task-independent utility measure, claim checks,
> and where they fit in the report", and the report text is in `report/sections/utility.tex`.
> Sections 1 (proposal vs outcome), 5 (audit of the report) and 7 (assessment) remain current.

---

## 1. What the proposal promised, what happened, and why

| Proposal item (abstract / slides) | Outcome | Course change and reason |
|---|---|---|
| **C1.** DP-BPE by noising the pair counts behind each merge, attacked at record level with Vocabulary Overlap (VO) and Frequency Estimation (FE), AUC and TPR@low-FPR before/after | Built and attacked. The construction as proposed (Laplace report-noisy-max per merge) is **provably not DP** (Prop. 4.2), and the one-run audit refutes its accountant (claimed ε = 2.03, audited ε ≥ 4.3). Two repaired trainers are proved DP: the noisy stopping threshold (Thm 4.3) and batched rounds (Thm 4.6). | (a) VO is near chance on single records with 16 to 32 shadows, so FE became the attack of record; VO was only shown to work with 128 shadows on plain BPE and **was never run against the DP trainers**. (b) The candidate set of each merge is data-dependent, so per-merge noise cannot be DP; a threshold (partition selection) was required. (c) The first threshold had no noise and its stop step was uncovered; the noisy threshold fixed it. |
| **C2.** Upper bounds on privacy loss from per-record sensitivity Δf, the noise and the number of merges; **and corresponding bounds on utility degradation** | Privacy side delivered and exceeded: Lemma 4.1 (sensitivity), Thm 4.3, Thm 4.6, and a lower bound (Thm 4.4, support floor) the proposal did not promise. **The utility-degradation bounds were never delivered.** | Utility was never formalised beyond bytes per token, so there was nothing to bound. Section 3 of this note gives the measure and Section 4 states the utility guarantee that can be proved for the batched trainer. |
| **C3.** Validate the bounds empirically and characterise the privacy-utility trade-off | Audits validate (and in one case refute) the privacy claims; the trade-off is drawn for three record types, but **only in bytes per token**. | The trade-off's x-axis became vocabulary size (plain BPE swept over V is the curve to beat), which is a real methodological improvement over plotting against ε. |
| Open question: how to define per-record sensitivity | Answered (clipping + the data-dependent candidate set + Lemma 4.1). | |
| Open question: utility independent of any downstream model | **Not answered** (ENDSEM lists "utility is bytes per token only" as a limitation). | Addressed in Section 3 below. |
| Open question: when is a tokenizer certifiably private | Partly: proof + one-run audit as the complementary lower bound; "never refuted" is stated honestly as weak evidence. | |
| Slide 19 direction: M disjoint pairs per round | Became the batched trainer, **without** the disjointness step. | Section 3 shows the overlap has a utility cost bytes per token does not see. |
| Slide 19 direction: public base vocabulary + private tail | Ran on SMILES (below the curve, but the gain is the public base) and BGL (confounded by the greedy encoder); moved to the appendix. | Needs in-domain public data, which the motivating setting lacks. |
| Slide 22: "alongside the pruning baseline" (Tong et al.'s min-count) | **Not run as such.** Plain BPE at matched V plays this role implicitly. | Should be run explicitly or the text should say why matched-V plain BPE subsumes it. |
| Planned medium-scale re-run (~100k records, V = 16,384, 64 shadows) | Replaced by the corpus-size sweep (2.5k to 80k, one seed) and the batched scale run (to 160k, one seed). | |

Net: C1 and the privacy half of C2 are delivered in a stronger, corrected form; the utility half of C2 and
the task-independent utility definition are the open items, which is what this pass works on.

---

## 2. Why bytes per token is not enough here

Bytes per token answers one question: how short is the token sequence? It cannot see three things the
private trainers do to a vocabulary:

- **Merges that fight each other.** The batched trainer releases hundreds of merges at once. Pairs
  that overlap, such as `(`+`C` and `C`+`l`, then compete for the same characters at encoding time. A
  string that is in the vocabulary (`Cl`) gets cut in some contexts and not in others. The sequence
  stays reasonably short, but the same text is spelled inconsistently.
- **Tokens nobody will see again.** Laplace noise and large V create tokens that only one training
  record contains. They cost a vocabulary slot and an embedding row and almost never fire on new text.
- **Cuts through the domain's own units.** A chlorine atom split into `C` + `l` reads to a model as a
  carbon followed by a stray `l`. Bytes per token barely moves.

## 3. The measure

**Requirements.**

- **(R1)** Computable from the released tokenizer and domain text alone: no downstream task and no
  trained model.
- **(R2)** Comparable across vocabulary sizes, so normalised per byte of text, not per token.
- **(R3)** Sensitive to the three failure modes above.
- **(R4)** Checked against what a model trained with the tokenizer actually achieves.

**Implemented in `dpbpe/utility_suite.py`.** The held-out set is 10,000 records from the same pool
that no tokenizer of that seed saw (4,000 for machines).

| Family | Metric | What it catches |
|---|---|---|
| Compression | bytes per token (existing), on held-out and on training records | sequence length |
| Generalisation | train/held-out compression gap | memorised tokens |
| Code length | **unigram and bigram (Kneser-Ney) bits per byte** of held-out text under a model fitted on the tokenizer's own training records | length *and* predictability of the token stream |
| Learnability | share of learned tokens seen ≥ 1 / 5 / 25 times on held-out (Gowda & May 2020) | junk and rare tokens |
| Vocabulary use | Rényi efficiency, α = 2.5 (Zouhar et al. 2023); reachability (Land & Bartolo 2024) | skew, unreachable tokens |
| Structure | **share of domain units cut by a token boundary**: SMILES atoms by the standard regex of Schwaller et al. 2019; word-like pieces for logs | cuts through atoms |
| Support | share of held-out bytes carried by tokens that fewer than k training records contain | ties utility to the quantity that governs leakage |

**The yardstick (R4), in `dpbpe/lm.py`.**

- **Model.** A small transformer: 2 layers, d = 128, context 128 tokens, tied embeddings. It reports
  held-out bits per byte, which is comparable across vocabularies and needs no task.
- **Data.** Trained on 100,000 domain records and evaluated on 5,000. Both sets are disjoint from
  every tokenizer pool of seeds 0 to 4, so no tokenizer is rewarded for having memorised the
  evaluation text.
- **Two budgets.**
  - *Compute-matched:* the same number of training tokens, so compression buys more text.
  - *Data-matched:* the same number of bytes of text. Recent work (Meister et al. 2026) recommends
    this because a fixed token budget confounds compression with how much text the model reads.
- **Use.** This is a yardstick, not the proposed measure. The proposed measure must not need a model.

---

## 4. The missing utility bound (proposal C2), and how it ties to the measure

The proposal promised bounds on utility degradation. There are two statements, and both can be
written without a downstream model.

**Proposition U (what one batched round is guaranteed to learn).**
- **Setup.** Fix the merges released before round r. Let h_r(p) be the number of records that
  nominate pair p, and let m_r be the number of nominated pairs.
- **Claim.** For any β ∈ (0, 1), with probability at least 1 − β over the round's noise:
  - every pair with h_r(p) ≥ τ + σ·Φ̄⁻¹(β/m_r) is released, and
  - no pair with h_r(p) ≤ τ − σ·Φ̄⁻¹(β/m_r) is released.
- **Reading.** If no record has more than k0 distinct pairs, h_r(p) is exactly the number of records
  that contain p.
- **Proof.** A pair is missed only if its noise falls below τ − h_r(p), which has probability
  Φ((τ − h_r(p))/σ). Take a union bound over the m_r pairs. ∎

**Theorem 4.4 (already in ENDSEM) is the matching ceiling.** No data-grounded (ε, δ)-DP trainer can
learn a token supported by fewer than k_min(ε, δ) records with probability ½.

**Together they give a two-sided, model-free statement of the utility cost of privacy:**
1. Tokens below k_min are out of reach for any such trainer.
2. Tokens above τ_eff = τ + σ·Φ̄⁻¹(β/m) are guaranteed for the batched trainer.
3. Only the band between them is at stake.

The *support-utility curve* turns this into numbers in any utility measure. U(k) is the utility of
plain clipped BPE stopped as soon as the best remaining pair has support below k. By Prop. 4.7, every
token of that tokenizer has support ≥ k.

The utility the batched trainer loses relative to plain BPE then splits into two parts:
- **U(k_min) − U(τ):** what demanding τ instead of k_min costs. This is the composition and
  selection price, which Remark A.5 conjectures is mostly inherent.
- **U(τ) − U(batched):** what batching itself costs (overlaps, subsampling).

Section 6 reports both on SMILES and BGL. This is a deliverable the report can state as the utility
half of C2.

---

## 5. Audit of the end-semester report

### 5.1 What is solid

- **The negative result is airtight and useful.** Prop. 4.2 is a two-line proof, and the one-run audit (independent coins, the Steinke-Nasr-Jagielski bound, Bonferroni over the r grid) refutes the naive accountant on two corpora and every seed, and keeps refuting it as b grows by 4×. It also applies to Tong et al.'s DP-motivated exponential-mechanism merge, which gives it reach beyond this project.
- **The proofs check out.** I re-derived Thm 4.3 (RNM monotone case, plus a coupling for the new pairs, plus composition), Thm 4.4 (group privacy), and Thm 4.6 (a coupling for new pairs, Gaussian zCDP with sensitivity √k0, joint quasi-convexity of Rényi divergence over the nomination coins, adaptive composition, Bun-Steinke conversion). I found no error. One implementation detail is worth a sentence in the proof: the nomination subsets are drawn from one shared RNG stream, so adding a record shifts the stream. The joint law of the other records' subsets is unchanged, which is all the proof needs.
- **Matched controls.** Comparing every mechanism with plain BPE stopped at the same realised V is the methodological core. It caught a false defence (thresholding), and the report says so openly. The retraction list (slide 21) reads well.
- **Record support as the organising quantity.** It is a genuine, falsifiable regularity: the corpus-size sweep was a prediction that came true.

### 5.2 Problems, most serious first

1. **Overclaim on scale (abstract, §5.4, conclusion).** "Matched the compression of plain BPE as the corpus grew" compares the batched trainer on 160,000 records with plain BPE at V = 4,096 on the *small* corpus. Plain BPE on the 160k corpus at the same realised V is the matched control, and it is missing. Either run it or reword. As written, a reviewer will read this as the headline positive result and then find it is not a like-for-like comparison.
2. **The DP trainers never beat a non-DP baseline on anything measured.** On the ordinary attack, plain BPE at the same V is as resistant and compresses 1.2-1.5× better (Table 7). On the repeated-secret test, clipped plain BPE (C = 1) also learns 0 of 864 secrets (§5.5). So in every reported experiment, "small V + C = 1" matches the DP trainers' empirical privacy with better utility. The report admits this ("batching buys a proof, not a better curve"), but it never shows a case where the proof matters. The group planted-secret experiment in §6 is designed to be that case.
3. **Utility is bytes per token only.** Sections 3-4 show this hides real differences.
4. **Threat-model realism at scale.** The report's own corpus-size sweep says record-level leakage closes as the corpus grows. Real domain tokenizers are trained on millions of records (SmilesPE: ~3.4M SMILES with a frequency floor). The claim that "small corpora with large vocabularies is the regime of domain-specific tokenizers" needs evidence (a small private corpus that someone actually trained a tokenizer on) or the claim should be narrowed. The machine-level (user-level) unit is the stronger motivation and deserves more space.
5. **Attack coverage.** Only FE is run against the DP trainers. There is no per-record calibrated (LiRA-style) attack, and TPR at 0.1% FPR is not reported. The Notion re-read showed plain V = 16,384 on machines drops from 51.8% at 1% FPR to 1.3% at 0.1% FPR. Carlini et al. would ask for both.
6. **Missing baselines.** The one-shot DP histogram vocabulary (Hoory et al. 2021; Ponomareva et al. 2022) is the strongest published alternative and is listed only as a limitation. Tong et al.'s min-count pruning was promised on proposal slide 22 and is not run as such.
7. **Tuning without accounting.** R, k0 and V_max were chosen from 24 settings on seed-0 data from the same corpus. This is disclosed, but the standard fixes are a public tuning corpus or charging the selection.
8. **Novelty framing of Thm 4.4.** It is group privacy applied to a data-grounded output, essentially the partition-selection lower bound. "The tokenizer form of" is the right modesty; avoid calling it a main contribution. The observation that the attack "fails at the support Corollary 4.5 requires for ε between 1 and 2" depends on choosing δ = 1e-6 (at δ = 1e-9 the floor is about 21), so soften it.
9. **Presentation defects in the PDF.**
   - Stray "midrule" text in Tables 3, 6, 8 and 9.
   - Appendix D "Proposal and Outcome" is an empty heading; Table 10 floats to the end.
   - C.3 is two sentences.
   - Machine V = 32,768 has one seed.
   - Figure 4 has one seed.
10. **Repository out of sync.** The end-semester PDF cites `scale_suite.sh`, the scale experiment, Table 2 and Remark A.5. None of these are in `rutherston18/DP-BPE` (latest commit 5db0682). Tokenizers were never saved, so no released vocabulary can be re-scored without retraining. This is fixed in this pass: `--save-tokenizer` now also stores per-merge counts.

---

## 7. Honest assessment: where the project stands against the goal

**As a course project:** well above the bar. It has proofs, a valid audit, matched controls,
multi-seed headline numbers, documented retractions, and real data. The weaknesses are scope and
framing, not rigour.

**As a paper:** not yet. The honest one-line summary of ENDSEM is: *"the obvious DP-BPE is not DP; a
correct one works but is dominated by a non-private baseline on every experiment shown."* Reviewers
at a privacy venue respect the first half; the second half is what gets a paper rejected unless the
paper shows where the guarantee buys something no heuristic does. Concretely, the distance to a
submission is these items, in order of how much they move the needle:

1. **A case where DP beats the heuristics.** This is the group planted-secret test in §6. Without it,
   the positive half of the paper is a mechanism nobody should use.
2. **A utility story that is not bytes per token.** §3-4 of this note. It is now in hand for SMILES
   and in progress for BGL.
3. **Fix the scale overclaim, and narrow or defend the threat model at realistic corpus sizes.**
4. **One stronger attack** (per-record calibrated, LiRA-style) and **TPR at 0.1% FPR**.
5. **The one-shot DP-histogram baseline** (Hoory / Ponomareva), because reviewers will ask for it.

**Venue fit if those land:**
- A strong workshop paper: TPDP, PPAI or a privacy-in-ML workshop.
- With items 1-2 done convincingly and the conflict-free trainer, a credible submission to PETS or
  SaTML.
- A main security venue (USENIX Security, CCS, S&P) would additionally need scale and a production
  tokenizer case study.

**Novelty check.** The literature survey found no published work that evaluates DP BPE vocabularies
with a task-independent utility measure beyond bytes per token, and no published merge-by-merge DP
BPE with a proof. Tong et al. (USENIX Security 2026) propose a DP-*motivated* exponential-mechanism
merge without a guarantee; Prop. 4.2 applies to it if its candidates are data-dependent, and that is
worth stating explicitly in related work. Several 2026 preprints on tokenizer metrics (TokEval;
Meister et al.; Lopardo et al.) came from the literature search and should be read before they are
cited.
