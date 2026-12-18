# Start-site selection as optimization: design notes

*Summary of a design discussion, 2026-12-09.*

## The proposal

Find optimal translation start sites in microbial genomes by solving

```
max  Σ_i α_i x_i  +  Σ_{i,j} β_ij x_i x_j      s.t.  x_i ∈ {0, 1}
```

- `x_i`: whether candidate start site *i* is used.
- `α_i`: per-candidate score from features such as RBS strength, codon usage
  and upstream regulatory elements, combined as a weighted sum
  (`α_i = Σ_k w_k f_ik`).
- `β_ij`: interactions between candidates (overlapping ORFs, distance between
  genes, …).
- α, β learned from data and/or by EM-style iterative self-training, as
  Prodigal does.

## Assessment

The objective is a pairwise Markov random field / binary quadratic program
(QUBO), with the MAP assignment as the prediction. The α/β split is sound, but
the general QUBO framing has problems:

1. **It throws away the 1D structure.** General QUBO is NP-hard. Overlap
   avoidance alone (β = −∞ on conflicts) is maximum-weight independent set.
   ORFs are intervals on a line, though, so the conflict graph is roughly an
   interval graph, and the problem is solved exactly in linear time by dynamic
   programming. That is essentially what Prodigal does.

2. **Pairwise terms can't express "adjacent gene" interactions.** The most
   informative interactions are between *consecutive* genes: intergenic
   distance (operons), allowed 3′/5′ overlaps, translational coupling
   (ATGA/TAATG). Whether A and B are consecutive depends on whether any gene C
   between them is selected, which is a higher-order condition. A fixed
   `β_AB` would fire even with C in between and double-count. A chain DP
   handles this naturally.

3. **Missing constraints and scoring details.**
   - Need "at most one start per stop codon" (one-hot per ORF group).
     Encoding it as a large negative β makes the problem harder to optimize.
   - `α_i` must include the coding potential of the whole stretch from *i* to
     the stop, not just start-site features. It should be a log-likelihood
     ratio, so that weak candidates score below zero and drop out.
   - A dense β is infeasible: there are about 10⁵–10⁶ candidate starts per
     5 Mb genome. Once β is sparse and local, the problem is back to a 1D
     structure.

4. **Learning.**
   - Avoid user-defined weights: fixed weights are fragile across genomes with
     different GC content and RBS usage. Prodigal's main advantage is
     re-learning its weights for each genome.
   - "Ala Prodigal" is *hard* EM (Viterbi training): call genes, re-estimate
     parameters from those calls, call again. That works with any exact MAP
     solver.
   - *Soft* EM, CRF likelihood training and per-start posterior confidence
     need marginals. These are intractable for a general pairwise MRF but
     exact via forward–backward on a chain or semi-Markov structure.
   - Supervised training should use experimentally verified starts, never
     RefSeq starts: those mostly come from Prodigal or GeneMarkS-2, which makes
     the evaluation circular.

5. **Where the gains probably are.** Remaining start errors come mostly from
   weak *features*, not from the optimizer: high-GC genomes, non-Shine-Dalgarno
   or leaderless translation (Bacteroidetes, Cyanobacteria, archaea). Improving
   α likely matters more than the form of β.

### Recommendation

Keep the α + β idea, but frame it as a **semi-Markov CRF / weighted interval
scheduling** problem:

- each node is a (start, stop) pair, scored by α;
- each edge links consecutive genes, scored by β (distance, overlap, strand
  configuration).

This gives exact linear-time decoding, posteriors and principled EM, and has
Prodigal as a special case. Genuine 3-gene terms would make it a second-order
chain, still exact by DP. Use a general QUBO (ILP, Lagrangian relaxation around
the DP) only if a genuinely non-local interaction turns out to matter.

## Reformulations: same problem or a different one?

*Added 2026-12-15.*

Going from the original sum to "MRF" to "chain DP" involves three distinct
steps. Only some of them preserve the objective.

### Hard and soft β

- **Hard β** is a constraint: 0 (allowed) or −∞ (forbidden). It only defines
  which gene calls are legal. Examples: same-strand overlap above the limit, two
  starts sharing one stop, opposite-strand 3′ overlap above the limit.
- **Soft β** is a finite score. It changes which legal call is best but forbids
  nothing. Examples: intergenic distance (operon spacing), 1/4 bp overlaps
  (ATGA / TAATG translational coupling), strand configuration (divergent,
  convergent, co-directional), Prodigal's `−0.15·st_wt` penalty on
  opposite-strand 3′ overlaps.

### The three steps

| Step | Same argmax? | Faster? |
|---|---|---|
| Sum → pairwise MRF | Yes. It is the same object under another name | No |
| MRF → interval DP, hard β only | Yes | Yes: NP-hard in general → ~linear |
| MRF → first-order chain, soft β | **No**: β scores *consecutive* genes, not fixed pairs | Yes |
| MRF → k-th-order chain, local pairwise β | Yes | Polynomial, ~n·w^k |

- **Sum → MRF.** `Σ α_i x_i + Σ β_ij x_i x_j` over binary `x` *is* the energy of
  a pairwise binary MRF. The name buys vocabulary (MAP, marginals, treewidth),
  not speed.
- **Hard β.** Two overlapping genes can never have a selected gene between them,
  so a hard conflict is always between consecutive genes. "Pairwise" and
  "consecutive" coincide. The problem is max-weight independent set on an
  interval graph, i.e. weighted interval scheduling: exact and near-linear by DP.
- **Soft β.** For genes A < C < B, all selected, the QUBO adds
  `β_AC + β_CB + β_AB`, while the chain adds `β_AC + β_CB`. In `x` variables the
  chain's term is `β_AB · x_A x_B ∏_{C between}(1 − x_C)`. That term is higher
  order, and no fixed pairwise β expresses it. Conversely, a pairwise term
  between non-adjacent genes cannot be written in a first-order chain. Neither
  model family contains the other. The chain's version is the biologically
  right one, because intergenic distance, operons and coupling are properties
  of *neighbours*.

### Chain DP

Candidate genes are (start, stop) pairs `g` with score `α_g`. `β(h, g)` scores
`g` directly following `h` and is −∞ if the pair is illegal. Sort the
candidates by position. `F(g)` is the best score of a call ending in `g`:

```
F(g) = α_g + max( 0, max_{h before g} [ F(h) + β(h, g) ] )
```

The answer is `max(0, max_g F(g))`, recovered by traceback.

- "One start per stop" is automatic, because candidates sharing a stop conflict.
- A look-back window of w candidates gives O(n·w).
- Replace `max` with log-sum-exp to get the forward algorithm. Together with
  the backward pass it gives per-start posteriors, which soft EM and CRF
  training need.

### k-th-order chains

The order is how many previous genes an interaction can see. A second-order
chain allows a term `γ(h′, h, g)`, with DP state "the last two genes":

```
F(h, g) = α_g + max_{h'} [ F(h', h) + β(h, g) + γ(h', h, g) ]
```

Cost is ~n·w^k. Suppose a pairwise β is nonzero only within distance L, and at
most k selected genes fit in L. Then a k-th-order chain reproduces the original
pairwise objective exactly. But k is set by how many *short* candidates fit in
L, and could reach ~20 for L = 2 kb with 90 bp minimum ORFs. In practice use
first order, plus second order only for specific three-gene effects.

## Does Prodigal model 3-way interactions?

No. This was checked against Prodigal's source (`dprog.c` / `dprog.h` on
GitHub).

- The objective is a sum of node scores plus a pairwise term between
  consecutive genes:
  - gene edges (start→stop) score `cscore + sscore` (coding + start score);
  - intergenic edges score `intergenic_mod(n1, n2)` (distance and strand
    dependent).
- Hard overlap limits: 60 bp on the same strand (`MAX_SAM_OVLP`), 200 bp at
  opposite-strand 3′ ends (`MAX_OPP_OVLP`), plus a fixed `-0.15 * st_wt`
  penalty for opposite-strand 3′ overlaps.
- The only 3-gene logic is a special case: "three consecutive overlapping genes
  f r r", fixed up in an "untangle the triple overlaps" traceback pass. It
  exists because node-based DP can't directly represent 3′ overlaps. The best
  overlapping gene is picked greedily from local scores, so this is
  bookkeeping, not a learned interaction, and the DP is not strictly exact
  there. Details below.
- The DP is also windowed: each node looks back at most 500 nodes
  (`MAX_NODE_DIST`, with exceptions for very long ORFs). A post-pass,
  `eliminate_bad_genes`, then removes genes whose final score is negative.
- Genes are coupled indirectly through shared parameters in self-training, but
  not within one decoding pass.

So Prodigal is effectively a first-order chain over genes with heuristics. A
model with exact DP and *learned* pairwise β either matches it or improves on
it, which makes the comparison a clean ablation.

### The "f r r" triple overlap

*Added 2026-12-15. Checked against `dprog.c` on the `GoogleImport` branch;
read, not run.*

The case covers a forward gene F, then reverse genes R1 and R2:

```
F    5' ════════════════▶ 3'
R1                  3' ◀════════════ 5'
R2                                3' ◀════════════════ 5'
```

F and R1 overlap tail-to-tail (opposite-strand 3′ overlap). R1's start overlaps
R2's stop (same-strand overlap).

- Prodigal's DP nodes are **codons** (starts and stops), processed left to
  right, each with one traceback pointer. Sorted by position:
  `F.start < R1.stop < F.stop < R2.stop < R1.start < R2.start`. The biological
  path steps backwards twice.
- A single overlap (one backward step) is linked across, and the "Second Pass:
  untangle the simple overlaps" loop reinserts the skipped node after
  traceback.
- In f r r, both of R1's nodes would be skipped. The DP links F.stop directly
  to R2.stop. `score_connection` picks R1 from 3 candidate starts near R2's
  stop, one per frame, and records the frame in `ov_mark`. The "First Pass:
  untangle the triple overlaps" loop then rebuilds the path.

**This is a Prodigal representation limitation, not a three-way score.** The
score is just R1's gene score plus the F–R1 overlap adjustment. In a gene-level
chain, with nodes as (start, stop) candidates, the triple is simply
`α_F + α_R1 + α_R2 + β(F,R1) + β(R1,R2)`, and R1's start is chosen by the DP
like any other start.

**The only genuinely three-way element is a hard feasibility constraint.** A
first-order chain checks adjacent pairs only, so it never checks:

- F against R2: if R1 is shorter than its two overlaps combined, F and R2
  overlap too. This is possible because `MAX_OPP_OVLP` = 200 bp exceeds the
  minimum gene length.
- R1 against F's predecessor. Prodigal does check this one. The
  `bnd = nod[n1->traceb].ndx` test in the 3′for→5′rev branch is a hidden
  second-order constraint.

Both require the middle gene to be almost fully covered by its neighbours,
which is rare and biologically implausible. Options:

1. Carry the rightmost covered coordinate in the DP state, a narrow form of
   second order.
2. Require each gene's overlaps to sum to less than its length, and flag
   violations.
3. Ignore it and post-filter. This is probably fine for a first version.

## Prodigal's length and short-gene terms

*Added 2026-12-18. Read in Prodigal's source (`node.c`, the `GoogleImport`
branch on GitHub) and the paper (Hyatt et al. 2010, which describes
v1.20); not run.*

- **Length factor.** `raw_coding_score` adds to each gene's coding score
  `lfac = ln((1 − q^L) / q^L)` minus its value at L = 80 codons, where q is
  the probability that a codon is not a stop (from the genome's GC) and L
  the length in codons; it is linear above 1,000 codons. At 50% GC: 90 bp
  −2.6, 450 bp +3.4, 999 bp +12.2 nats. An interior start loses the length
  it skips. If `lfac` > 3, the coding score is floored at `lfac / 2`, which
  rescues long ORFs of atypical composition. The paper does not describe
  `lfac` itself; it calls the floor a "minor tweak" (~700 bp at low GC,
  ~1,200 bp at high GC; in the code, `lfac` > 3 is at ~350–670 bp).
- **Short genes.** In `score_nodes`, for genes under 250 bp not at a
  contig edge, each start-score component (RBS, upstream, start type) is
  scaled by its own sign: negative ones × 250 / length, positive ones ×
  length / 250. The paper describes it on the summed start score instead,
  and says 250 bp is the length at which a gene with positive coding score
  is "equally likely" true or false (empirical). `st_wt` is 4.35 in the
  code, 4.25 in the paper. There is no `max(0, w · (150 − length))` term.
- All these rules and constants were set by trial and error on ~13 curated
  genomes (plus > 100 from GenBank), the test genomes included.

startle has none of these terms: only a 90 bp minimum and a score above 0,
plus the gene length prior of `--model coding-start-context-mix-length`.
Any length term must not count twice the stop-free evidence that startle's
coding score already has (its background chain emits stops, the coding
chain none).

## Benchmarks

*These were the first ideas (2026-12-09). The benchmark as built, with its
datasets and metrics, is in startle-benchmarks (`PLAN.md`).*

### 1. Gold standard: experimentally verified starts

- **E. coli K-12, EcoGene-verified starts**: about 900 genes with N-terminal
  protein sequencing. EcoGene is offline; copies are in later papers'
  supplementary data.
- **Verified-start genomes used by GeneMarkS-2 / StartLink** (Borodovsky lab).
  From memory, to be checked against their supplements: E. coli,
  *M. tuberculosis*, *Roseobacter denitrificans*, *Halobacterium salinarum*,
  *Natronomonas pharaonis*, *Aeropyrum pernix*, possibly *Synechocystis* and
  *Deinococcus deserti*. The set is valuable because it mixes SD, weak-SD and
  leaderless genomes.
- **Ribo-seq with initiation-stalling drugs** (retapamulin, Onc112): maps start
  sites genome-wide, including internal and alternative starts. Larger than
  N-terminal sequencing, but noisier.
- **N-terminomics / proteogenomics** datasets (TAILS, COFRADIC-style).

Caveat: N-terminal sequencing favors highly expressed proteins with strong
RBSs, i.e. the easier starts.

### 2. Silver standard at scale

- **StartLink / StartLink+**: starts inferred from multiple alignments of
  homologs. StartLink+ keeps genes where StartLink and GeneMarkS-2 agree,
  reported as about 98–99% accurate on the verified sets. This gives thousands
  of genomes across phyla and GC content.
- Biased toward genes with homologs, and part of the signal comes from a
  competing tool, so use it for stratified analysis rather than as the main
  number.

### 3. Gene-level (3′ end) agreement with RefSeq

Stop-codon agreement is reliable even though RefSeq starts are not. Use RefSeq
to measure gene detection, not start accuracy.

### 4. Stress tests

- **GC content**: high-GC genomes have more candidate starts and longer ORFs,
  and start accuracy drops there.
- **Translation-initiation mode**: Bacteroidetes (non-SD), Cyanobacteria
  (weak SD), archaea (leaderless).
- **Fragmented input**: simulated metagenomic contigs of 500 bp–5 kb, where
  per-genome training is weak.
- **False positives**: shuffled genomes that preserve codon composition.

### Protocol

- **Metrics**
  - Start accuracy conditional on the stop being correct.
  - Signed offset of wrong starts (upstream vs. downstream, in codons).
  - 3′ sensitivity and specificity, reported separately.
  - Calibration of posteriors, if computed.
- **Baselines**
  - Prodigal, via pyrodigal (Python bindings, same results).
  - GeneMarkS-2 (license terms may restrict use).
  - Balrog.
  - An **α-only** ablation (independent argmax per gene).
- **Splits**: if α/β are learned with supervision, hold out whole genomes,
  ideally whole phyla. Splitting by gene leaks per-genome RBS and codon
  statistics.

## Proposed first experiment

Isolate start selection from gene calling:

1. Fix stop codons from a reference with verified starts (E. coli first, then
   the archaeal sets).
2. For each gene, list candidate starts (ATG/GTG/TTG) back to the previous
   in-frame stop.
3. Compare:
   - **(a) α only**: independent argmax per gene;
   - **(b) α + β**: exact DP over neighboring genes, with β for overlap and
     distance;
   - **(c) Prodigal** (pyrodigal, default settings).
4. Report start accuracy stratified by GC content and RBS class.

If (a) ≈ (b), the interaction term isn't worth its complexity and the effort
should go into α. If (b) clearly beats (a), there is evidence for the pairwise
model and a baseline to extend.
