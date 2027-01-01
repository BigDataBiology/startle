# Design notes

How startle's model works, why it is built this way, and how it differs from
Prodigal's. [The full model](model.md) has every term as it is computed.

## The model

A candidate gene is a (start, stop) pair. startle gives each candidate a score α, a
log-likelihood ratio of "gene" against "not a gene", and each pair of neighbouring
genes a score β, and finds the set of genes with the highest total, exactly, by
dynamic programming. Every parameter is learned from the genome itself.

α adds up:

- **Coding potential**: a first-order Markov chain on codons, against a background
  of all six frames. A second, *stop-free* class covers genes of unusual
  composition, such as horizontally transferred ones: it asks only how unlikely
  the ORF's length without a stop is, given its own dinucleotides. The share of the
  two classes is learned.
- **Start codon**: how often ATG, GTG and TTG start genes, against how often they
  occur as the other candidate starts of the same ORFs.
- **Start context**: the 30 bp before the start codon and the 15 bp after it, base
  by base, against the same positions at the other candidates. The upstream part is a mixture
  of two learned classes, so a genome can have both Shine-Dalgarno and leaderless
  genes without a fixed motif.
- **Stop codon** and **gene length** (log-normal), as learned from the genes. A
  gene cut by a contig edge scores the probability of being at least as long as
  what is visible.
- **A gene prior** and a term for the intergenic bases the gene replaces, from the
  genome's own gene density.

β scores the distance between neighbours for each arrangement (same strand,
convergent, divergent): the sharp preference for 1 and 4 bp overlaps on the same
strand, the spacing within operons, and long overlaps through a learned
distribution of overlap lengths. Bases shared by two genes count once.

**Training** is hard EM: call genes, learn the parameters from the calls, repeat
until nothing changes (at most 20 rounds; usually fewer). Some details matter:

- The first call comes from a universal score of codon-position composition, not
  from the longest ORFs, which in GC-rich genomes can lie on the wrong strand.
- The coding model is trained on the first call's genes in every round, as well
  as on the current call. Otherwise it narrows to the typical genes, round after
  round, and loses the others.
- Start features are learned only from genes whose start is a clear choice, and
  the rival starts upstream and downstream of it count equally.

**Several contigs** are trained together. Contigs that do not match the rest
(plasmids, contamination) are then left out of the training and get parameters
of their own, shrunk towards the genome's.

**Short contigs** (`--meta`) cannot train a model. Each takes the bank model under
which its whole sequence is most likely, and adapts it to its own genes, as far as
the variation within that model's cluster allows (see [Model banks](banks.md)).

**The translation table** is chosen from whether coding continues past TGA (see
[Usage](usage.md#automatic-translation-table-selection-g-114)).

## Why a chain and not a general optimization

The first idea was a general quadratic problem over candidate starts. A chain over
genes is better:

- It keeps the one-dimensional structure. The general problem is NP-hard; the
  chain is solved exactly in near-linear time.
- "Neighbouring" depends on whether a gene in between is called, which fixed
  pairwise terms cannot express.
- One start per stop comes for free, and α can hold the coding evidence of the
  whole gene, not only of its start.
- Posteriors would be exact too, by the forward–backward algorithm.

Start errors come mostly from weak features, not from the optimizer: GC-rich
genomes, and genes without a Shine-Dalgarno site. So most of the work went into α.
Weights are learned for each genome, not fixed, as fixed ones are fragile across GC
content and initiation signals. Annotated starts are never used as truth: most of
them come from other gene finders.

## Reformulations: same problem or a different one?

The aim in `GOALS.md` is a sum of scores of candidate starts and of pairs of them,
`max Σ α_i x_i + Σ β_ij x_i x_j` over binary `x`. This is a quadratic binary
problem (QUBO). Going from that sum to "MRF" to "chain DP" involves three distinct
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

So Prodigal is effectively a first-order chain over genes with heuristics;
startle's is a first-order chain with exact DP and *learned* β.

### The "f r r" triple overlap

*From `dprog.c` on the `GoogleImport` branch; read, not run.*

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
which is rare and biologically implausible. startle ignores it. If it mattered,
the rightmost covered coordinate could be carried in the DP state, a narrow form
of second order.

## Prodigal's length and short-gene terms

*Read in Prodigal's source (`node.c`, the `GoogleImport`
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

startle has none of these rules: only a 90 bp minimum, a score above 0, and the
learned length distribution. Its coding score already holds the evidence of a long
stretch without a stop, so a length factor like Prodigal's would count it twice;
the stop-free class (above) does the work of Prodigal's floor.
