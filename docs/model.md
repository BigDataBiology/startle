# The full model

Every term of startle's default model (`--model default`, `Features::full()`), as
the code computes it. [Design notes](design-notes.md) explains why it is built this
way.

All logarithms are natural, so scores are in nats. `#x` is a count, and
`lse(a, b) = ln(eᵃ + eᵇ)`. Example values are those of the last training round on
*E. coli* K-12.

## 1. Candidates

- Both strands are cut into stop-to-stop ORFs. Starts are ATG, GTG and TTG. Stops are
  TAA, TAG and TGA (table 11), or TAA and TAG (tables 4 and 25).
- A contig edge, or a run of at least 50 ambiguous bases, leaves an ORF *open* at that
  end. Contigs are linear.
- Each start of an ORF gives one candidate gene. An ORF open at its 5′ end gives
  both the partial gene from the edge and its internal start candidates, so the
  model chooses between a 5′-truncated gene and an internal start behind a
  stop-free 5′ leader.
- Candidates are at least 90 bp long, stop codon included.

## 2. Objective

A call is a chain of genes `g₁, g₂, …` in contig order, and startle returns the one
with the highest

```
Σᵢ α(gᵢ) + Σᵢ [ β(gᵢ, gᵢ₊₁) − shared(gᵢ, gᵢ₊₁) ]
```

- `α` is a gene's own score, a log-likelihood ratio of gene against intergenic
  sequence. Only candidates with `α > 0` enter.
- `β` scores two consecutive genes by arrangement and distance.
- `shared` takes off what two overlapping genes would otherwise count twice.
- The only hard rule is that, of two consecutive genes, neither lies within the other.

The maximum is exact, by dynamic programming over the candidates sorted by right end:

```
F(g) = α(g) + max( 0, max over h before g of [ F(h) + β(h, g) − shared(h, g) ] )
```

## 3. Gene score α

For a complete gene of `L` codons (stop excluded) and `bp = 3L + 3` bases:

```
α = ln(q/2) − bp · ln(1 − q)        gene prior, intergenic bases replaced
  + S_coding                        codons
  + w_start(codon) + w_present      start codon
  + w_context                       45 bases around the start codon
  + w_stop(codon)                   stop codon
  + ln P(L)                         length
```

### 3.1 Gene prior

`I` is the mean distance between consecutive genes that do not overlap (at least 1 bp),
and `q = 1 / (1 + I)`: intergenic stretches are geometric, and end at each base with
probability `q`. The ½ is for the two strands.

*E. coli*: `I` = 176 bp, `ln(q/2)` = −5.87, and +0.0057 per base.

### 3.2 Coding potential

A mixture of two classes, typical and stop-free, with share `π` of the typical one:

```
S_coding = lse( ln π + S_typ ,  ln(1 − π) + S_free )
```

**Typical.** A first-order Markov chain on the codons `c₁ … c_L`, coding against
background:

```
S_typ = ln[ P_cod(c₁) / P_bg(c₁) ] + Σⱼ ln[ P_cod(cⱼ₊₁ | cⱼ) / P_bg(cⱼ₊₁ | cⱼ) ]
```

Both chains come from hexamer counts with one pseudocount per hexamer:
`P(c) = Σ_d (#cd + 1) / (#all + 4096)` and `P(d | c) = (#cd + 1) / Σ_e (#ce + 1)`.
Background counts are the hexamers at every position of both strands. A codon with an
ambiguous base, and transitions to and from it, score 0.

**Stop-free.** For genes of unusual composition. It uses only the absence of stops,
given the ORF's own composition:

```
S_free = −L · ln(1 − p_stop) + ln[ P_bg(stop) / p_loc(stop) ]

p_loc(xyz) = p(x) · p(y | x) · p(z | y)
p_stop     = Σ p_loc(s) over the stop codons s of the table
```

- `p(x)` and `p(y | x)` are the base and dinucleotide frequencies of the whole ORF
  (from the previous stop, not from the gene's start), smoothed with 4 pseudo-counts
  distributed as in the genome.
- The second term makes this class score its stop codon against the local background
  too: added to `w_stop`, `P_bg` cancels. It is 0 without a stop codon.

**Share π.** EM on the complete genes at least as long as the median, both classes
fixed, `S_free` without its second term, and half a pseudo-count per class. `π` is kept
at 0.5 or above, and is 0.999 with fewer than 20 complete genes. *E. coli*: 0.959.

### 3.3 Start codon

```
w_start(t) = ln[ P(t | chosen start) / ( ½ P(t | rivals upstream) + ½ P(t | rivals downstream) ) ]
w_present  = −ln[ P_cod(ATG) + P_cod(GTG) + P_cod(TTG) ]
```

Rivals are the other candidate starts of the same ORF. Each distribution has one
pseudocount per codon. `w_present` is the same for every gene with a start codon.

*E. coli*: ATG +0.93, GTG −1.60, TTG −2.86, and `w_present` +2.69.

### 3.4 Start context

The 30 bases before the start codon (`u`) and the 15 after it (`v`), each position
independent:

```
w_context = lse over k = 1, 2 of { ln ρₖ + Σᵢ ln[ Pₖ,ᵢ(uᵢ) / Qᵢ(uᵢ) ] }  +  Σⱼ ln[ Pⱼ(vⱼ) / Qⱼ(vⱼ) ]
```

- `Q` is, as for start codons, the average of the upstream and the downstream rivals.
- The upstream part is a mixture of two classes with shares `ρₖ`. They are fitted by
  EM (at most 30 iterations) on the chosen starts, which are first split in half by
  their score under a single class.
- There is one pseudocount per base and position, and one per class. Bases off the
  contig or ambiguous score 0.

*E. coli*: class shares 0.57 and 0.43.

### 3.5 Stop codon

```
w_stop(s) = ln[ P(s | genes) / P_bg(s) ]
```

with one pseudocount per stop codon. `P_bg(s)` is among all codons, so this also
includes the evidence that there is a stop at all. *E. coli*: TAA +3.77, TGA +2.77,
TAG +2.52.

### 3.6 Length

`ln L` is normal with mean `μ` and standard deviation `σ` (maximum likelihood on the
complete genes, `σ ≥ 0.1`), so

```
ln P(L) = −½ ((ln L − μ) / σ)² − ln(σ √(2π)) − ln L
```

*E. coli*: median 265 codons, `σ` = 0.64.

### 3.7 Partial genes

A gene cut by a contig edge keeps the terms that its visible part can support: the gene
prior, the per-base term and the coding potential. `L` is then the number of visible
codons, and the other terms change:

| Gene runs off | Start terms (3.3, 3.4) | Stop term | Length term |
|---|---|---|---|
| nothing (complete) | yes | yes | `ln P(length = L)` |
| 3′ edge | yes | no | `ln P(length ≥ L)` |
| 5′ edge | no | yes | `ln P(length ≥ L)` |
| both | no | no | `ln E[max(length − L, 0)]` |

Why the length term differs:

- **3′ edge**: the gene starts inside the contig, so all that is known is that it is at
  least `L` codons long.
- **5′ edge**: a gene that covers the edge is more likely to be a long one, and the cut
  can fall anywhere in it. These two factors of the mean gene length cancel, which
  leaves the same `P(length ≥ L)`.
- **Both**: the expected number of positions at which a gene could span the contig.

| *E. coli* length term | 100 codons | 265 codons |
|---|---|---|
| Complete | −6.2 | −6.1 |
| One edge | −0.1 | −0.7 |
| Both edges | +5.4 | +4.7 |

So a partial gene gains 5 to 6 nats per missing end, about what the evidence it cannot
have is worth (an ATG start +3.6 plus its context, a stop +2.5 to +3.8): being cut is
not penalized in itself.

Other rules:

- The visible part must be at least 90 bp long and `α` positive, and `β` applies, as for
  any gene.
- An ORF open at its 5′ end emits both the 5′-partial gene from the edge and its
  internal start candidates (section 1). Under the semi-Markov model, a genuine
  5′ cut beats internal starts via `ln P(length ≥ L)` plus the upstream coding
  score, while a gene starting shortly inside the contig behind non-coding
  sequence can win via its start codon and upstream context.
- Training learns the coding, start, stop and length terms from complete genes only.
  Adapting a model to one contig (sections 7 and 8) also counts the visible codons of
  partial genes, and the start or stop they have.
- With `-c`, ORFs without a stop are dropped, and those open at the 5′ end use their
  internal starts.

## 4. Consecutive genes: β and shared bases

`β(a, d)` depends on the arrangement `a` (tandem; convergent → ←; divergent ← →) and
on the distance `d`, the number of bases between the genes, negative if they overlap.
It is the log ratio of the observed pairs to those expected with no structure, minus
its mean `m` over the observed pairs.

**What is expected.** With `f` and `r` the shares of genes on each strand (one
pseudocount each), `p_tandem = f² + r²` and `p_convergent = p_divergent = f·r`.
Distances are geometric with mean `I`.

**Apart (`d ≥ 0`).** Bins are 0, then 10 bp wide from 1 to 299, then one for all
`d ≥ 300`. For a bin from `lo` up to, not including, `hi`, and `N` pairs in all:

```
β = ln[ (n_bin + 1) / (N · p_a · ((1−q)^lo − (1−q)^hi) + 1) ] − m
```

**Overlapping by `o = −d` bases.** No bins and no limit:

```
β    = ln[ (V_a + 1) · P_a(o) / (N · p_a · q) ] − m
P_a(o) = ( max(n_o − 1, 0) + c_a · G(o) ) / ( V_a − 1 + c_a )
```

- `V_a` is the number of overlaps in arrangement `a`, and `n_o` those of length `o`.
- `G` is a mixture of two geometric distributions, fitted by EM to the overlaps of all
  arrangements together.
- `c_a` maximizes the leave-one-out likelihood of the counts, on a grid from e⁻⁴ to
  e²⁰ in steps of 0.1 in `ln c`.
- The −1 keeps a pair called once from being evidence for itself in the next round.

| *E. coli* β | −100 | −20 | −4 | −1 | 10 | 100 | ≥ 300 |
|---|---|---|---|---|---|---|---|
| Tandem | −13.35 | −0.74 | +2.75 | +2.25 | +0.73 | −0.24 | −0.63 |
| Convergent | −10.16 | −3.91 | +1.27 | −0.51 | −0.80 | −1.21 | −1.54 |
| Divergent | −12.76 | −6.51 | −3.83 | −3.11 | −4.41 | −0.87 | −0.23 |

**Shared bases.** For two genes overlapping by `o` bases:

```
shared = −o · ln(1 − q) + max( 0, min(Δ_left, Δ_right) )
```

`Δ` is how much a gene's `S_coding` drops without the overlapped codons (a partly
covered codon counts as covered).

## 5. Training

Hard EM on the whole genome, all contigs pooled. Each round estimates the parameters
from the previous call and then calls again. It ends when the call does not change, or
after 20 rounds.

**Seed.** The longest candidate of each ORF, if at least 300 bp, scored by codon
position. `GCᵢ` is the GC fraction at codon position `i`, `RYᵢ` the purine minus
pyrimidine fraction there, `GC` the mean of the three, and `n` the number of codons:

```
n · [ max(0, (GC₁ + GC₃)/2 − GC₂) + (RY₁ + RY₃)/2 + (2·GC − 1)(GC₃ − GC₁) ]
```

The seed is the best-scoring set of positive candidates overlapping by at most 60 bp.
If that gives fewer than 20 genes, it is the longest ORFs taken greedily instead.

**What each round uses:**

| | Round 1 | Round 2 | Round 3 on |
|---|---|---|---|
| Coding chain, `π` | learned | learned | learned |
| All other terms of α, and β | 0 | learned | learned |
| Overlap limit when calling | 60 bp | none | none |
| Shared bases taken off | no | yes | yes |

- **Coding chain**: counted on the seed's genes and on the previous call's, so a gene in
  both counts twice. Complete genes only.
- **Start codon and context**: learned only from genes whose start beat every rival of
  its ORF by at least 2 nats in the previous round.
- **Round 2's overlaps** come from a call limited to 60 bp. So `G` is fitted as
  truncated there, `V_a` is corrected for the unseen overlaps, and lengths above 60 take
  `G` itself.
- **Too little data**: with fewer than 20 complete genes, or 20 non-overlapping pairs,
  the gene prior, per-base, stop and `w_present` terms are 0. The start, context and
  length terms are then centred on their mean over the training genes, and the length
  term is 0 below 20 genes. `β` is 0, with the 60 bp limit, below 20 pairs.

The score in the GFF is `α` under the model of the last round.

## 6. Translation table (`-g 11,4`, the default)

The genome is first called with table 11. Then the in-frame stretch after a codon is
scored with the typical chain, up to the next TAA or TAG, skipping TGA. Coding
*continues* if the score is positive. This is counted per contig after three kinds of
codon:

- TGA ends of genes: the question;
- TAA and TAG ends: how a real stop behaves;
- internal TGG codons, up to the gene's own stop: how a TGA read as Trp behaves.

Each control gives a contig's rate of continuing a prior
`Beta(1 + κr, 1 + κ(1 − r))`, with `r` the control's pooled rate, updated by the
contig's own control counts. `κ` is integrated out over its posterior (prior uniform on
`2 / (2 + κ)`). The contig's TGA ends are then beta-binomial. Three models are compared
by marginal likelihood:

- **table 11**: every contig's TGA ends behave like TAA and TAG ends;
- **table 4**: every contig's behave like TGG;
- **mixed**: each contig is table 4 with probability `ψ`, uniform on (0, 1) and
  integrated out.

The best one wins, and ties go to table 11. Mixed takes the table of the majority of the
bases, and the genome is flagged. If the table is 4, the genome is trained and called
again with it.

## 7. Several contigs

After training, each contig is compared with the rest (the *host*).

**Evidence.** For a vector of counts `x`, the log Bayes factor of "its own composition",
`x ~ DirMult(1, …, 1)`, against "the host's", `x ~ DirMult(A · p_host)`. `A` is the
host's own variation within contigs, estimated by moments on blocks of about the
contig's length. There are three kinds of counts: canonical 4-mers, codons of genes, and
clear start codons with their 30 upstream bases. The contig's Bayes factor is the mean
of those available.

**Posterior.** The share of discordant contigs is uniform and integrated out. Host
composition and posteriors are iterated up to 6 times, keeping the host at half of the
bases or more. A contig is discordant if its posterior is above ½.

**If any contig is discordant:**

1. The host model is retrained without them, for up to 3 rounds, if the host has at
   least half of the bases and 20 complete genes.
2. Each discordant contig with a complete gene is called again with a model of its own,
   for up to 5 rounds: the host's parameters as a prior, plus the contig's counts.

**Strength of that prior**, in effective observations, from how far the contig is from
the host beyond sampling noise:

```
A = H / V − 1,    H = 1 − Σ p_host²,    V = Σ (x/n − p_host)² − H/n
```

There is one `A` for codon transitions, one for start codons and one for the context.
Length has the analogous normal form, `var_host / ((μ_contig − μ_host)² − var_host/n)`,
which also sets the strength for stop codons and β. Each is between 1 and the host's own
number of observations, and is that number if `V ≤ 0`. `π` stays the host's.

## 8. Metagenomic mode (`--meta`)

There is no training from a seed. Each contig `x`, of `n` bases, takes the bank model
`M` with the highest

```
ln[ I / (I + G) ] + n · ln(1 − q) + ln P_bg(x | M) + score of the best call under M
```

`G` is the model's mean gene length in bp, and `ln P_bg` the background codon chain
averaged over the six frames. Models of different translation tables compete directly.

For speed, only models within a GC window of the contig are tried (the bank's own
window, else 0.12; always at least one model per table), and of those the 8 per table
with the best first three terms.

If the call has a complete gene, the model is adapted to the contig as in section 7, for
up to 3 rounds. The prior's strength is then the bank's: it comes from the variation
between the genomes pooled into that model, each of which counts as 1,000 genes.

## 9. Given stops (`--stops`)

Each given stop gets its start of highest `α`, whatever the score. There is no minimum
length, and no `β` or overlap handling. Training is as in section 5, from the most
upstream start of each stop, without the seed in later rounds.

## 10. Fixed values

Everything else is learned. The model's own constants are:

| Value | Where |
|---|---|
| 90 bp | shortest gene |
| 50 | ambiguous bases that count as a contig edge |
| 30 and 15 bp | start context before and after the codon |
| 2 | upstream context classes |
| 2 nats | margin for a start to be learned from |
| 4 | pseudo-counts on an ORF's own composition |
| 300 bp | distance beyond which β is constant |
| 10 bp | width of β's distance bins |
| 300 bp, 60 bp | shortest seed gene; overlap limit in the seed and round 1 |
| 20 | genes or pairs needed to learn length, gene prior and β |
| 1 (½ for `π`) | pseudocounts |

The rest are limits on iterations, fallbacks for tiny inputs, grid sizes, and the block
sizes of section 7. `docs/model-history.md` has the effect of changing many of them.
