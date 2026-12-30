# Startle

A gene predictor for microbial genomes that improves on Prodigal

It is designed around the following optimization problem:

\max \sum_i x_i * \alpha_i + \sum_{i,j} x_i * x_j * \beta_{i,j}
s.t.
\x_i \in {0, 1} for all i


where \alpha_i represents the score for each potential start site based on factors such as ribosome binding site strength, codon usage (consider that each start defines a stop), and upstream regulatory elements. \beta_{i,j} accounts for interactions between different start sites (e.g., overlapping ORFs, distance between start sites).

For a set of \alpha and \beta values, the result is given by maximizing the objective function. \alpha and \beta can be learned from data and/or fit in an EM (Expectation-Maximization) framework, where the model iteratively updates the parameters based on observed data to improve the scoring of potential start sites.

# Notes on startle as a gene predictor

- It should be deterministic, so that the same input will always produce the same outputs
- It should aim for as few magic constants as possible and instead aim for self-training as much as possible
- It should have a few different modes:
  - [x] single genomes and MAGs (`startle predict`)
  - [x] metagenomic contigs (`--meta`)
  - [ ] simple modes like fna2faa (and fq2faa) that just do translations of nucleotide sequences to amino acid sequences
  - [ ] a --fast-optimistic mode that is faster but potentially less accurate, where the errors are mostly false positives and longer-than-real ORFs. The intended usage is for tools that will then use the results as inputs to homology searches
  - [ ] a smorfs mode (accepting that its false positive rate will go higher)

# Notes on startle as a tool

- [x] Use a subcommand structure for different modes of operation (e.g., `startle predict`, `startle translate`, `startle smorfs`)
- [x] It should be able to produce output in Prodigal-compatible ways so that it can be dropped in as a replacement (but always identify itself as startle)
- [x] It should be able to read and write compressed outputs (gzip/bzip/xz/zstd)
- [ ] It should be able to handle directories of input files (like checkM does)
- [ ] It should be very robust in large-scale use: one odd input must not stop a run, but anything unusual should be flagged aggressively (the flags exist; runs over many genomes do not)
- [ ] It should have bindings for Python (and potentially other languages)
- [ ] It should have a WASM version so we can run it in the browser
