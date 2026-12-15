A gene predictor for microbial genomes that improves on Prodigal

It is designed around the following optimization problem:

\max \sum_i x_i * \alpha_i + \sum_{i,j} x_i * x_j * \beta_{i,j}
s.t.
\x_i \in {0, 1} for all i


where \alpha_i represents the score for each potential start site based on factors such as ribosome binding site strength, codon usage (consider that each start defines a stop), and upstream regulatory elements. \beta_{i,j} accounts for interactions between different start sites (e.g., overlapping ORFs, distance between start sites).

For a set of \alpha and \beta values, the result is given by maximizing the objective function. \alpha and \beta can be learned from data and/or fit in an EM (Expectation-Maximization) framework, where the model iteratively updates the parameters based on observed data to improve the scoring of potential start sites.



