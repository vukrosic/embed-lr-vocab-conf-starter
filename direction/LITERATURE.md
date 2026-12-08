# Closest published work

Closest paper: Hayou and Liu 2025 (arXiv 2506.15025, Optimal Embedding Learning Rate in LLMs: The Effect of Vocabulary Size): theory plus Adam experiments up to 1B parameters; once the vocabulary is much larger than the width, the best embedding-to-hidden learning-rate ratio should grow like the square root of width instead of the width itself (muP).

Also close: Yang et al. 2022 muP (2203.03466), embedding learning rate fixed in width for Adam; Everett et al. 2024 (2407.05872), per-layer rate exponents across optimizers, fixed vocabulary; Tao et al. 2024 (2407.13623), best vocabulary size vs compute, no learning-rate study; Yu et al. 2025 (2502.01637), larger vocabularies give each row far fewer updates at a fixed token budget; Kunstner et al. 2024 (2402.19449), heavy-tailed token frequencies slow rare classes under gradient descent.

Gap this starter takes: a direct measured fit of the best embedding learning rate against vocabulary size (512-16384) at fixed width, with Muon on the hidden matrices and Adam on the embedding, at small scale; the closest paper gives a width rule and no rate-vs-vocabulary curve under Muon.

Verdict: PARTLY KNOWN (theory exists for Adam; no Muon measurement of the vocabulary trend).
