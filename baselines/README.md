# Baselines: rules for setting the embedding learning rate

Score on this pack's test: loss above the best run of each sweep when the embedding learning rate is set by the rule, averaged over the 15 sweeps (vocabulary 512-8,192, three width and run-length settings). Computed by `analysis/embed_vocab.py` into `runs/rules.json`.

| # | Method or rule | Source | What it predicts | How to score it here | Score |
|---|---|---|---|---|---|
| 1 | One rate for every group | Liu et al. 2025 (arXiv:2502.16982) | embedding rate = Muon rate, flat in vocabulary | rate 0.01 in every sweep | 0.096 mean, 0.118 at 8,192 |
| 2 | muP, embedding rate fixed in width | Yang et al. 2022 (arXiv:2203.03466) | one embedding rate for all widths and vocabularies | anchored at setting A, vocabulary 512 | 0.084 mean, 0.101 at 8,192 |
| 3 | Embedding/hidden ratio grows as sqrt(width) | Hayou and Liu 2025 (arXiv:2506.15025) | rate scales with sqrt(width), flat in vocabulary | anchored at setting A, vocabulary 512 | 0.073 mean, 0.098 at 8,192 |
| 4 | Per-row rate as 1/sqrt(row count), Adagrad-style | Kunstner et al. 2024 (arXiv:2402.19449) | rate grows as the median row is seen less | anchored per setting at vocabulary 512 | 0.012 mean, 0.009 at 8,192 |
| 5 | Per-row rate as 1/row count, equal total movement | Yu et al. 2025 (arXiv:2502.01637) | rate inversely proportional to median row count | anchored per setting at vocabulary 512 | 0.013 mean, 0.031 at 8,192 |
| | rate as vocabulary^0.64 (this pack, in-sample fit) | runs/vocab_fit.json | | anchored per setting at vocabulary 512 | 0.011 mean, 0.005 at 8,192 |
