# Research direction

- Question (one sentence): How does the best embedding learning rate change with vocabulary size, given that rare tokens get few updates?
- One-sentence result: The best embedding rate rises roughly as vocabulary^0.64 under Muon, and keeping it equal to the Muon rate costs nothing at 512 tokens and 0.11 loss at 8,192 tokens.
- Findings (numbers, runs, how they were checked): 112 new runs of 10 s or less (15 embedding-rate sweeps, 60k-1.8M parameters, plus a 10-run head-rate control). Per-setting exponents 0.74, 0.67, 0.51; pooled best rate vs median row count slope -0.58 (correlation -0.77); a 1/sqrt(row count) rule costs 0.012 loss on average vs 0.096 for one shared rate; the best head rate stays at 0.050-0.055. `runs/vocab_fit.json`, `runs/rules.json`, `./reproduce.sh` (8 runs).
- Who it is for (one sentence): anyone who changes the tokenizer of a small model trained with Muon and keeps the old learning rates.
- What is not shown yet: vocabulary 16,384 and above, runs longer than 300 steps, more than two layers, sizes above 2M parameters, a GPU check, a per-row (frequency-scaled) rate.
