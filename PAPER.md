# Larger Vocabularies Need a Larger Embedding Learning Rate

## Abstract

When a language model has more distinct tokens, each token's embedding row is seen less often, and the embedding layer then wants a larger learning rate. We train small transformers with Muon on the hidden matrices and Adam on the embedding, and sweep the embedding learning rate at vocabularies from 512 to 8,192 tokens in three width and run-length settings. The best rate rises with vocabulary size, and at a fixed run length it follows how often a typical row is seen: a rule that scales the rate by one over the square root of that count is far closer to the best than one rate for every group. In two of the three settings, keeping the embedding rate equal to the Muon rate costs nothing at 512 tokens and 0.11 loss at 8,192 tokens. The output-head rate does not rise with vocabulary. Hayou and Liu (2025) derived how the embedding rate should scale with width once the vocabulary is large, for Adam alone; we add a measured vocabulary trend under Muon. Limits: under 2M parameters, two layers, single runs, CPU only.

![](figs/fig1_main.png)

**Figure 1.** The best embedding learning rate rises with vocabulary size. (a) Loss above the best run of each sweep against the embedding learning rate, width 48, 200 steps; stars mark the best value. At vocabulary 512 the Muon rate (0.01, dashed) is already best; at 8,192 it is 0.114 worse than the best. (b) Best embedding learning rate (parabola refit around the lowest run) against vocabulary size in three settings; the dashed line is one power law fitted to all 15 sweeps, rate proportional to vocabulary^0.64. Open markers: best value at the edge of the swept range.

## 1 Introduction

The embedding layer is a table with one row per token. A model with a vocabulary of 8,192 tokens has 8,192 rows, and a row changes only when its token appears in the batch. At a fixed number of training tokens, a larger vocabulary means each row is seen fewer times: in our 200-step runs the median row is seen 195 times at vocabulary 512 and 8 times at 8,192.

Most recipes set the embedding learning rate once, either equal to the main rate or by a width rule such as muP (Yang et al. 2022), and keep it when the vocabulary changes. Hayou and Liu (2025) showed that a large vocabulary changes the right width rule for Adam. Nobody, to our knowledge, has measured how the best embedding rate moves with the vocabulary itself under Muon.

We measure the best embedding learning rate at vocabularies of 512-8,192 tokens, with the output-head rate fixed. We find:

1. **The default costs more as the vocabulary grows.** Setting the embedding rate equal to the Muon rate costs nothing at 512 tokens and 0.11 loss at 8,192 tokens, in two settings (Section 3.1).
2. **The best rate rises roughly as vocabulary^0.64.** Per setting the exponent is 0.51-0.74; the optimum is flat, so single sweeps scatter (Section 3.2).
3. **Row counts track the rise across vocabularies at a fixed run length.** Pooled over three settings, the best rate falls as the median row count to the power -0.58, and a 1/sqrt(row count) rule anchored in each setting loses 8 times less loss than one shared rate. Across run lengths the row count does not set the rate (Section 3.3).
4. **The output head does not want the same rise.** Its best rate is 0.055 at 512 tokens and 0.050 at 8,192 (Section 3.4).

Who it is for: anyone who changes the tokenizer of a small model trained with Muon and keeps the old learning rates.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps, rate 0.01) updates the block matrices; Adam updates the embeddings, the output head (rate 0.01) and the norm gains. Text is FineWeb-Edu with BPE vocabularies of 512, 1,024, 2,048, 4,096 and 8,192 tokens. Two layers, batch 16, window 64 tokens, warmup-stable-decay schedule with the last 30% decaying to zero; validation loss on 32,768 held-out tokens.

**Settings.** A: width 48, 200 steps. B: width 32, 300 steps. C: width 96, 100 steps. Each sweep varies only the embedding rate, over 6-8 values from 0.0025 to 1.28 on a factor-2 grid.

**Runs.** 112 new runs of 10 s or less on a laptop CPU: 102 in 15 embedding-rate sweeps (60k-1.8M parameters, 0.10M-0.31M training tokens) and 10 in a head-rate control. Vocabulary 16,384 was left out because its runs took 10-11 s. Earlier runs on the same code tie the embedding and head rates together, so they cannot separate the two and are not used.

**Best value and cost.** For each sweep we take the lowest-loss rate and refine it with a parabola in log rate through its two neighbours. "Cost" of a rule is the loss at the rule's rate (interpolated in log rate) minus the lowest loss of the sweep. Run-to-run noise in these runs is about 0.02 loss.

**Row count.** The median number of times an embedding row is seen in a run: token frequencies from 20M training tokens, times the run's training tokens.

## 3 Results

| Vocabulary | A: width 48, 200 steps | B: width 32, 300 steps | C: width 96, 100 steps |
|---|---|---|---|
| 512 | 195 / 0.012 / 0.000 | 293 / 0.011 / 0.000 | 98 / 0.049 / 0.131 |
| 1,024 | 88 / 0.086 / 0.053 | 132 / 0.144 / 0.027 | 44 / 0.170 / 0.152 |
| 2,048 | 38 / 0.051 / 0.068 | 57 / 0.090 / 0.047 | 19 / 0.210 / 0.208 |
| 4,096 | 18 / 0.148 / 0.090 | 26 / 0.086 / 0.070 | 9 / 0.186 / 0.242 |
| 8,192 | 8 / 0.122 / 0.114 | 12 / 0.147 / 0.111 | 4 / 0.278 / 0.129 |

**Table 1.** Each cell: median row count / best embedding learning rate / cost of setting the embedding rate equal to the Muon rate (0.01). The best rate is 5-28 times the Muon rate wherever the median row is seen fewer than about 150 times.

### 3.1 The default costs more as the vocabulary grows

In settings A and B the cost of the shared rate climbs from 0 at 512 tokens to 0.114 and 0.111 at 8,192 tokens (Figure 2a), more than five times the noise. In setting C, the shortest run, even vocabulary 512 pays 0.131: with 100 steps the median row is seen only 98 times, fewer than at vocabulary 1,024 in setting A.

![](figs/fig2_cost.png)

**Figure 2.** (a) The loss lost by keeping the embedding rate at the Muon rate grows with vocabulary in all three settings; the short run C pays even at 512 tokens. (b) Control at width 48, 200 steps, embedding rate 0.01: the best output-head rate is the same at vocabulary 512 and 8,192, so the rise is specific to the embedding.

### 3.2 The best rate rises roughly as vocabulary^0.64

A power law fitted to all 15 sweeps gives rate proportional to vocabulary^0.64 (Figure 1b); per setting the exponent is 0.74 (A), 0.67 (B) and 0.51 (C). The optimum is flat: rates within a factor of 2 of the best are within about 0.03 loss of it at vocabularies of 2,048 and above (Figure 1a), so single sweeps scatter around the line. The clearest jump is from 512 to 1,024 tokens in settings A and B.

### 3.3 Row counts track the rise across vocabularies

Pooling all 15 sweeps, the log best rate against the log median row count has slope -0.58 (correlation -0.77), across three widths and three run lengths. This matches the idea that a rarely seen row needs a larger step to move the same distance. We score five published ways of setting the embedding rate on all 15 sweeps (Table 2). Rules anchored at one shared value lose 0.07-0.10 loss on average; rules that scale the rate with row count lose about 0.012. Within each setting the row count changes only through the vocabulary, and these rules are anchored in each setting, so the evidence is about vocabulary at a fixed run length. Across run lengths the row count does not predict the rate: a companion sweep from 25 to 400 steps at vocabularies 1,024 and 4,096, with warmup at 5% of the run, finds the best rate rising with run length, although longer runs show each row more often (slope 0.07 against log row count, 13 sweeps).

| Rule for the embedding rate | Mean cost | Cost at 8,192 tokens |
|---|---|---|
| One rate for every group (Liu et al. 2025) | 0.096 | 0.118 |
| Fixed in width, muP (Yang et al. 2022) | 0.084 | 0.101 |
| Ratio to hidden rate grows as sqrt(width) (Hayou and Liu 2025) | 0.073 | 0.098 |
| Rate grows as 1/sqrt(row count) (Adagrad-style; Kunstner et al. 2024) | 0.012 | 0.009 |
| Rate grows as 1/row count (equal total movement; Yu et al. 2025) | 0.013 | 0.031 |
| Rate grows as vocabulary^0.64, fitted here (in-sample) | 0.011 | 0.005 |

**Table 2.** Cost of each rule, loss above the best run of the sweep, averaged over 15 sweeps. Row-count rules are anchored at each setting's best rate at vocabulary 512; muP and the sqrt(width) rule are anchored at setting A, vocabulary 512.

### 3.4 Control: the output head does not want the same rise

A larger vocabulary also widens the output head, so the rise could be a general "bigger Adam layer, bigger rate" effect. At width 48, 200 steps and embedding rate 0.01, we sweep the head rate from 0.0025 to 0.08: the best head rate is 0.055 at 512 tokens and 0.050 at 8,192 (Figure 2b). The head sees every row's gradient at every step, so its update count does not fall with vocabulary.

## 4 Related work

Hayou and Liu (2025) is the closest paper: for Adam, once the vocabulary is much larger than the width, the best ratio of embedding to hidden rate should grow as the square root of width instead of the width itself (muP). They study the width rule; we measure the vocabulary trend under Muon at fixed width. Yang et al. (2022) set embedding rates by width with muP. Everett et al. (2024) measure per-layer rate exponents across optimizers at a fixed vocabulary. Tao et al. (2024) fit the best vocabulary size for a compute budget without studying rates. Yu et al. (2025) show that larger vocabularies leave most rows with few updates at a fixed token budget. Kunstner et al. (2024) show that heavy-tailed token frequencies slow the learning of rare classes. Muon (Jordan et al. 2024; Liu et al. 2025) is the hidden-layer optimizer here.

## 5 Limits and open questions

Models have 60k-1.8M parameters and two layers, all runs are single CPU runs with no GPU check, and runs last 100-300 steps. The optimum is flat, so each best value carries a factor-of-2 uncertainty. Vocabulary 16,384 is untested. The row-count rule should not be carried across run lengths: the companion sweep finds the best rate rising with length under a proportional warmup. Settings A-C change width and length together, and the best rate is not monotone in vocabulary within a setting (B: 0.144 at 1,024, 0.086 at 4,096). The head rate was fixed at 0.01, below its own best of about 0.05. Open questions are in direction/IDEAS.md.

## References

- Hayou, S. and Liu, L. Optimal embedding learning rate in LLMs: The effect of vocabulary size. arXiv:2506.15025, 2025.
- Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., and Gao, J. Tensor Programs V: Tuning large neural networks via zero-shot hyperparameter transfer. arXiv:2203.03466, 2022.
- Everett, K., Xiao, L., Wortsman, M., Alemi, A. A., Novak, R., Liu, P. J., Gur, I., Sohl-Dickstein, J., Kaelbling, L. P., Lee, J., and Pennington, J. Scaling exponents across parameterizations and optimizers. arXiv:2407.05872, 2024.
- Tao, C., Liu, Q., Dou, L., Muennighoff, N., Wan, Z., Luo, P., Lin, M., and Wong, N. Scaling laws with vocabulary: Larger models deserve larger vocabularies. arXiv:2407.13623, 2024.
- Yu, D., Cohen, E., Ghazi, B., Huang, Y., Kamath, P., Kumar, R., Liu, D., and Zhang, C. Scaling embedding layers in language models. arXiv:2502.01637, 2025.
- Kunstner, F., Yadav, R., Milligan, A., Schmidt, M., and Bietti, A. Heavy-tailed class imbalance and why Adam outperforms gradient descent on language models. arXiv:2402.19449, 2024.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
