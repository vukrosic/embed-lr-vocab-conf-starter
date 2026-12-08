# Open questions

Each run takes 2-7 s on a laptop CPU. Get the data once (`python3 -I testbed/prepare_data.py --vocab 4096`, same for 512), then the base sweep, setting A (width 48, 200 steps) at vocabulary 4,096:

`for e in 0.01 0.02 0.04 0.08 0.16 0.32; do python3 testbed/train.py --data data/fineweb_v4096 --d 48 --layers 2 --heads 2 --seq 64 --batch 16 --steps 200 --lr 0.01 --head_lr 0.01 --sched wsd --decay 0.3 --eval_tokens 32768 --emb_lr $e --tag A_v4096_e$e --out runs/ideas.jsonl; done`

1. **Does the rise shrink in longer runs?** The row-count account says yes, but the companion run-length study (embed-lr-length) found the best embedding rate rising with run length when warmup is 5% of the run. Rerun the base sweep at vocabulary 512 and 4,096 with `--steps 800 --warmup_steps 10`, so only the row count changes. If the best rate at 4,096 stays 10 times the Muon rate, the row-count account does not carry across run lengths.
2. **Per-row rates.** Scale each embedding row's Adam step by 1/sqrt(its token count) with one global rate; if it matches the best global rate at every vocabulary, the vocabulary rule becomes unnecessary.
3. **Vocabulary 16,384 and 32,768** at width 32 and 150 steps (under 10 s): does the vocabulary^0.64 line continue or bend?
4. **Head rate tuned jointly.** Repeat the sweeps with the head at its own best (about 0.05); does the embedding exponent change?
5. **Tied embeddings.** With one shared matrix, the head's every-step gradient reaches rare rows; does the vocabulary trend disappear?
6. **Depth.** Repeat setting A with 4 and 6 layers; Muon's share of the loss changes but the row counts do not.
7. **A GPU check at 5-20M parameters** with the run bank, vocabulary 1,024 vs 8,192, three embedding rates each.
