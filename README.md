<!-- starter-top:start -->
# Larger Vocabularies Need a Larger Embedding Learning Rate

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 8 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** How does the best embedding learning rate change with vocabulary size, given that rare tokens get few updates?

**Result:** The best embedding rate rises roughly as vocabulary^0.64 under Muon, and keeping it equal to the Muon rate costs nothing at 512 tokens and 0.11 loss at 8,192 tokens.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/embed-lr-vocab-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/embed-lr-vocab-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/embed-lr-vocab-conf-starter
cd embed-lr-vocab-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each run takes 2-7 s on a laptop CPU. Get the data once (`python3 -I testbed/prepare_data.py --vocab 4096`, same for 512), then the base sweep, setting A (width 48, 200 steps) at vocabulary 4,096:

`for e in 0.01 0.02 0.04 0.08 0.16 0.32; do python3 testbed/train.py --data data/fineweb_v4096 --d 48 --layers 2 --heads 2 --seq 64 --batch 16 --steps 200 --lr 0.01 --head_lr 0.01 --sched wsd --decay 0.3 --eval_tokens 32768 --emb_lr $e --tag A_v4096_e$e --out runs/ideas.jsonl; done`

**Does the rise shrink in longer runs?** The row-count account says yes, but the companion run-length study (embed-lr-length) found the best embedding rate rising with run length when warmup is 5% of the run. Rerun the base sweep at vocabulary 512 and 4,096 with `--steps 800 --warmup_steps 10`, so only the row count changes. If the best rate at 4,096 stays 10 times the Muon rate, the row-count account does not carry across run lengths.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Larger Vocabularies Need a Larger Embedding Learning Rate".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter with environment, code, experiments and direction by Vuk Rosić.

Finding: under Muon at small scale, the best embedding learning rate rises roughly as vocabulary^0.64; in two of three settings, keeping it equal to the Muon rate costs nothing at 512 tokens and 0.11 loss at 8,192 tokens. The best rate follows how often a typical embedding row is seen. Paper: `PAPER.pdf`. Rerun the main comparison: `./reproduce.sh` (8 runs of 2-9 s).

## What is inside

| Path | What it is |
|---|---|
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head), Muon on block matrices and Adam on embeddings, norms and head, cosine / constant / WSD schedules, optional planted facts with a recall probe. Each run appends one JSON row. |
| `data/` | FineWeb-Edu token files, built by `testbed/prepare_data.py` (see `data/README.md`). |
| `direction/` | The research direction: `DIRECTION.md`, `IDEAS.md`, `LITERATURE.md`. |
| `baselines/` | The 5 current best methods for the direction and how to run or score them. |
| `runs/`, `analysis/`, `figs/` | Run rows, analysis scripts, figures. |
| `PAPER.md` | Source of the paper. `paper/build_pdf.py` turns it into `PAPER.pdf`, a two-column ICML preprint ready for arXiv, plus the arXiv source package `paper-conf/arxiv-source.tar.gz`. The PDF is the paper; there is no HTML version. |
| `reproduce.sh` | Reruns the main table. |

## Quick start

```bash
pip install -r requirements-train.txt
python3 -I testbed/prepare_data.py --vocab 8192
python3 testbed/train.py --data data/fineweb_v8192 --d 48 --layers 2 --heads 2 --seq 64 --batch 16 --steps 200 --lr 0.01 --head_lr 0.01 --emb_lr 0.16 --sched wsd --decay 0.3 --tag first
python3 analysis/token_counts.py 102400 204800 307200 && python3 analysis/embed_vocab.py
```

A width-48, 200-step run takes 2-7 s on an M-series Mac, depending on vocabulary size.

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"   # PAPER.md -> PAPER.pdf + paper-conf/arxiv-source.tar.gz
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
