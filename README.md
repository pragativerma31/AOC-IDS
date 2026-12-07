# AOC-IDS
This is the code for the paper: ["AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection"](https://ieeexplore.ieee.org/document/10621346/) (Infocom 2024)  
Xinchen Zhang, Running Zhao, Zhihan Jiang, Zhicong Sun, Yulong Ding, Edith C.H. Ngai, Shuang-hua Yang.

## Dependencies
The project is implemented using PyTorch and has been tested on the following hardware and software configuration:

- Ubuntu 20.04 Desktop
- NVIDIA GeForce RTX 3090 GPUs
- CUDA, version = 11.7
- PyTorch, version = 1.13.1
- Anaconda3

### Installation
To install the necessary libraries and dependencies, run the following command:
```bash
pip install -r requirements.txt
```

## Experiments
We tested the effectiveness of our proposed method on the NSL-KDD and UNSW-NB15 datasets. Preprocessed versions of these datasets are provided in this repository, allowing for immediate execution. The continuous attributes have been normalized, and categorical attributes have been one-hot encoded.

Here is an example of how to start training:
```bash
python online_training.py --dataset unsw --epochs 800 --epoch_1 1 --flip_percent 0.05 --sample_interval 2784
```

## TG-AOC: Trust-Gated AOC-IDS

`tg_aoc.py` adds a trust layer on top of AOC-IDS. It keeps the same network topology and replaces the
logic that turns embeddings into alarms and training labels:

- S0: leakage-safe preprocessing frozen on the labeled seed
- S1: weighted CRC loss (diagonal fixed) plus an optional reconstruction head
- S2: multi-prototype normal density with logistic fusion
- S3: C2ST drift monitor with density-ratio weights
- S4: weighted Mondrian conformal triage into ACCEPT / QUARANTINE / REVIEW
- S5: controlled pool re-labeling with no random flip
- S6: Integrated Gradients explanations for the REVIEW queue

`--preset baseline` reproduces the AOC-IDS decision logic in the same harness, so comparisons are like for like.

Conformal triage scores (`--score`, default `density` in `--preset tgaoc`):
- `density`: each class gets its own nonconformity score. "Normal" uses the normal-class density and "attack" uses an
  attack-class density, both fit on trusted samples. Each class is calibrated on its own score, so the p-values stay
  valid, and REVIEW (neither class fits) means far from both classes, i.e. novel.
- `posterior`: the original single score, `-log p(c|x)` from the fused posterior. Use it for the ablation.

Alarm and admission (defaults in `--preset tgaoc`):
- `--alarm oneclass`: raise an alarm when the normal class is excluded (normal-class p-value ≤ ε against held-out
  normals). The supervised fusion is not part of the alarm. Other options: `conformal` (posterior OR normal excluded)
  and `posterior` (fused posterior ≥ 0.5).
- `--normal_fit seed`: fit the normal density on seed normals only, so attacks wrongly accepted as normal cannot widen
  it. `accepted` also adds the accepted normals.
- `--admit_review`: train on REVIEW samples as attacks. Their normal p-value is ≤ ε, so a normal sample is mislabeled
  as an attack with probability ≤ ε. Turn it off with `--no_admit_review`.
- Results also report AUROC/AUPRC of the posterior (`auroc`, `auprc`) and of the normal-class score
  (`auroc_normal_score`, `auprc_normal_score`).

The density-ratio weights for weighted conformal are fitted against the newest chunk, which is the current target
distribution, and applied to every re-triaged pool sample. Fitting them against the whole pool kept them close to 1,
so the weighting never reacted to drift.

```bash
python tests/test_components.py                                          # numpy/sklearn component tests (no torch needed)
python tg_aoc.py --dataset nsl --preset tgaoc --seeds 1 --max_chunks 3   # smoke test
python tg_aoc.py --dataset nsl --protocol p1 --preset tgaoc              # full TG-AOC, 5 seeds
python tg_aoc.py --dataset nsl --protocol p1 --preset baseline           # AOC-IDS in the same harness
python tg_aoc.py --dataset unsw --protocol p2 --preset tgaoc --resume    # prequential-shift protocol; resume after interruption
```

Each run writes `config.json`, `results.json`, `summary.json`, `chunks_seed*.csv` and `review_ig_seed*.csv` to `tgaoc_runs/<tag>/`.
The tag encodes every switch, so the runs of an ablation ladder never overwrite each other.

### Kaggle

`TG_AOC_Kaggle.ipynb` contains only run commands. It clones this repository (branch `aoc-ids-TG`), runs the component
and smoke tests, then runs TG-AOC (`--preset tgaoc`) on NSL-KDD and UNSW-NB15 under P1 and P2 (5 seeds each).
Finally it runs `tools/summarize_runs.py` and zips `/kaggle/working/tgaoc_runs`.

Turn on GPU and Internet in the notebook settings, then Run All. Every command uses `--resume`. If a session ends,
attach the previous version's output as an input and run again: finished seeds are skipped.

`python tools/summarize_runs.py [out_dir]` also works locally. It writes the detection, safety and paired-test tables
plus per-chunk trace plots.

## Citation
If you find this code useful in your research, please cite:
```bibtex
@INPROCEEDINGS{zhang2024aoc,
  author={Zhang, Xinchen and Zhao, Running and Jiang, Zhihan and Sun, Zhicong and Ding, Yulong and Ngai, Edith C.H. and Yang, Shuang-Hua},
  booktitle={IEEE INFOCOM 2024 - IEEE Conference on Computer Communications}, 
  title={AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection}, 
  year={2024},
  volume={},
  number={},
  pages={581-590},
  keywords={Training;Decision making;Intrusion detection;Manuals;NSL-KDD;Feature extraction;Labeling;intrusion detection system;online learning;contrastive learning;Internet of Things},
  doi={10.1109/INFOCOM52122.2024.10621346}}
```


