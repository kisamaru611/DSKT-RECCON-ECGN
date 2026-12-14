#!/bin/bash
# Pre-compute emotion embeddings, then train (train.py itself runs seeds 1-4
# and reports mean/std, matching the paper).
python emo_emb.py
python train.py --wp 2 --wf 2 --fp16 --n_layers 2 --weight_decay 0.01
