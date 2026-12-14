"""Pre-compute RoBERTa embeddings for the 7 emotion adverbs (+ 1 padding row).

Run once before training; the output initializes the emotion node embeddings
in models/model.py.
"""
import os
import warnings

import torch
from transformers import pipeline

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

save_dir = "./emo_embeddings"
save_path = os.path.join(save_dir, "emotion_embeddings.pt")

DD_emos = [
    "happily",
    "neutrally",
    "angrily",
    "sadly",
    "fearfully",
    "surprisingly",
    "disgustedly",
]

feature_extractor = pipeline("feature-extraction", framework="pt", model="FacebookAI/roberta-base")

embeddings = []
with torch.no_grad():
    for emo in DD_emos:
        emb = feature_extractor(emo, return_tensors="pt")[0].mean(axis=0)
        embeddings.append(emb.unsqueeze(0))
    embeddings = torch.cat(embeddings, dim=0)
    padding = torch.zeros(1, embeddings.shape[-1])
    embeddings = torch.cat([embeddings, padding], dim=0)

os.makedirs(save_dir, exist_ok=True)
torch.save(embeddings, save_path)
print(f"Embeddings saved to {save_path}")
