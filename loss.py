import torch
import torch.nn as nn


class MaskedBCELoss(nn.Module):
    """BCE over the valid (non-padding) utterance positions only."""

    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCELoss(reduction='mean')

    def forward(self, label, logits, label_mask, utt_mask, device):
        label = torch.masked_select(label.float(), label_mask.eq(1))
        logits = torch.masked_select(logits, utt_mask.eq(1))
        return self.loss_fn(logits.squeeze().to(device), label.float().to(device))
