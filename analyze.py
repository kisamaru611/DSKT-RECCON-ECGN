import argparse, json, torch
from types import SimpleNamespace
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import get_data
from dataloader import DailyDialogRobertaDataset, collate_fn
from models.model import CLModel
p = argparse.ArgumentParser(); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
a = p.parse_args(); dev = 'cuda'
m = SimpleNamespace(bert_path='FacebookAI/roberta-base', model_size='base', n_layers=2,
                    num_attention_heads=1, dropout=0.1, pad_value=1, wp=2, wf=2, use_bn=False)
tok = AutoTokenizer.from_pretrained(m.bert_path)
ds = DailyDialogRobertaDataset('test', tok); raw = get_data.get_new_input_data('test')
model = CLModel(m, tok).to(dev); model.load_state_dict(torch.load(a.ckpt, map_location=dev)); model.eval()
rows = []
with torch.no_grad():
    for i, (ids, y, ym, emo, em) in enumerate(DataLoader(ds, batch_size=1, collate_fn=collate_fn)):
        with torch.autocast(device_type='cuda'):
            prob, um = model(ids.to(dev), emo.to(dev), em.to(dev))
        pr = prob[0][um[0].eq(1)].float().cpu().tolist(); g = y[0][ym[0].eq(1)].tolist()
        rows.append({'id': raw[i]['id'], 'prob': pr, 'gold': g, 'emo': ds.emotions[i],
                     'text': raw[i]['text'][-len(g):], 'spk': raw[i]['speaker'][-len(g):]})
json.dump(rows, open(a.out, 'w'))
