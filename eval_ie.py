import argparse, contextlib, os, shutil
import numpy as np, torch
from types import SimpleNamespace
from sklearn.metrics import f1_score, precision_recall_fscore_support as prf
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import get_data
from dataloader import DailyDialogRobertaDataset, collate_fn
from models.model import CLModel

EXTRA_MAP = {'frustrated': 'angrily','excited': 'happily'}

p = argparse.ArgumentParser()
p.add_argument('--seeds', default='1,2,3,4'); p.add_argument('--ckpt_dir', default='./save_dicts')
p.add_argument('--fp16', action='store_true'); a = p.parse_args()
def log(*x): print(*x, flush=True)

get_data.EMOTION_TO_ADVERB.update(EXTRA_MAP)

D = './data/original_annotation/'
shutil.copy(D + 'iemocap_test.json', D + 'dailydialog_ie.json')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
margs = SimpleNamespace(bert_path='FacebookAI/roberta-base', model_size='base', n_layers=2,
                        num_attention_heads=1, dropout=0.1, pad_value=1, wp=2, wf=2, use_bn=False)
tok = AutoTokenizer.from_pretrained(margs.bert_path)
loaders = {s: DataLoader(DailyDialogRobertaDataset(s, tok), batch_size=1, collate_fn=collate_fn)
           for s in ['test', 'ie']}

def evaluate(model, loader):
    model.eval(); P, L = [], []
    with torch.no_grad():
        for batch in loader:
            ids, y, ymask, emo, emask = [t.to(dev) for t in batch]
            ctx = torch.autocast(device_type=dev) if a.fp16 else contextlib.nullcontext()
            with ctx: prob, umask = model(ids, emo, emask)
            prob = torch.masked_select(prob.float(), umask.eq(1)); y = torch.masked_select(y, ymask.eq(1))
            P.append(torch.gt(prob.view(-1), 0.5).long().cpu().numpy()); L.append(y.view(-1).cpu().numpy())
    P, L = np.concatenate(P), np.concatenate(L)
    f = f1_score(L, P, average=None, labels=[0, 1]) * 100
    pr, rc, _, _ = prf(L, P, labels=[0, 1], zero_division=0)
    return f[0], f[1], f1_score(L, P, average='macro') * 100, pr, rc, P.mean(), L.mean()

res = {s: [] for s in loaders}
for seed in [int(x) for x in a.seeds.split(',')]:
    path = f'{a.ckpt_dir}/best_model_{seed}.pkl'
    if not os.path.exists(path): log('THIEU', path); continue
    model = CLModel(margs, tok).to(dev); model.load_state_dict(torch.load(path, map_location=dev))
    for s, ld in loaders.items():
        neg, pos, mac, pr, rc, pp, gp = evaluate(model, ld); res[s].append((neg, pos, mac))
        log(f"seed {seed} [{s}] neg {neg:.2f} pos {pos:.2f} macro {mac:.2f}")
        log(f"   prec neg/pos {pr[0]:.3f}/{pr[1]:.3f}  recall neg/pos {rc[0]:.3f}/{rc[1]:.3f}  "
            f"pred_pos_rate {pp:.3f}  gold_pos_rate {gp:.3f}")
for s, r in res.items():
    r = np.array(r)
    log(f"[{s}] mean±std  neg {r[:,0].mean():.2f}±{r[:,0].std():.2f}  pos {r[:,1].mean():.2f}±{r[:,1].std():.2f}  macro {r[:,2].mean():.2f}±{r[:,2].std():.2f}")
