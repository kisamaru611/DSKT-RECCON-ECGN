import re, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
text = open(sys.argv[1], encoding='utf-8', errors='ignore').read()
rows = []
for b in text.split('Test Scores:')[1:]:
    m = re.search(r'F1@Best Valid F1: \[(?:np\.float64\()?([\d.]+)', b)
    n = re.search(r'\n\s*neg\s+[\d.]+\s+[\d.]+\s+([\d.]+)', b)   # báo cáo đầu = epoch valid tốt nhất
    p = re.search(r'\n\s*pos\s+[\d.]+\s+[\d.]+\s+([\d.]+)', b)
    rows.append((float(n.group(1))*100, float(p.group(1))*100, float(m.group(1))))
r = np.array(rows)
for i, x in enumerate(r, 1): print(f"seed {i}: neg {x[0]:.2f} pos {x[1]:.2f} macro {x[2]:.2f}")
mu, sd = r.mean(0), r.std(0)
print(f"MEAN±STD neg {mu[0]:.2f}±{sd[0]:.2f} pos {mu[1]:.2f}±{sd[1]:.2f} macro {mu[2]:.2f}±{sd[2]:.2f}")
print("LaTeX:", " & ".join(f"{a:.2f}$\\pm${b:.2f}" for a, b in zip(mu, sd)))
ep = re.findall(r'epoch: (\d+), train_loss: ([\d.]+), fscore: \[([\d.]+)\], valid_loss: [\d.]+, '
                r'fscore: \[([\d.]+)\], test_loss: [\d.]+, fscore: \[([\d.]+)\]', text)
runs = []
for e in ep:
    if e[0] == '1': runs.append([])
    runs[-1].append([float(v) for v in e[2:]])
fig, ax = plt.subplots(1, len(runs), figsize=(4*len(runs), 3), sharey=True)
for k, (a, run) in enumerate(zip(np.atleast_1d(ax), runs), 1):
    run = np.array(run); a.plot(run[:,0], label='train'); a.plot(run[:,1], label='valid'); a.plot(run[:,2], label='test')
    a.set_title(f'seed {k}'); a.set_xlabel('epoch'); a.set_ylabel('macro F1')
np.atleast_1d(ax)[0].legend(); plt.tight_layout(); plt.savefig('curves.png', dpi=200)