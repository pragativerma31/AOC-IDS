# Unit tests for the numpy/sklearn components of tg_aoc.py (no PyTorch needed).
# Usage: python tests/test_components.py [path to repo root containing NSL_pre_data/ (default: repo root)]
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, where tg_aoc.py lives
import tg_aoc as T
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)

# 1) preprocessing on real NSL data
DATA_ROOT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1])
D = T.load_dataset('nsl', DATA_ROOT)
seed_idx, stream_idx = train_test_split(np.arange(len(D['ytr'])), test_size=0.8, random_state=5009)
pre = T.FrozenPreprocessor('seed_log').fit(D['Xtr'][seed_idx])
Xtr, Xte = pre.transform(D['Xtr']), pre.transform(D['Xte'])
c = D['cols'].index('dst_bytes'); s = D['cols'].index('src_bytes')
print('heavy cols:', int(pre.heavy.sum()), '| test dst_bytes range', Xte[:, c].min(), Xte[:, c].max(),
      '| train', Xtr[:, c].min(), Xtr[:, c].max())
pf = T.FrozenPreprocessor('perfile')
a, b = pf.transform(D['Xtr']), pf.transform(D['Xte'])
raw = 1000.0
print('perfile: raw dst_bytes=1000 ->', raw / D['Xtr'][:, c].max(), '(train) vs', raw / D['Xte'][:, c].max(), '(test)')
assert Xtr.dtype == np.float32 and not np.isnan(Xtr).any() and not np.isnan(Xte).any()

# 2) gmm numpy reference == sklearn
Z = rng.normal(size=(3000, 8)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
g = GaussianMixture(3, covariance_type='full', reg_covar=1e-4, random_state=0).fit(Z)
print('gmm logpdf max abs diff vs sklearn:', np.abs(T.gmm_logpdf_np(Z, g) - g.score_samples(Z)).max())

# 3) conformal p-values: weighted formula vs brute force, and class-conditional coverage
tri = T.ConformalTriage(0.05)
n = 4000
y_cal = rng.integers(0, 2, n)
def post(y):  # a noisy but informative posterior
    logit = np.where(y == 1, 1.5, -1.5) + rng.normal(0, 1.5, len(y))
    return 1 / (1 + np.exp(-logit))
tri.calibrate(post(y_cal), y_cal)
y_te = rng.integers(0, 2, 20000); p_te = post(y_te)
w_cal = rng.uniform(0.2, 3, n); w_te = rng.uniform(0.2, 3, 50)
p0, p1 = tri.pvalues(p_te[:50], w_te, w_cal)
# brute force
m1 = y_cal == 1; a_cal1 = tri.a_cal[m1]; wc1 = w_cal[m1]
bf = np.array([(wc1[a_cal1 >= -np.log(p)].sum() + w) / (wc1.sum() + w) for p, w in zip(p_te[:50], w_te)])
print('weighted p-value max abs diff vs brute force:', np.abs(bf - p1).max())
p0, p1 = tri.pvalues(p_te)
for cc in (0, 1):
    pv = p0 if cc == 0 else p1
    print(f'class {cc}: P(true label excluded) = {(pv[y_te == cc] <= 0.05).mean():.4f} (bound 0.05)')
st, lab, w = tri.decide(p0, p1)
acc = st == T.ACCEPT
for cc in (0, 1):
    print(f'class {cc}: admitted-wrong / class size = {((y_te == cc) & acc & (lab != cc)).sum() / (y_te == cc).sum():.4f}')
print('accept/quarantine/review =', [round(float((st == k).mean()), 3) for k in (0, 1, 2)],
      '| accepted precision =', round(float((lab[acc] == y_te[acc]).mean()), 4),
      '| plain argmax accuracy =', round(float(((p_te >= .5) == y_te).mean()), 4))
# ESS failure path
# ESS is scale-invariant, so each class needs one dominant weight for its ESS to collapse to ~1
w_deg = np.full(n, 1e-6); w_deg[np.flatnonzero(y_cal == 0)[0]] = 1.0; w_deg[np.flatnonzero(y_cal == 1)[0]] = 1.0
p0f, p1f = tri.pvalues(p_te[:10], None, w_deg)
print('ESS failure -> p-values forced to 1:', bool(np.all(p0f == 1) and np.all(p1f == 1)))
# and only the degenerate class is forced: a uniform-tiny class keeps its full ESS
w_one = np.full(n, 1e-6); w_one[np.flatnonzero(y_cal == 1)[0]] = 1.0
p0o, p1o = tri.pvalues(p_te[:10], None, w_one)
print('ESS failure is per class (class 0 not forced, class 1 forced):', bool((p0o < 1).any() and np.all(p1o == 1)))

# 4) drift monitor: AUC ~0.5 without shift, high with shift; weights
mon = T.DriftMonitor(T.Config(), 0)
R = rng.normal(size=(3000, 16)); Tn = rng.normal(size=(3000, 16)); Ts = rng.normal(0.4, 1, size=(3000, 16))
print('C2ST AUC no shift %.3f | shift %.3f' % (mon.auc(R, Tn), mon.auc(R, Ts)))
wr, wt = mon.ratio(R, Ts); print('ratio weights: ref mean %.2f, tgt mean %.2f, ESS(ref) %.0f' % (wr.mean(), wt.mean(), wr.sum()**2/(wr**2).sum()))

# 5) density head on synthetic multi-modal normal embeddings + logistic fusion; gauss2 head
def sph(c, k, s=0.15):
    v = c + rng.normal(0, s, (k, len(c))); return v / np.linalg.norm(v, axis=1, keepdims=True)
dim = 32
cents = [rng.normal(size=dim) for _ in range(3)]; cents = [x / np.linalg.norm(x) for x in cents]
att_c = rng.normal(size=dim); att_c /= np.linalg.norm(att_c)
def make(nn_, na_):
    en = np.vstack([sph(cents[i % 3], nn_ // 3) for i in range(3)] + [sph(att_c, na_, 0.4)])
    y = np.r_[np.zeros(3 * (nn_ // 3)), np.ones(na_)].astype(int)
    return dict(en=en, de=en + rng.normal(0, 0.02, en.shape), rec=rng.lognormal(-4, 0.5, len(y)) * (1 + y)), y
cfg = T.Config()
emb_n, yn = make(6000, 0); emb_f, yf = make(1500, 1500); emb_t, yt = make(3000, 3000)
h = T.DensityHead(cfg, 0).fit(emb_n, emb_f, yf)
pred, p = h.decide(emb_t)
print('density head: K =', h.k, '| acc %.4f | ece %.4f' % ((pred == yt).mean(), T.ece_score(p, yt)))
g2 = T.Gauss2Head().fit(emb_n, T.concat_emb(emb_n, emb_f), np.r_[yn, yf])
pred2, p2 = g2.decide(emb_t)
print('gauss2 head acc %.4f | ece %.4f' % ((pred2 == yt).mean(), T.ece_score(p2, yt)))

# 6) feature groups and batches
gr = T.feature_groups(D['cols'], 'nsl'); print('NSL groups:', len(gr), 'service cols', len(gr['service']), 'flag', len(gr['flag']))
yb = np.r_[np.zeros(900), np.ones(100)].astype(int)
bb = T.make_batches(yb, 128, True, rng); print('balanced batches:', len(bb), 'first batch class-1 share', yb[bb[0]].mean())
cfgp = T.build_config(['--dataset', 'unsw', '--preset', 'baseline']); print('baseline preset unsw:', cfgp.epoch0, cfgp.epoch1, cfgp.flip, cfgp.head, cfgp.gate, cfgp.relabel)
cfgt = T.build_config(['--preset', 'tgaoc', '--no_relabel', '--gate', 'all']); print('ablation cfg:', cfgt.gate, cfgt.relabel, cfgt.weighted)
