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

# 7) per-class (density) nonconformity scores in the conformal triage
print('\n--- per-class nonconformity scores ---')
# posterior input still gives the old scores exactly
pp = rng.uniform(0.01, 0.99, 50)
print('posterior path unchanged:', bool(np.allclose(T._as_scores(pp), np.c_[-np.log(1 - pp), -np.log(pp)])))
# synthetic class-specific scores: a_c small for class c, large for the other; "novel" = large for both
def scores_for(y, novel=False):
    a0 = np.where(y == 0, rng.normal(0, 1, len(y)), rng.normal(4, 1, len(y)))
    a1 = np.where(y == 1, rng.normal(0, 1, len(y)), rng.normal(4, 1, len(y)))
    if novel:
        a0, a1 = rng.normal(6, 1, len(y)), rng.normal(6, 1, len(y))
    return np.c_[a0, a1]
y_c = rng.integers(0, 2, 4000); S_c = scores_for(y_c)
tri2 = T.ConformalTriage(0.05).calibrate(S_c, y_c)
y_t = rng.integers(0, 2, 20000); S_t = scores_for(y_t)
q0, q1 = tri2.pvalues(S_t)
for cc in (0, 1):
    pv = q0 if cc == 0 else q1
    print(f'class {cc}: P(true label excluded) = {(pv[y_t == cc] <= 0.05).mean():.4f} (bound 0.05)')
wc2 = rng.uniform(0.2, 3, 4000); wt2 = rng.uniform(0.2, 3, 30)
_, q1w = tri2.pvalues(S_t[:30], wt2, wc2)
m1 = y_c == 1
bf2 = np.array([(wc2[m1][S_c[m1, 1] >= a].sum() + w) / (wc2[m1].sum() + w) for a, w in zip(S_t[:30, 1], wt2)])
print('2-D weighted p-value max abs diff vs brute force:', np.abs(bf2 - q1w).max())
stn, _, _ = tri2.decide(*tri2.pvalues(scores_for(np.zeros(2000, int), novel=True)))
print('novel points (far from both classes) -> REVIEW share: %.3f' % (stn == T.REVIEW).mean())

# DensityHead.class_scores on synthetic embeddings: known normals, known attacks, and an unseen cluster
h3 = T.DensityHead(cfg, 0).fit(emb_n, emb_f, yf, emb_attack=T.subset_emb(emb_f, yf == 1))
emb_c3, y_c3 = make(1500, 1500)
tri3 = T.ConformalTriage(0.05).calibrate(h3.class_scores(emb_c3), y_c3)
st3, lab3, _ = tri3.decide(*tri3.pvalues(h3.class_scores(emb_t)))
acc3 = st3 == T.ACCEPT
print('density scores: accept %.3f | accepted-label precision %.4f | REVIEW share %.3f'
      % (acc3.mean(), (lab3[acc3] == yt[acc3]).mean(), (st3 == T.REVIEW).mean()))
nov_c = rng.normal(size=dim); nov_c /= np.linalg.norm(nov_c)
nov = sph(nov_c, 1000, 0.15); emb_nov = dict(en=nov, de=nov + rng.normal(0, 0.02, nov.shape), rec=rng.lognormal(-4, 0.5, len(nov)) * 1.5)
stn3, _, _ = tri3.decide(*tri3.pvalues(h3.class_scores(emb_nov)))
tri3p = T.ConformalTriage(0.05).calibrate(h3.decide(emb_c3)[1], y_c3)
stp3, _, _ = tri3p.decide(*tri3p.pvalues(h3.decide(emb_nov)[1]))
print('unseen cluster -> REVIEW share: density scores %.3f | posterior scores %.3f (ACCEPT %.3f)'
      % ((stn3 == T.REVIEW).mean(), (stp3 == T.REVIEW).mean(), (stp3 == T.ACCEPT).mean()))
try:
    T.DensityHead(cfg, 0).fit(emb_n, emb_f, yf).class_scores(emb_t); print('class_scores without attack density: no error (BAD)')
except RuntimeError:
    print('class_scores without attack density raises: True')

# 8) drift weights fitted on the newest chunk, applied to the re-triaged pool
print('\n--- drift weights: target = newest chunk ---')
pool_old = rng.normal(size=(20000, 16)); chunk_new = rng.normal(0.6, 1, size=(2000, 16))
pool = np.vstack([pool_old, chunk_new])
wr_bad, _ = mon.ratio(R, pool)                         # old behaviour: target = whole pool
wr_ok, wq_ok = mon.ratio(R, chunk_new, query=pool)     # fixed: target = newest chunk
ess = lambda w: w.sum() ** 2 / (w ** 2).sum()
print('ESS of calibration weights (n=%d): target=whole pool %.0f | target=newest chunk %.0f'
      % (len(R), ess(wr_bad), ess(wr_ok)))
print('query weights: old-pool mean %.2f, new-chunk mean %.2f (new-chunk-like points should weigh more)'
      % (wq_ok[:20000].mean(), wq_ok[20000:].mean()))
wr_n, wq_n = mon.ratio(R, rng.normal(size=(2000, 16)), query=pool_old)
print('no shift: calibration ESS %.0f of %d, query weight mean %.2f (~1)' % (ess(wr_n), len(R), wq_n.mean()))
cfgs = T.build_config(['--preset', 'tgaoc']); cfgb = T.build_config(['--preset', 'baseline'])
cfgg = T.build_config(['--preset', 'tgaoc', '--head', 'gauss2'])
print('score switch: tgaoc', cfgs.score, '| baseline', cfgb.score, '| tgaoc+gauss2 falls back to', cfgg.score,
      '| tag', T.run_tag(cfgs).split('_')[-1])

# 9) admitting REVIEW as attacks; one-class alarm false-alarm rate; flags
print('\n--- admit REVIEW / one-class alarm ---')
y_mix = np.r_[np.zeros(3000, int), np.ones(3000, int), np.full(2000, 1)]      # last 2000 = novel attacks
S_mix = np.vstack([scores_for(np.zeros(3000, int)), scores_for(np.ones(3000, int)),
                   scores_for(np.zeros(2000, int), novel=True)])
pm0, pm1 = tri2.pvalues(S_mix)
st_a, adm_a, lab_a, w_a = tri2.admission(pm0, pm1, admit_review=False)
st_b, adm_b, lab_b, w_b = tri2.admission(pm0, pm1, admit_review=True)
nov = slice(6000, 8000)
print('novel attacks admitted: without %.3f | with admit_review %.3f (labeled attack: %.3f)'
      % (adm_a[nov].mean(), adm_b[nov].mean(), (lab_b[nov][adm_b[nov]] == 1).mean()))
print('ACCEPT decisions unchanged by admit_review:', bool(np.array_equal(adm_a, adm_b & (st_b == T.ACCEPT))))
nrm = slice(0, 3000)
print('normals admitted as attack (bound eps=0.05): %.4f' % ((adm_b[nrm]) & (lab_b[nrm] == 1)).mean())
print('REVIEW weights in [0, 1]:', bool(((w_b[st_b == T.REVIEW] >= 0) & (w_b[st_b == T.REVIEW] <= 1)).all()))
# one-class alarm = normal class excluded: false-alarm rate on fresh normals ~ eps
alarm_fa = (tri2.pvalues(scores_for(np.zeros(20000, int)))[0] <= 0.05).mean()
alarm_novel = (tri2.pvalues(scores_for(np.zeros(2000, int), novel=True))[0] <= 0.05).mean()
print('one-class alarm: false-alarm rate on normals %.4f (target <= 0.05) | detection of novel attacks %.3f'
      % (alarm_fa, alarm_novel))
cfg_d = T.build_config(['--preset', 'tgaoc'])
print('tgaoc defaults: alarm', cfg_d.alarm, '| normal_fit', cfg_d.normal_fit, '| admit_review', cfg_d.admit_review,
      '| score', cfg_d.score)
try:
    T.build_config(['--preset', 'baseline', '--alarm', 'oneclass']); print('oneclass without density: no error (BAD)')
except SystemExit:
    print('oneclass alarm without density scores refused: True')
print('flip gate disables admit_review:', not T.build_config(['--preset', 'tgaoc', '--gate', 'flip']).admit_review)
m_ = T.detection_metrics(np.r_[0, 0, 1, 1], np.r_[0, 1, 1, 1], np.r_[.1, .6, .7, .9], s_normal=np.r_[1., 3., 2., 4.])
print('metrics include auroc/auprc:', round(m_['auroc'], 3), round(m_['auprc'], 3), round(m_['auroc_normal_score'], 3))
