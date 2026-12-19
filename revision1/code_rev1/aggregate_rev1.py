"""Aggregate the saved predictions of run_rev1.py into every table of the revised manuscript.
All metrics are computed from one set of saved per-fold predictions (.cache/rev1/*.npz)."""
import os, json, numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

W = os.environ.get('CS_WORKDIR', '..')
C = os.path.join(W, '.cache', 'rev1')
OUT = 'rev1_results'; os.makedirs(OUT, exist_ok=True)
meta = np.load(os.path.join(C, 'meta.npz'))
y15, wafer, lot, step = meta['y15'], meta['wafer'], meta['lot'], meta['step']
N = len(y15)
CATOF = np.array([0, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 5, 6])
NF = {'wafer': 5, 'random': 5, 'lot': 5, 'step': 4}
DGRID = np.round(np.arange(0, 0.51, 0.01), 2)
DREP = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
LAB = np.arange(1, 16)
RES = {}

def load(scheme, name, key='pred'):
    out = []
    for f in range(NF[scheme]):
        p = os.path.join(C, f'{scheme}__{f}__{name}.npz')
        if not os.path.exists(p): return None
        z = np.load(p)
        if key == 'pred': out.append(dict(idx=z['idx'].astype(int), pred=z['pred'].astype(int), conf=z['conf'].astype(float), secs=float(z['secs'])))
        else: out.append(dict(idx=z['idx'].astype(int), score=z['score'].astype(float)))
    return out

def metrics(yt, yp):
    P, Rc, F, S = precision_recall_fscore_support(yt, yp, labels=LAB, zero_division=0)
    pres = S > 0
    d = dict(acc=float((yt == yp).mean()), wprec=float((P * S).sum() / S.sum()), wf1=float((F * S).sum() / S.sum()),
             macro_f1=float(F[pres].mean()), min_f1=float(F[1:13][pres[1:13]].mean()))
    rt, rp = yt != 1, yp != 1
    d.update(fr_acc=float((rt == rp).mean()),
             false_prec=float(((~rp) & (~rt)).sum() / max((~rp).sum(), 1)), false_rec=float(((~rp) & (~rt)).sum() / max((~rt).sum(), 1)),
             real_prec=float((rp & rt).sum() / max(rp.sum(), 1)), real_rec=float((rp & rt).sum() / max(rt.sum(), 1)))
    ct, cp = CATOF[yt], CATOF[yp]
    cpres = [k for k in range(1, 7) if (ct == k).any()]
    d.update(cat_acc=float((ct == cp).mean()), cat_macro_f1=float(f1_score(ct, cp, labels=cpres, average='macro', zero_division=0)),
             real_acc=float((yp[rt] == yt[rt]).mean()) if rt.any() else float('nan'))
    return d, P, F, S

def ece(conf, corr, nb=15):
    idx = np.clip((conf * nb).astype(int), 0, nb - 1); e = 0.0
    for b in range(nb):
        m = idx == b
        if m.any(): e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)

def seen_part(r):
    s = y15[r['idx']] > 0
    return y15[r['idx']][s], r['pred'][s], r['conf'][s]

def n_defer(dd, n): return int(np.floor(dd * n + 1e-9))

def per_fold(scheme, name):
    runs = load(scheme, name)
    if runs is None: return None
    rows = []
    for r in runs:
        yt, yp, cf = seen_part(r)
        d, P, F, S = metrics(yt, yp); d['ece'] = ece(cf, yt == yp); d['f1_c'] = F.tolist(); d['secs'] = r['secs']
        o = np.argsort(cf, kind='stable'); n = len(o)
        cs = np.r_[np.cumsum((yt == yp)[o][::-1])[::-1], 0]
        d['sel'] = [float(cs[n_defer(dd, n)] / (n - n_defer(dd, n))) for dd in DGRID]
        rows.append(d)
    return rows

def summ(rows):
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], float)
        out[k] = v.mean(0).tolist() if v.ndim > 1 else [float(v.mean()), float(v.std(ddof=0))]
    out['acc_folds'] = [float(r['acc']) for r in rows]
    sel = np.array(out['sel']); hit = np.where(sel >= 0.93)[0]
    out['d093'] = float(DGRID[hit[0]]) if len(hit) else None
    return out

MAIN = ['OSSC-RF', 'XGB', 'LGBM', 'CS-RF', 'CASC-noRS', 'CASC-noRS-soft', 'TSCMC', 'TSCMC-soft']
ABL = ['OSSC-NN', 'OSMC-RF', 'OSMC-NN', 'SMOTE-RF', 'TWOSTEP-RF', 'TWOSTEP-RF-soft', 'TSCMC-NN', 'TSCMC-NN-soft']
PCAS = ['OSSC-RF-PCA', 'XGB-PCA', 'CASC-noRS-PCA', 'CASC-noRS-PCA-soft', 'TSCMC-PCA', 'TSCMC-PCA-soft']
R21 = [b + s for b in ['TSCMC', 'TSCMC-swap', 'TSCMC-smoteall', 'TSCMC-partial', 'TSCMC-hard'] for s in ('', '-soft')]
R22 = ['OSSC-RF', 'TOP5', 'TOP10', 'TOP15', 'TOP20', 'TOP25', 'SFM', 'LDA', 'PLS', 'OSSC-RF-PCA']

# ---------------------------------------------------------------- 1. tables per split scheme
RES['schemes'] = {}
for sch in NF:
    RES['schemes'][sch] = {}
    names = MAIN + (ABL + PCAS + R21 + R22 + ['XGB-STEP', 'OSSC-RF-STEP'] if sch == 'wafer' else [])
    for nm in dict.fromkeys(names):
        rows = per_fold(sch, nm)
        if rows is not None: RES['schemes'][sch][nm] = summ(rows)

# ---------------------------------------------------------------- 2. pooled out-of-fold class-wise metrics and confusion (wafer)
RES['classwise'] = {}; RES['confusion'] = {}; RES['leak_to_false'] = {}
for nm in ['OSSC-RF', 'XGB', 'CASC-noRS', 'CASC-noRS-soft', 'TSCMC', 'TSCMC-soft']:
    runs = load('wafer', nm)
    if runs is None: continue
    yt = np.concatenate([seen_part(r)[0] for r in runs]); yp = np.concatenate([seen_part(r)[1] for r in runs])
    P, Rc, F, S = precision_recall_fscore_support(yt, yp, labels=LAB, zero_division=0)
    RES['classwise'][nm] = dict(prec=P.tolist(), rec=Rc.tolist(), f1=F.tolist(), n=S.tolist())
    cm = pd.crosstab(pd.Categorical(yt, LAB), pd.Categorical(yp, LAB), dropna=False).values
    RES['confusion'][nm] = cm.tolist()
    RES['leak_to_false'][nm] = (cm[:, 0] / cm.sum(1)).tolist()

# ---------------------------------------------------------------- 3. non-deferred subset (closed set, R1-3)
def nondeferred(scheme, name):
    runs = load(scheme, name)
    if runs is None: return None
    acc = {dd: [] for dd in DREP}
    for r in runs:
        yt, yp, cf = seen_part(r); o = np.argsort(cf, kind='stable'); n = len(o)
        for dd in DREP:
            k = n_defer(dd, n); keep = o[k:]; dfr = o[:k]
            d, P, F, S = metrics(yt[keep], yp[keep])
            d['false_share_auto'] = float((yt[keep] == 1).mean())
            d['real_share_deferred'] = float((yt[dfr] != 1).mean()) if k else float('nan')
            d['real_deferred_frac'] = float((yt[dfr] != 1).sum() / (yt != 1).sum())
            d['f1_c'] = F.tolist()
            # class 6 in the automatically classified subset: true defects, predictions, correct (summed over folds below)
            d['c6'] = [float((yt[keep] == 6).sum()), float((yp[keep] == 6).sum()), float(((yt[keep] == 6) & (yp[keep] == 6)).sum())]
            acc[dd].append(d)
    res = {str(dd): {k: np.nanmean([x[k] for x in v], 0).tolist() for k in v[0]} for dd, v in acc.items()}
    for dd, v in acc.items(): res[str(dd)]['c6_sum'] = np.sum([x['c6'] for x in v], 0).astype(int).tolist()
    return res
RES['nondeferred'] = {}
for sch in ['wafer', 'random']:
    RES['nondeferred'][sch] = {nm: nondeferred(sch, nm) for nm in ['OSSC-RF', 'XGB', 'CASC-noRS', 'TSCMC', 'TSCMC-soft']}

# ---------------------------------------------------------------- 4. open set: the 54 excluded classes in the test folds (R1-2, R2-6)
FW = meta['fold_wafer']
def nested_cal(name, k):
    """Known-class confidences (or isolation-forest scores) used to set the threshold of outer wafer fold k: pooled over the
    inner validation folds j != k, each scored by the model trained without folds j and k (run_rev1_nested.py), so that no
    model that saw fold k contributes."""
    vals = []
    for j in range(5):
        if j == k: continue
        z = np.load(os.path.join(C, f'nested__{min(j, k)}{max(j, k)}__conf.npz')); idx = z['idx'].astype(int)
        vals.append(z[name].astype(float)[(FW[idx] == j) & (y15[idx] > 0)])
    return np.concatenate(vals)

def open_set(scheme, name, qiso=(0.0, 0.01, 0.05), calib='nested'):
    runs = load(scheme, name); iso = load(scheme, 'iforest', key='score')
    if runs is None or iso is None: return None
    out = []
    for k, (r, s) in enumerate(zip(runs, iso)):
        assert (r['idx'] == s['idx']).all()
        if calib == 'nested':                      # thresholds independent of the outer test fold (main analysis)
            conf_o, iso_o = nested_cal(name, k), nested_cal('iforest', k)
        else:                                      # 'other_folds': out-of-fold predictions of the other folds (first revision draft)
            others = [j for j in range(len(runs)) if j != k]
            conf_o = np.concatenate([runs[j]['conf'][y15[runs[j]['idx']] > 0] for j in others])
            iso_o = np.concatenate([iso[j]['score'][y15[iso[j]['idx']] > 0] for j in others])
        yt = y15[r['idx']]; un = yt == 0; corr = (r['pred'] == yt) & ~un
        row = dict(n=int(len(yt)), unseen_frac=float(un.mean()),
                   auroc_conf=float(roc_auc_score(un, -r['conf'])), auroc_iso=float(roc_auc_score(un, -s['score'])),
                   conf_unseen_med=float(np.median(r['conf'][un])), conf_seen_med=float(np.median(r['conf'][~un])))
        for q in qiso:
            ti = np.quantile(iso_o, q) if q > 0 else -np.inf
            for dd in DREP:
                tc = np.quantile(conf_o, dd) if dd > 0 else -np.inf
                dfr = (r['conf'] < tc) | (s['score'] < ti); auto = ~dfr
                row[f'q{q}_d{dd}'] = dict(review=float(dfr.mean()), review_seen=float(dfr[~un].mean()), capture_unseen=float(dfr[un].mean()),
                                         acc_auto_all=float(corr[auto].mean()), acc_auto_seen=float(corr[auto & ~un].mean()),
                                         unseen_in_auto=float(un[auto].mean()))
        out.append(row)
    agg = {}
    for key in out[0]:
        if isinstance(out[0][key], dict): agg[key] = {m: float(np.mean([o[key][m] for o in out])) for m in out[0][key]}
        else: agg[key] = float(np.mean([o[key] for o in out]))
    return agg
OSM = ['OSSC-RF', 'XGB', 'CASC-noRS', 'TSCMC', 'TSCMC-soft']
RES['open_set'] = {'wafer': {nm: open_set('wafer', nm) for nm in OSM}}
RES['open_set_prev'] = {'wafer': {nm: open_set('wafer', nm, calib='other_folds') for nm in OSM}}   # for the response letter only

# (risk-weighted deferral is computed from full probabilities in aggregate_rev1_probs.py)
cnt = np.bincount(y15[y15 > 0], minlength=16).astype(float)

# ---------------------------------------------------------------- 6. data facts, VIF, PCA components, permutation importance
FEAT = json.load(open(os.path.join(C, 'features.json')))
df = pd.read_csv(os.environ.get('IADC_DATA', 'SAMPLE_Total.csv'), low_memory=False)
df = df[df['Col0'].notna()].reset_index(drop=True)
for c in ['Col9', 'Col15', 'Col49']:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace("'", '', regex=False).str.strip().replace('Classification not attempted', '0'), errors='coerce')
X = df[FEAT].astype(float).values
Rm = np.corrcoef(X, rowvar=False); vif = np.diag(np.linalg.inv(Rm))
RES['vif'] = dict(zip([f'var{i+1}' for i in range(len(FEAT))], vif.tolist()))
ncomp = []
fid = meta['fold_wafer']
for f in range(5):
    tr = np.where((fid != f) & (y15 > 0))[0]
    ncomp.append(int(PCA(n_components=0.95, svd_solver='full').fit(StandardScaler().fit_transform(X[tr])).n_components_))
RES['pca_ncomp_wafer'] = ncomp
pis = [np.load(os.path.join(C, f'wafer__{f}__permimp.npz')) for f in range(5) if os.path.exists(os.path.join(C, f'wafer__{f}__permimp.npz'))]
if pis:
    pm = np.mean([p['mean'] for p in pis], 0); ps = np.std([p['mean'] for p in pis], 0); imp = np.mean([p['impurity'] for p in pis], 0)
    o = np.argsort(-pm); pos = np.clip(pm, 0, None)
    RES['perm'] = dict(order=[f'var{i+1}' for i in o], mean=pm[o].tolist(), sd_over_folds=ps[o].tolist(), cols=[FEAT[i] for i in o],
                       top5_share=float(pos[o[:5]].sum() / pos.sum()), top10_share=float(pos[o[:10]].sum() / pos.sum()),
                       impurity_order=[f'var{i+1}' for i in np.argsort(-imp)], n_folds=len(pis))
RES['step_class'] = {str(int(s)): np.bincount(y15[step == s], minlength=16).astype(int).tolist() for s in np.unique(step)}
# reliability-diagram bins (wafer and random, known classes) for Supplementary Fig. S7
RES['reliability'] = {}
for sch in ['wafer', 'random']:
    RES['reliability'][sch] = {}
    for nm in ['OSSC-RF', 'XGB', 'TSCMC', 'TSCMC-soft']:
        runs = load(sch, nm)
        if runs is None: continue
        cf = np.concatenate([seen_part(r)[2] for r in runs]); co = np.concatenate([(seen_part(r)[0] == seen_part(r)[1]) for r in runs])
        b = np.clip((cf * 15).astype(int), 0, 14)
        RES['reliability'][sch][nm] = dict(n=[int((b == k).sum()) for k in range(15)], conf=[float(cf[b == k].mean()) if (b == k).any() else None for k in range(15)],
                                          acc=[float(co[b == k].mean()) if (b == k).any() else None for k in range(15)])
# open-set curves over a fine grid of nominal deferral (Fig. 7b)
RES['open_curve'] = {}
for nm in ['XGB']:
    runs = load('wafer', nm)
    grid = np.round(np.arange(0, 0.41, 0.01), 2); rev, cap, accall, accseen = [], [], [], []
    cal = [nested_cal(nm, k) for k in range(len(runs))]
    for dd in grid:
        rr, cc, aa, ss = [], [], [], []
        for k, r in enumerate(runs):
            tc = np.quantile(cal[k], dd) if dd > 0 else -np.inf
            yt = y15[r['idx']]; un = yt == 0; dfr = r['conf'] < tc; corr = (r['pred'] == yt) & ~un
            rr.append(dfr.mean()); cc.append(dfr[un].mean()); aa.append(corr[~dfr].mean()); ss.append(corr[~dfr & ~un].mean())
        rev.append(float(np.mean(rr))); cap.append(float(np.mean(cc))); accall.append(float(np.mean(aa))); accseen.append(float(np.mean(ss)))
    hit = [i for i, a in enumerate(accall) if a >= 0.93]
    RES['open_curve'][nm] = dict(d=grid.tolist(), review=rev, capture=cap, acc_auto_all=accall, acc_auto_seen=accseen,
                                 d093=float(grid[hit[0]]) if hit else None, review093=rev[hit[0]] if hit else None,
                                 capture093=cap[hit[0]] if hit else None, acc093=accall[hit[0]] if hit else None)
# inspection-step transfer: accuracy of predicting 'false' for every known-class defect of the held-out step
RES['step_baseline'] = {}
for k, r in enumerate(load('step', 'XGB')):
    yt, yp, _ = seen_part(r); s = int(np.unique(step[r['idx']])[0])
    RES['step_baseline'][str(s)] = dict(all_false=float((yt == 1).mean()), xgb=float((yt == yp).mean()), n=int(len(yt)))
RES['step_baseline']['mean_all_false'] = float(np.mean([v['all_false'] for v in RES['step_baseline'].values()]))
sizes = pd.Series(wafer).value_counts()
wpl = pd.DataFrame({'lot': lot, 'wafer': wafer}).drop_duplicates().groupby('lot').size()   # wafers per lot proxy
RES['data'] = dict(n=int(N), seen=int((y15 > 0).sum()), unseen=int((y15 == 0).sum()), n_wafers=int(wafer.max() + 1), n_lots=int(lot.max() + 1),
                   wafer_size_median=float(sizes.median()), wafer_size_q1=float(sizes.quantile(.25)), wafer_size_q3=float(sizes.quantile(.75)),
                   wafers_per_lot_median=float(wpl.median()), wafers_per_lot_max=int(wpl.max()),
                   step_sizes={str(k): int(v) for k, v in pd.Series(step).value_counts().sort_index().items()}, class_counts=cnt.astype(int).tolist(),
                   test_sizes={s: [int((meta['fold_' + s] == f).sum()) for f in range(NF[s])] for s in NF})
json.dump(RES, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
print('saved', os.path.join(OUT, 'summary.json'))
