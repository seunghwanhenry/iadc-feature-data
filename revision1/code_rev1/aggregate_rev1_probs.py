"""Revision 1, part 2: analyses that need full probabilities (wafer folds).
(a) routing rules for the cascades (R2-3), (b) expected-severity deferral (R2-4), (c) an explicit 'other' class (R1-2, R2-6)."""
import os, json, numpy as np
from sklearn.metrics import precision_recall_fscore_support

W = os.environ.get('CS_WORKDIR', '..')
C = os.path.join(W, '.cache', 'rev1')
OUT = 'rev1_results'; os.makedirs(OUT, exist_ok=True)
meta = np.load(os.path.join(C, 'meta.npz')); y15 = meta['y15']
CATOF = np.array([0, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 5, 6])
CAT_CLASSES = {2: [2, 3, 4, 5, 6], 3: [7, 8, 9, 10, 11], 4: [12, 13], 5: [14], 6: [15]}
LAB = np.arange(1, 16); DREP = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
R2 = {}

def basic(yt, yp):
    P, Rc, F, S = precision_recall_fscore_support(yt, yp, labels=LAB, zero_division=0)
    rt, rp = yt != 1, yp != 1
    return dict(acc=float((yt == yp).mean()), min_f1=float(F[1:13].mean()), macro_f1=float(F.mean()),
                false_prec=float(((~rp) & (~rt)).sum() / max((~rp).sum(), 1)), real_rec=float((rp & rt).sum() / rt.sum()),
                real_acc=float((yp[rt] == yt[rt]).mean()), leak14=float((yp[yt == 14] == 1).mean()),
                leak9=float((yp[yt == 9] == 1).mean()), leak12=float((yp[yt == 12] == 1).mean()))

def stages(name, f):
    z = np.load(os.path.join(C, f'wafer__{f}__{name}__stages.npz'))
    return z['idx'].astype(int), z['p_real'].astype(float), z['P2'].astype(float), z['cats2'].astype(int), {k: (z[f'P3_{k}'].astype(float), z[f'cls3_{k}'].astype(int)) for k in (2, 3, 4)}

def route(p_real, P2, cats2, P3, t):
    n = len(p_real); pred = np.ones(n, int); conf = np.where(p_real >= t, p_real, 1 - p_real); real = p_real >= t
    jc = P2.argmax(1); cat = cats2[jc]; conf[real] *= P2.max(1)[real]
    for k in (5, 6): pred[real & (cat == k)] = CAT_CLASSES[k][0]
    for k in (2, 3, 4):
        sel = real & (cat == k); Pk, ck = P3[k]; pred[sel] = ck[Pk.argmax(1)][sel]; conf[sel] *= Pk.max(1)[sel]
    return pred, conf

def soft(p_real, P2, cats2, P3):
    n = len(p_real); S = np.zeros((n, 15)); S[:, 0] = 1 - p_real
    for j, k in enumerate(cats2):
        w = p_real * P2[:, j]
        if k in (5, 6): S[:, CAT_CLASSES[k][0] - 1] += w
        else:
            Pk, ck = P3[k]; S[:, ck - 1] += w[:, None] * Pk
    return S

# (a) routing rules
R2['routing'] = {}
for name in ['TSCMC', 'CASC-noRS']:
    if not all(os.path.exists(os.path.join(C, f'wafer__{f}__{name}__stages.npz')) for f in range(5)): continue
    rows = {}
    for f in range(5):
        idx, p_real, P2, cats2, P3 = stages(name, f); s = y15[idx] > 0; yt = y15[idx][s]
        old = np.load(os.path.join(C, f'wafer__{f}__{name}.npz'))
        for t in [0.5, 0.4, 0.3, 0.2]:
            pred, conf = route(p_real, P2, cats2, P3, t)
            if t == 0.5: assert (pred == old['pred']).all(), 'hard routing does not reproduce saved predictions'
            rows.setdefault(f'hard_t{t}', []).append(basic(yt, pred[s]))
        S = soft(p_real, P2, cats2, P3); rows.setdefault('soft_argmax', []).append(basic(yt, S.argmax(1)[s] + 1))
        # soft routing with the decision 'real' taken from the marginal of the real side, then the most probable real class
        sp = np.where(p_real >= 0.5, S[:, 1:].argmax(1) + 2, 1); rows.setdefault('soft_realfirst', []).append(basic(yt, sp[s]))
    R2['routing'][name] = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))] for m in v[0]} for k, v in rows.items()}

# (b) expected-severity deferral with full probabilities
# severity by category (index = category id: 1 false, 2 scratch, 3 bridge, 4 pattern bad, 5 void, 6 ring-shaped particle),
# from the manufacturer's ranking of yield impact: bridge > scratch > ring-shaped particle > void > pattern bad > false.
SEV = np.array([0, 1, 5, 6, 2, 3, 4])            # linear in rank (1..6)
SEVEXP = 2.0 ** (SEV - 1); SEVEXP[0] = 0         # geometric in rank (1, 2, 4, ..., 32): sensitivity variant
FW = meta['fold_wafer']
def rarity(f):
    """Rarity factor 1 + log10(n_1 / n_c) from the class counts of the training folds of wafer fold f only."""
    cnt = np.bincount(y15[(FW != f) & (y15 > 0)], minlength=16).astype(float)
    assert (cnt[1:] > 0).all()
    r = np.ones(16); r[1:] = 1 + np.log10(cnt[1] / cnt[1:]); return r
WT = {'sev': np.r_[0, SEV[CATOF[1:]]].astype(float), 'sevexp': np.r_[0, SEVEXP[CATOF[1:]]].astype(float)}
def weights(pol, f):
    if pol == 'sevrar': return np.r_[0, SEV[CATOF[1:]] * rarity(f)[1:]].astype(float)
    return WT[pol]
HIGH = [3, 2]                                     # the two most severe categories: bridge and scratch
def probs(model, f):
    if model == 'XGB':
        z = np.load(os.path.join(C, f'wafer__{f}__XGB__proba.npz')); return z['idx'].astype(int), z['P'].astype(float)
    idx, p_real, P2, cats2, P3 = stages(model, f); return idx, soft(p_real, P2, cats2, P3)
R2['risk'] = {}
for model in ['XGB', 'TSCMC']:
    if not all(os.path.exists(os.path.join(C, f'wafer__{f}__{"XGB__proba" if model == "XGB" else model + "__stages"}.npz')) for f in range(5)): continue
    res = {}; byclass = {}
    for f in range(5):
        idx, P = probs(model, f); s = y15[idx] > 0; yt = y15[idx][s]; P = P[s]; yp = P.argmax(1) + 1; n = len(yt)
        crit = np.isin(CATOF[yt], HIGH); bridge = CATOF[yt] == 3; real = yt != 1
        for pol in ['global', 'sev', 'sevexp', 'sevrar']:
            if pol == 'global': risk = 1 - P.max(1)
            else:
                w = weights(pol, f)[1:]; risk = (P * w).sum(1) - P[np.arange(n), yp - 1] * w[yp - 1]   # expected weight of the true class when the prediction is wrong
            o = np.argsort(-risk, kind='stable')
            for dd in DREP:
                k = int(np.floor(dd * n + 1e-9)); dfr = np.zeros(n, bool); dfr[o[:k]] = True; auto = ~dfr; err = auto & (yt != yp)
                res.setdefault(pol, {}).setdefault(str(dd), []).append(dict(
                    acc_auto=float((yt[auto] == yp[auto]).mean()), sev_err=float(WT['sev'][yt[err]].sum() / auto.sum()),
                    crit_miss=float((err & crit).sum() / crit.sum()), crit_deferred=float((dfr & crit).sum() / crit.sum()),
                    bridge_miss=float((err & bridge).sum() / bridge.sum()),
                    real_to_false=float((auto & real & (yp == 1)).sum() / real.sum()), real_acc_auto=float((yt[auto & real] == yp[auto & real]).mean()),
                    min_f1_auto=float(precision_recall_fscore_support(yt[auto], yp[auto], labels=LAB, zero_division=0)[2][1:13].mean())))
                if dd == 0.10:
                    byclass.setdefault(pol, []).append([float(dfr[CATOF[yt] == c].mean()) for c in range(1, 7)])
    R2['risk'][model] = dict(metrics={pol: {d: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for d, v in dd_.items()} for pol, dd_ in res.items()},
                             deferred_share_by_true_category_d10={pol: np.mean(v, 0).tolist() for pol, v in byclass.items()})
R2['weights'] = dict(severity_by_category=SEV.tolist(), severity_geometric=SEVEXP.tolist(),
                     rarity_by_class_per_fold=[rarity(f).tolist() for f in range(5)], high_severity_categories=HIGH)

# (c) explicit 'other' class trained on the 54 excluded classes
R2['other'] = {}
for name in ['XGB-OTHER', 'RF-OTHER']:
    if not all(os.path.exists(os.path.join(C, f'wafer__{f}__{name}__proba.npz')) for f in range(5)): continue
    runs = [np.load(os.path.join(C, f'wafer__{f}__{name}__proba.npz')) for f in range(5)]
    out = []
    for k in range(5):
        idx = runs[k]['idx'].astype(int); P = runs[k]['P'].astype(float); yt = y15[idx]; un = yt == 0
        pred = P.argmax(1) + 1; conf15 = P[:, :15].max(1) / np.clip(P[:, :15].sum(1), 1e-12, None)
        oth = pred == 16; pred15 = P[:, :15].argmax(1) + 1
        # threshold of outer fold k from the inner validation folds j != k, scored by models trained without folds j and k
        cal = []
        for j in range(5):
            if j == k: continue
            z = np.load(os.path.join(C, f'nested__{min(j, k)}{max(j, k)}__{name}__proba.npz')); ix = z['idx'].astype(int); Q = z['P'].astype(float)
            sel = (FW[ix] == j) & (y15[ix] > 0) & (Q.argmax(1) != 15)
            cal.append((Q[:, :15].max(1) / np.clip(Q[:, :15].sum(1), 1e-12, None))[sel])
        conf_o = np.concatenate(cal)
        row = dict(seen_acc_all15=float((pred15[~un] == yt[~un]).mean()), other_recall=float(oth[un].mean()), other_on_seen=float(oth[~un].mean()))
        for dd in DREP:
            tc = np.quantile(conf_o, dd) if dd > 0 else -np.inf
            dfr = oth | (conf15 < tc); auto = ~dfr; corr = (pred == yt) & ~un
            row[f'd{dd}'] = dict(review=float(dfr.mean()), capture_unseen=float(dfr[un].mean()), review_seen=float(dfr[~un].mean()),
                                 acc_auto_all=float(corr[auto].mean()), acc_auto_seen=float(corr[auto & ~un].mean()), unseen_in_auto=float(un[auto].mean()))
        out.append(row)
    agg = {}
    for key in out[0]:
        agg[key] = {m: float(np.mean([o[key][m] for o in out])) for m in out[0][key]} if isinstance(out[0][key], dict) else float(np.mean([o[key] for o in out]))
    R2['other'][name] = agg
json.dump(R2, open(os.path.join(OUT, 'summary_probs.json'), 'w'), indent=1)
print('saved', os.path.join(OUT, 'summary_probs.json'), list(R2['routing']), list(R2['risk']), list(R2['other']))
