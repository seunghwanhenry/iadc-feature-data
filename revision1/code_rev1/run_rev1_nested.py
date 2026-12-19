"""Revision 1, nested calibration of the review thresholds (wafer-grouped folds).

The confidence and isolation-forest thresholds for an outer test fold k must not depend on k. A threshold
taken from the out-of-fold predictions of the other folds j != k does depend on k, because the model that
scored fold j was trained on k. Here, for every pair of folds {a, b}, each model is trained on the three
remaining folds (same settings as run_rev1.py; seed 100 + 10a + b) and scores both held-out folds. For outer
fold k, the predictions of the pair models {j, k} on the inner validation folds j != k are then pooled to set
k's threshold (aggregate_rev1.py, aggregate_rev1_probs.py); no model trained on k contributes.
A model trained without {j, k} serves as the inner model of outer fold k (validated on j) and of outer fold j
(validated on k)."""
import os, itertools
src = open('code_rev1/run_rev1.py').read().split("if __name__ == '__main__' or True:")[0]
exec(compile(src, 'code_rev1/run_rev1.py', 'exec'))

fid = meta['fold_wafer']
for a, b in itertools.combinations(range(5), 2):
    tr = np.where((fid != a) & (fid != b))[0]; te = np.where((fid == a) | (fid == b))[0]
    seed = 100 + 10 * a + b; tag = f'nested__{a}{b}'
    trs = tr[y15[tr] > 0]
    sc = StandardScaler().fit(X[trs]); Xtr, Xte, ytr = sc.transform(X[trs]), sc.transform(X[te]), y15[trs]
    t = time.time(); out = {}
    for name in ['XGB', 'OSSC-RF']:
        m = Flat(lambda: xgb(seed), shift=True) if name == 'XGB' else Flat(lambda: rf(seed))
        m.fit(Xtr, ytr); out[name] = m.proba(Xte).max(1)
    for name, kw in [('CASC-noRS', dict(s1=None, s23=None)), ('TSCMC', {})]:
        (hp, hc), (sp, scf) = Cascade(lambda: rf(seed), seed, **kw).fit(Xtr, ytr).both(Xte)
        out[name] = hc
        if name == 'TSCMC': out['TSCMC-soft'] = scf
    out['iforest'] = IsolationForest(n_estimators=200, random_state=seed, n_jobs=NJ).fit(Xtr).score_samples(Xte)
    np.savez_compressed(os.path.join(C, tag + '__conf.npz'), idx=te.astype(np.int32), **{k: v.astype(np.float32) for k, v in out.items()})
    # 'other' models: the 54 excluded classes pooled as class 16 (as in run_rev1_probs.py)
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te]); ytr = np.where(y15[tr] == 0, 16, y15[tr])
    for name in ['XGB-OTHER', 'RF-OTHER']:
        m = (Flat(lambda: xgb(seed), shift=True) if name == 'XGB-OTHER' else Flat(lambda: rf(seed))); m.fit(Xtr, ytr)
        Pm = m.m.predict_proba(Xte); cls = m.le.classes_ if m.shift else m.m.classes_
        P = np.zeros((len(te), 16)); P[:, np.asarray(cls, int) - 1] = Pm
        np.savez_compressed(os.path.join(C, f'{tag}__{name}__proba.npz'), idx=te.astype(np.int32), P=P.astype(np.float32))
    log(f'{tag} done ({time.time() - t:.0f}s)')
log('=== NESTED DONE')
