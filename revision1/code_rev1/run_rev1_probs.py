"""Revision 1, supplement: re-fit XGB, RF and the two cascades on the wafer folds (same seeds as run_rev1.py)
and save full class probabilities and cascade stage probabilities, for routing-rule (R2-3) and
risk-weighted deferral (R2-4) analyses."""
import os
src = open('code_rev1/run_rev1.py').read().split("if __name__ == '__main__' or True:")[0]
exec(compile(src, 'code_rev1/run_rev1.py', 'exec'))

def stage_save(scheme, f, name, casc, B, te):
    p_real, P2, P3 = casc._stages(B)
    extra = dict(p_real=p_real.astype(np.float32), P2=P2.astype(np.float32), cats2=casc.m2.classes_.astype(np.int8))
    for k in (2, 3, 4):
        extra[f'P3_{k}'] = P3[k].astype(np.float32); extra[f'cls3_{k}'] = casc.m3[k].classes_.astype(np.int8)
    np.savez_compressed(os.path.join(C, f'{scheme}__{f}__{name}__stages.npz'), idx=te.astype(np.int32), **extra)

for f, (tr, te) in enumerate(get_folds('wafer')):
    trs = tr[y15[tr] > 0]
    sc = StandardScaler().fit(X[trs]); Xtr, Xte, ytr = sc.transform(X[trs]), sc.transform(X[te]), y15[trs]
    seed = f
    for name in ['XGB', 'OSSC-RF']:
        p = os.path.join(C, f'wafer__{f}__{name}__proba.npz')
        if os.path.exists(p): continue
        t = time.time()
        m = Flat(lambda: xgb(seed), shift=True) if name == 'XGB' else Flat(lambda: rf(seed))
        m.fit(Xtr, ytr); P = m.proba(Xte)
        old = np.load(os.path.join(C, f'wafer__{f}__{name}.npz'))
        same = float((P.argmax(1) + 1 == old['pred']).mean())
        np.savez_compressed(p, idx=te.astype(np.int32), P=P.astype(np.float32))
        log(f'wafer f{f} {name} proba saved; agreement with saved predictions {same:.4f} ({time.time()-t:.0f}s)')
    for name, kw in [('TSCMC', {}), ('CASC-noRS', dict(s1=None, s23=None))]:
        p = os.path.join(C, f'wafer__{f}__{name}__stages.npz')
        if os.path.exists(p): continue
        t = time.time(); casc = Cascade(lambda: rf(seed), seed, **kw).fit(Xtr, ytr)
        (hp, hc), _ = casc.both(Xte)
        old = np.load(os.path.join(C, f'wafer__{f}__{name}.npz'))
        stage_save('wafer', f, name, casc, Xte, te)
        log(f'wafer f{f} {name} stages saved; agreement with saved predictions {(hp == old["pred"]).mean():.4f} ({time.time()-t:.0f}s)')

# "other" class: the 54 excluded classes pooled as class 16 in training; a defect predicted as 16 is sent to SEM review
for f, (tr, te) in enumerate(get_folds('wafer')):
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    ytr = np.where(y15[tr] == 0, 16, y15[tr]); seed = f
    for name in ['XGB-OTHER', 'RF-OTHER']:
        p = os.path.join(C, f'wafer__{f}__{name}__proba.npz')
        if os.path.exists(p): continue
        t = time.time()
        m = (Flat(lambda: xgb(seed), shift=True) if name == 'XGB-OTHER' else Flat(lambda: rf(seed)))
        m.fit(Xtr, ytr)
        Pm = m.m.predict_proba(Xte); cls = m.le.classes_ if m.shift else m.m.classes_
        P = np.zeros((len(te), 16)); P[:, np.asarray(cls, int) - 1] = Pm
        np.savez_compressed(p, idx=te.astype(np.int32), P=P.astype(np.float32))
        log(f'wafer f{f} {name} proba saved ({time.time()-t:.0f}s)')

# inspection step (known at inspection time) as an additional one-hot input
STEP1H = np.eye(4)[step.astype(int)]
for f, (tr, te) in enumerate(get_folds('wafer')):
    trs = tr[y15[tr] > 0]
    sc = StandardScaler().fit(X[trs]); Xtr = np.hstack([sc.transform(X[trs]), STEP1H[trs]]); Xte = np.hstack([sc.transform(X[te]), STEP1H[te]])
    ytr = y15[trs]; seed = f
    for name in ['XGB-STEP', 'OSSC-RF-STEP']:
        if done('wafer', f, name): continue
        t = time.time(); m = Flat(lambda: xgb(seed), shift=True) if name == 'XGB-STEP' else Flat(lambda: rf(seed))
        m.fit(Xtr, ytr); P = m.proba(Xte); save('wafer', f, name, te, P.argmax(1) + 1, P.max(1), secs=time.time() - t)
log('=== PROBS DONE')
