import numpy as np, json, time, warnings, os, sys
T0 = time.time(); BUDGET = float(os.environ.get('BUDGET', 480)); RAN = [0]
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/exp')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE, RandomOverSampler
from xgboost import XGBClassifier

X30 = np.load('./X30.npy'); y = np.load('./y.npy')
feat = json.load(open('./feat_cols.json'))
CAT = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 5, 15: 6}
CAT_CLASSES = {2: [2, 3, 4, 5, 6], 3: [7, 8, 9, 10, 11], 4: [12, 13], 5: [14], 6: [15]}
catf = np.vectorize(CAT.get)
OUT = './results2.json'
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
def rf(seed, **kw): return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed, **kw)

class Cascade:
    def __init__(self, seed, resample=True): self.seed, self.resample = seed, resample
    def fit(self, X, yy):
        c = catf(yy); y1 = (yy != 1).astype(int)
        X1, y1r = (SMOTE(random_state=self.seed).fit_resample(X, y1) if self.resample else (X, y1))
        self.m1 = rf(self.seed).fit(X1, y1r)
        real = yy != 1; Xr, cr = X[real], c[real]
        if self.resample: Xr, cr = RandomOverSampler(random_state=self.seed).fit_resample(Xr, cr)
        self.m2 = OneVsRestClassifier(rf(self.seed)).fit(Xr, cr)
        self.m3 = {}
        for k in (2, 3, 4):
            sel = c == k; Xk, yk = X[sel], yy[sel]
            if self.resample: Xk, yk = RandomOverSampler(random_state=self.seed).fit_resample(Xk, yk)
            self.m3[k] = OneVsRestClassifier(rf(self.seed)).fit(Xk, yk)
        return self
    def predict_conf(self, X):
        """Return predicted class and path confidence (product of stage probabilities)."""
        n = len(X); pred = np.ones(n, dtype=int); conf = np.ones(n)
        p1 = self.m1.predict_proba(X)[:, 1]          # prob real
        real = p1 >= 0.5; conf = np.where(real, p1, 1 - p1)
        if real.any():
            idx = np.where(real)[0]; P2 = self.m2.predict_proba(X[real]); cats = self.m2.classes_
            cp = cats[P2.argmax(1)]; conf[idx] *= P2.max(1)
            for k in (5, 6): pred[idx[cp == k]] = CAT_CLASSES[k][0]
            for k in (2, 3, 4):
                sel = idx[cp == k]
                if len(sel):
                    P3 = self.m3[k].predict_proba(X[sel]); pred[sel] = self.m3[k].classes_[P3.argmax(1)]; conf[sel] *= P3.max(1)
        return pred, conf

class Flat:
    def __init__(self, m, off=0): self.m, self.off = m, off
    def fit(self, X, yy): self.m.fit(X, yy - self.off); return self
    def predict_conf(self, X):
        P = self.m.predict_proba(X); return self.m.classes_[P.argmax(1)] + self.off, P.max(1)

def hier(yt, yp):
    bt, bp = (yt != 1).astype(int), (yp != 1).astype(int)
    ct, cp = catf(yt), catf(yp)
    return {'bin_acc': accuracy_score(bt, bp), 'real_prec': precision_score(bt, bp), 'real_rec': recall_score(bt, bp),
            'false_prec': precision_score(1 - bt, 1 - bp), 'false_rec': recall_score(1 - bt, 1 - bp),
            'cat_acc': accuracy_score(ct, cp), 'cat_macro_f1': f1_score(ct, cp, average='macro'),
            'cat_f1': f1_score(ct, cp, labels=[1, 2, 3, 4, 5, 6], average=None).tolist(),
            'cls_acc': accuracy_score(yt, yp), 'cls_macro_f1': f1_score(yt, yp, average='macro')}

COVER = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5]
def selective(yt, yp, conf):
    order = np.argsort(-conf); out = {}
    for c in COVER:
        k = int(round(c * len(yt))); sel = order[:k]
        out[str(c)] = {'acc_auto': accuracy_score(yt[sel], yp[sel]), 'cat_acc_auto': accuracy_score(catf(yt[sel]), catf(yp[sel])),
                       'deferred_real_frac': float((yt[order[k:]] != 1).mean()) if k < len(yt) else 0.0}
    # minimal coverage reaching 0.93 class accuracy
    best = None
    for c in np.arange(1.0, 0.29, -0.01):
        k = int(round(c * len(yt))); sel = order[:k]
        if accuracy_score(yt[sel], yp[sel]) >= 0.93: best = float(c); break
    out['coverage_at_0.93'] = best
    return out

for rep in range(5):
    key = str(rep)
    if key in R and 'TSCMC-RF-PCA' in R[key] and (rep or 'featimp' in R[key]): print('rep', rep, 'done'); continue
    Xtr, Xte, ytr, yte = train_test_split(X30, y, test_size=0.3, stratify=y, random_state=rep)
    sc = MinMaxScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    pca = PCA(n_components=0.95, svd_solver='full').fit(Xtr_s); Xtr_p, Xte_p = pca.transform(Xtr_s), pca.transform(Xte_s)
    res = R.get(key, {})
    models = {'OSSC-RF': lambda: Flat(rf(rep)), 'XGB': lambda: Flat(XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.9, colsample_bytree=0.9, n_jobs=1, random_state=rep, verbosity=0), off=1),
              'TSCMC-RF': lambda: Cascade(rep, True), 'CASC-noRS': lambda: Cascade(rep, False), 'TSCMC-RF-PCA': lambda: Cascade(rep, True)}
    for name, fn in models.items():
        if name in res: continue
        if RAN[0] and time.time() - T0 > BUDGET: print('BUDGET reached'); sys.exit(0)
        RAN[0] += 1
        Xa, Xb = (Xtr_p, Xte_p) if name.endswith('-PCA') else (Xtr_s, Xte_s)
        t = time.time(); m = fn().fit(Xa, ytr); yp, conf = m.predict_conf(Xb)
        res[name] = {'hier': hier(yte, yp), 'selective': selective(yte, yp, conf)}
        print(f'  rep{rep} {name:10s} cls_acc={res[name]["hier"]["cls_acc"]:.3f} cat_acc={res[name]["hier"]["cat_acc"]:.3f} bin_acc={res[name]["hier"]["bin_acc"]:.3f} cov@0.93={res[name]["selective"]["coverage_at_0.93"]} ({time.time()-t:.0f}s)', flush=True)
        R[key] = res; json.dump(R, open(OUT, 'w'))
    if rep == 0 and 'featimp' not in res:
        # feature importance on the 30 normalized variables (no PCA), one-step RF, permutation importance (accuracy)
        m = rf(0).fit(Xtr_s, ytr)
        pi = permutation_importance(m, Xte_s, yte, n_repeats=5, random_state=0, scoring='accuracy', n_jobs=1)
        res['featimp'] = {'names': feat, 'perm_mean': pi.importances_mean.tolist(), 'perm_std': pi.importances_std.tolist(),
                          'impurity': m.feature_importances_.tolist(), 'acc_noPCA_OSSC': float(accuracy_score(yte, m.predict(Xte_s)))}
        order = np.argsort(-pi.importances_mean)[:10]
        print('  top-10 permutation importance:', [(feat[i], round(pi.importances_mean[i], 4)) for i in order], flush=True)
        R[key] = res; json.dump(R, open(OUT, 'w'))
print('PASS2 DONE')
