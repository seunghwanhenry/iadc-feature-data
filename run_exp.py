import numpy as np, json, time, sys, warnings, os
T0 = time.time(); BUDGET = float(os.environ.get('BUDGET', 480)); RAN = [0]
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_score, f1_score, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE, RandomOverSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

X30 = np.load('./X30.npy'); y = np.load('./y.npy')
CAT = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 5, 15: 6}
CAT_CLASSES = {2: [2, 3, 4, 5, 6], 3: [7, 8, 9, 10, 11], 4: [12, 13], 5: [14], 6: [15]}
cat = np.vectorize(CAT.get)(y)
CLASSES = list(range(1, 16))
N_REP = int(os.environ.get('N_REP', 5))
OUT = './results.json'
results = json.load(open(OUT)) if os.path.exists(OUT) else {}

def rf(seed, **kw): return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed, **kw)
def nn(seed): return MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', max_iter=200, early_stopping=True, random_state=seed)
def base(kind, seed, **kw): return rf(seed, **kw) if kind == 'RF' else nn(seed)

def metrics(yt, yp):
    p = precision_score(yt, yp, labels=CLASSES, average=None, zero_division=0)
    f = f1_score(yt, yp, labels=CLASSES, average=None, zero_division=0)
    return {'prec': p.tolist(), 'f1': f.tolist(),
            'wprec': float(precision_score(yt, yp, average='weighted', zero_division=0)),
            'wf1': float(f1_score(yt, yp, average='weighted', zero_division=0)),
            'acc': float(accuracy_score(yt, yp)),
            'minor_f1': float(np.mean(f[1:13])),  # classes 2..13
            'test_count': np.bincount(yt, minlength=16)[1:].tolist()}

class Cascade:
    """Three-step cascade: false/real -> category (OVA) -> class within category (OVA)."""
    def __init__(self, kind, seed, resample=True, two_step=False):
        self.kind, self.seed, self.resample, self.two_step = kind, seed, resample, two_step
    def fit(self, X, yy):
        c = np.vectorize(CAT.get)(yy)
        # step 1: false (class 1) vs real
        y1 = (yy != 1).astype(int)
        X1, y1r = (SMOTE(random_state=self.seed).fit_resample(X, y1) if self.resample else (X, y1))
        self.m1 = base(self.kind, self.seed).fit(X1, y1r)
        real = yy != 1
        if self.two_step:   # binary + 14-class OVA
            Xr, yr = X[real], yy[real]
            if self.resample: Xr, yr = RandomOverSampler(random_state=self.seed).fit_resample(Xr, yr)
            self.m2 = OneVsRestClassifier(base(self.kind, self.seed)).fit(Xr, yr)
            return self
        # step 2: category among real
        Xr, cr = X[real], c[real]
        if self.resample: Xr, cr = RandomOverSampler(random_state=self.seed).fit_resample(Xr, cr)
        self.m2 = OneVsRestClassifier(base(self.kind, self.seed)).fit(Xr, cr)
        # step 3: class within categories 2,3,4
        self.m3 = {}
        for k in (2, 3, 4):
            sel = c == k; Xk, yk = X[sel], yy[sel]
            if self.resample: Xk, yk = RandomOverSampler(random_state=self.seed).fit_resample(Xk, yk)
            self.m3[k] = OneVsRestClassifier(base(self.kind, self.seed)).fit(Xk, yk)
        return self
    def predict(self, X):
        pred = np.ones(len(X), dtype=int)
        real = self.m1.predict(X) == 1
        if real.any():
            if self.two_step:
                pred[real] = self.m2.predict(X[real]); return pred
            cp = self.m2.predict(X[real]); idx = np.where(real)[0]
            for k in (5, 6): pred[idx[cp == k]] = CAT_CLASSES[k][0]
            for k in (2, 3, 4):
                sel = idx[cp == k]
                if len(sel): pred[sel] = self.m3[k].predict(X[sel])
        return pred

def run(rep):
    seed = rep
    Xtr, Xte, ytr, yte = train_test_split(X30, y, test_size=0.3, stratify=y, random_state=seed)
    sc = MinMaxScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    pca = PCA(n_components=0.95, svd_solver='full').fit(Xtr_s)
    Xtr_p, Xte_p = pca.transform(Xtr_s), pca.transform(Xte_s)
    res = results.get(str(rep), {}); res['n_pca'] = int(pca.n_components_)
    def log(name, model_fn, Xa=Xtr_p, Xb=Xte_p, cm=False):
        if name in res: print(f'  rep{rep} {name} cached'); return
        if RAN[0] and time.time() - T0 > BUDGET: print('BUDGET reached'); sys.exit(0)
        RAN[0] += 1
        t = time.time(); m = model_fn(); m.fit(Xa, ytr); yp = m.predict(Xb)
        res[name] = metrics(yte, yp); res[name]['time'] = time.time() - t
        if cm: res[name]['cm'] = confusion_matrix(yte, yp, labels=CLASSES).tolist()
        print(f'  rep{rep} {name:14s} acc={res[name]["acc"]:.3f} wF1={res[name]["wf1"]:.3f} minorF1={res[name]["minor_f1"]:.3f} ({res[name]["time"]:.0f}s)', flush=True)
        json.dump(results | {str(rep): res}, open(OUT, 'w'))
    # main groups
    log('OSSC-RF', lambda: rf(seed))
    log('OSSC-NN', lambda: nn(seed))
    log('OSMC-RF', lambda: OneVsRestClassifier(rf(seed)))
    log('OSMC-NN', lambda: OneVsRestClassifier(nn(seed)))
    log('TSCMC-RF', lambda: Cascade('RF', seed), cm=True)
    log('TSCMC-NN', lambda: Cascade('NN', seed))
    # baselines (one-step)
    class XGBw:
        def __init__(self, **kw): self.m = XGBClassifier(**kw)
        def fit(self, X, yy): self.m.fit(X, yy - 1); return self
        def predict(self, X): return self.m.predict(X) + 1
    log('XGB', lambda: XGBw(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.9, colsample_bytree=0.9, objective='multi:softprob', n_jobs=1, random_state=seed, verbosity=0))
    log('LGBM', lambda: LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, subsample=0.9, colsample_bytree=0.9, n_jobs=1, random_state=seed, verbose=-1))
    log('CS-RF', lambda: rf(seed, class_weight='balanced'))
    class SmoteRF:
        def fit(self, X, yy):
            Xs, ys = SMOTE(random_state=seed).fit_resample(X, yy); self.m = rf(seed).fit(Xs, ys); return self
        def predict(self, X): return self.m.predict(X)
    log('SMOTE-RF', lambda: SmoteRF())
    # ablations (RF)
    log('CASC-noRS', lambda: Cascade('RF', seed, resample=False))
    log('TWOSTEP-RF', lambda: Cascade('RF', seed, two_step=True))
    log('TSCMC-noPCA', lambda: Cascade('RF', seed), Xa=Xtr_s, Xb=Xte_s, cm=True)
    log('OSSC-noPCA', lambda: rf(seed), Xa=Xtr_s, Xb=Xte_s)
    log('XGB-noPCA', lambda: XGBw(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.9, colsample_bytree=0.9, objective='multi:softprob', n_jobs=1, random_state=seed, verbosity=0), Xa=Xtr_s, Xb=Xte_s)
    log('CASC-noRS-noPCA', lambda: Cascade('RF', seed, resample=False), Xa=Xtr_s, Xb=Xte_s)
    results[str(rep)] = res
    json.dump(results, open(OUT, 'w'))

for rep in range(N_REP):
    if str(rep) in results and 'CASC-noRS-noPCA' in results[str(rep)]:
        print('rep', rep, 'done, skipping'); continue
    print('=== repeat', rep, flush=True); run(rep)
print('ALL DONE')
