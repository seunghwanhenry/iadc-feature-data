
"""Revision-1 experiments for the IADC manuscript (Scientific Reports, submission 4f0a4235).
All predictions are saved per (split scheme, fold, configuration) so that every table is computed
from one set of runs. Resumable: finished configurations are skipped."""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE, RandomOverSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

DATA = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith('.csv') else os.environ.get('IADC_DATA', 'SAMPLE_Total.csv')
C = os.path.join(os.environ.get('CS_WORKDIR', '..'), '.cache', 'rev1'); os.makedirs(C, exist_ok=True)
LOG = os.path.join(C, 'progress.log')
NJ = 2
def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True); open(LOG, 'a').write(line + '\n')

# ---------------------------------------------------------------- data
df = pd.read_csv(DATA, low_memory=False)
df = df[df['Col0'].notna()].reset_index(drop=True)
assert len(df) == 83663
for c in ['Col9', 'Col15', 'Col49', 'Col60']:
    s = df[c].astype(str).str.replace("'", '', regex=False).str.strip().replace('Classification not attempted', '0')
    df[c] = pd.to_numeric(s, errors='coerce')
drop_const = ['Step', 'Col2', 'Col7', 'Col8', 'Col10', 'Col19', 'Col23', 'Col45', 'Col50']
drop_missing = ['Col1', 'Col24', 'Col25', 'Col47', 'Col48', 'Col55'] + [f'Col{i}' for i in range(29, 45)]
feat30 = [c for c in df.columns if c not in drop_const + drop_missing + ['Col0']]
assert len(feat30) == 30
FEAT = [c for c in feat30 if c != 'Col60']          # wafer slot number removed -> 29 variables
X = df[FEAT].astype(float).values
assert not np.isnan(X).any()
code = df['Col0'].astype(int).values
CODE2CLASS = {9: 1, 45: 2, 75: 3, 70: 4, 65: 5, 77: 6, 21: 7, 28: 8, 78: 9, 82: 10, 23: 11, 104: 12, 74: 13, 33: 14, 22: 15}
y15 = np.array([CODE2CLASS.get(c, 0) for c in code])         # 0 = one of the 54 excluded (unseen) classes
CATOF = np.array([0, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 5, 6])
CAT_CLASSES = {2: [2, 3, 4, 5, 6], 3: [7, 8, 9, 10, 11], 4: [12, 13], 5: [14], 6: [15]}
# wafer = contiguous run of the same slot number (Col60) within a Step; lot proxy = run of wafers with increasing slot
slot = df['Col60'].astype(int).values; step = df['Step'].values
new_w = np.r_[True, (slot[1:] != slot[:-1]) | (step[1:] != step[:-1])]
wafer = np.cumsum(new_w) - 1
ws = np.where(new_w)[0]
new_l = np.r_[True, (slot[ws][1:] <= slot[ws][:-1]) | (step[ws][1:] != step[ws][:-1])]
lot = (np.cumsum(new_l) - 1)[wafer]

meta_path = os.path.join(C, 'meta.npz')
if not os.path.exists(meta_path):
    folds = {}
    folds['wafer'] = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y15, wafer))
    folds['lot'] = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y15, lot))
    folds['random'] = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y15))
    folds['step'] = [(np.where(step != s)[0], np.where(step == s)[0]) for s in [0, 1, 2, 3]]
    fid = {k: np.full(len(X), -1) for k in folds}
    for k, fl in folds.items():
        for f, (tr, te) in enumerate(fl): fid[k][te] = f
    np.savez(meta_path, y15=y15, code=code, wafer=wafer, lot=lot, step=step, **{'fold_' + k: v for k, v in fid.items()})
    json.dump(FEAT, open(os.path.join(C, 'features.json'), 'w'))
    log(f'meta saved: wafers={wafer.max()+1} lots={lot.max()+1} seen={int((y15>0).sum())} unseen={int((y15==0).sum())}')
meta = np.load(meta_path)
def get_folds(scheme):
    fid = meta['fold_' + scheme]
    return [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(fid.max() + 1)]

# ---------------------------------------------------------------- models
def rf(seed, **kw): return RandomForestClassifier(n_estimators=100, n_jobs=NJ, random_state=seed, **kw)
def nn(seed): return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=seed)
def xgb(seed): return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.9, colsample_bytree=0.9, n_jobs=NJ, random_state=seed, verbosity=0)
def lgbm(seed): return LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, subsample=0.9, subsample_freq=1, colsample_bytree=0.9, n_jobs=NJ, random_state=seed, verbose=-1)

def to15(P, cls):
    out = np.zeros((P.shape[0], 15)); out[:, np.asarray(cls, int) - 1] = P; return out

class Flat:
    """One-step classifier on the 15 classes, optional feature transform and resampling."""
    def __init__(self, make, shift=False, transform=None, smote=False, seed=0):
        self.make, self.shift, self.transform, self.smote, self.seed = make, shift, transform, smote, seed
    def fit(self, X, y):
        if self.transform is not None: X = self.transform.fit(X, y).transform(X) if not hasattr(self.transform, 'prefit') else self.transform.transform(X)
        if self.smote: X, y = SMOTE(random_state=self.seed).fit_resample(X, y)
        if self.shift:
            from sklearn.preprocessing import LabelEncoder
            self.le = LabelEncoder().fit(y); y = self.le.transform(y)
        self.m = self.make(); self.m.fit(X, y); return self
    def proba(self, X):
        if self.transform is not None: X = self.transform.transform(X)
        P = self.m.predict_proba(X)
        cls = self.le.classes_ if self.shift else self.m.classes_
        return to15(P, cls)

class Cascade:
    """Three-step cascade: false/real -> category (OVA) -> class within category (OVA).
    proba_soft marginalises over all routes (soft routing); predict_hard routes sequentially (original)."""
    def __init__(self, make, seed, s1='smote', s23='ro', strat3='auto', two_step=False):
        self.make, self.seed, self.s1, self.s23, self.strat3, self.two_step = make, seed, s1, s23, strat3, two_step
    def _rs(self, kind, X, y, strategy='auto'):
        if kind is None: return X, y
        if isinstance(strategy, str) and strategy in ('partial', 'hard'):
            cnt = pd.Series(y).value_counts(); nmax = cnt.max()
            if strategy == 'partial': strategy = {k: int(max(v, np.sqrt(v * nmax))) for k, v in cnt.items()}
            else: strategy = {k: int(nmax if k in (2, 6, 9) else max(v, nmax // 2)) for k, v in cnt.items()}
        if kind == 'smote':
            kmin = int(pd.Series(y).value_counts().min())
            return SMOTE(random_state=self.seed, sampling_strategy=strategy, k_neighbors=min(5, kmin - 1)).fit_resample(X, y)
        return RandomOverSampler(random_state=self.seed, sampling_strategy=strategy).fit_resample(X, y)
    def fit(self, X, y):
        c = CATOF[y]; y1 = (y != 1).astype(int)
        X1, y1r = self._rs(self.s1, X, y1)
        self.m1 = self.make().fit(X1, y1r)
        real = y != 1
        if self.two_step:
            Xr, yr = self._rs(self.s23, X[real], y[real], self.strat3)
            self.m2 = OneVsRestClassifier(self.make()).fit(Xr, yr); return self
        Xr, cr = self._rs(self.s23, X[real], c[real])
        self.m2 = OneVsRestClassifier(self.make()).fit(Xr, cr)
        self.m3 = {}
        for k in (2, 3, 4):
            sel = c == k; Xk, yk = self._rs(self.s23, X[sel], y[sel], self.strat3)
            self.m3[k] = OneVsRestClassifier(self.make()).fit(Xk, yk)
        return self
    def _stages(self, X):
        p_real = self.m1.predict_proba(X)[:, list(self.m1.classes_).index(1)]
        if self.two_step: return p_real, self.m2.predict_proba(X), None
        P3 = {k: self.m3[k].predict_proba(X) for k in (2, 3, 4)}
        return p_real, self.m2.predict_proba(X), P3
    def both(self, X):
        p_real, P2, P3 = self._stages(X); n = len(X)
        # soft: marginal probability of each of the 15 classes over all routes
        S = np.zeros((n, 15)); S[:, 0] = 1 - p_real
        if self.two_step:
            S += p_real[:, None] * to15(P2, self.m2.classes_)
        else:
            for j, k in enumerate(self.m2.classes_):
                w = p_real * P2[:, j]
                if k in (5, 6): S[:, CAT_CLASSES[k][0] - 1] += w
                else: S += w[:, None] * to15(P3[k], self.m3[k].classes_)
        soft_pred, soft_conf = S.argmax(1) + 1, S.max(1)
        # hard: sequential routing, confidence = product of the probabilities of the decisions taken
        real = p_real >= 0.5
        hard_pred = np.ones(n, int); hard_conf = np.where(real, p_real, 1 - p_real)
        if self.two_step:
            j = P2.argmax(1); hard_pred[real] = self.m2.classes_[j][real]; hard_conf[real] *= P2.max(1)[real]
        else:
            jc = P2.argmax(1); cat = self.m2.classes_[jc]; hard_conf[real] *= P2.max(1)[real]
            for k in (5, 6):
                sel = real & (cat == k); hard_pred[sel] = CAT_CLASSES[k][0]
            for k in (2, 3, 4):
                sel = real & (cat == k)
                hard_pred[sel] = self.m3[k].classes_[P3[k].argmax(1)][sel]; hard_conf[sel] *= P3[k].max(1)[sel]
        return (hard_pred, hard_conf), (soft_pred, soft_conf)

class TopK:
    def __init__(self, k, rank): self.k, self.rank = k, rank
    def fit(self, X, y=None): self.cols = self.rank[:self.k]; return self
    def transform(self, X): return X[:, self.cols]

class PLSX:
    def __init__(self, n): self.n = n
    def fit(self, X, y):
        Y = np.eye(15)[y - 1]; self.p = PLSRegression(n_components=self.n, scale=False).fit(X, Y); return self
    def transform(self, X): return self.p.transform(X)

class Prefit:
    prefit = True
    def __init__(self, sfm): self.sfm = sfm
    def transform(self, X): return self.sfm.transform(X)

def save(scheme, f, name, te, pred, conf, extra=None, secs=0.0):
    p = os.path.join(C, f'{scheme}__{f}__{name}.npz')
    np.savez_compressed(p, idx=te.astype(np.int32), pred=pred.astype(np.int8), conf=conf.astype(np.float32), secs=secs, **(extra or {}))
    seen = y15[te] > 0
    acc = (pred[seen] == y15[te][seen]).mean()
    log(f'{scheme} f{f} {name:16s} acc_seen={acc:.4f} ({secs:.0f}s)')

def done(scheme, f, name): return os.path.exists(os.path.join(C, f'{scheme}__{f}__{name}.npz'))

MAIN = ['OSSC-RF', 'XGB', 'LGBM', 'CS-RF', 'CASC-noRS', 'TSCMC']
ABL = ['OSSC-NN', 'OSMC-RF', 'OSMC-NN', 'SMOTE-RF', 'TWOSTEP-RF', 'TSCMC-NN']
PCAS = ['OSSC-RF-PCA', 'XGB-PCA', 'CASC-noRS-PCA', 'TSCMC-PCA']
R21 = ['TSCMC-swap', 'TSCMC-smoteall', 'TSCMC-partial', 'TSCMC-hard']
R22 = ['TOP5', 'TOP10', 'TOP15', 'TOP20', 'TOP25', 'LDA', 'PLS', 'SFM']

def run_fold(scheme, f, tr, te, names, extras=False):
    trs = tr[y15[tr] > 0]
    sc = StandardScaler().fit(X[trs]); Xtr, Xte, ytr = sc.transform(X[trs]), sc.transform(X[te]), y15[trs]
    seed = f
    if extras and not os.path.exists(os.path.join(C, f'{scheme}__{f}__iforest.npz')):
        t = time.time(); iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=NJ).fit(Xtr)
        np.savez_compressed(os.path.join(C, f'{scheme}__{f}__iforest.npz'), idx=te.astype(np.int32), score=iso.score_samples(Xte).astype(np.float32))
        log(f'{scheme} f{f} iforest ({time.time()-t:.0f}s)')
    rank = None
    for name in names:
        if done(scheme, f, name) and not (name in ('CASC-noRS', 'TSCMC', 'TSCMC-PCA', 'CASC-noRS-PCA', 'TWOSTEP-RF', 'TSCMC-NN') + tuple(R21) and not done(scheme, f, name + '-soft')):
            continue
        t = time.time(); pca = None
        if name.endswith('-PCA'):
            pca = PCA(n_components=0.95, svd_solver='full').fit(Xtr); A, B = pca.transform(Xtr), pca.transform(Xte); base = name[:-4]
        else: A, B, base = Xtr, Xte, name
        casc = None
        if base == 'OSSC-RF': m = Flat(lambda: rf(seed))
        elif base == 'OSSC-NN': m = Flat(lambda: nn(seed))
        elif base == 'OSMC-RF': m = Flat(lambda: OneVsRestClassifier(rf(seed)))
        elif base == 'OSMC-NN': m = Flat(lambda: OneVsRestClassifier(nn(seed)))
        elif base == 'XGB': m = Flat(lambda: xgb(seed), shift=True)
        elif base == 'LGBM': m = Flat(lambda: lgbm(seed))
        elif base == 'CS-RF': m = Flat(lambda: rf(seed, class_weight='balanced'))
        elif base == 'SMOTE-RF': m = Flat(lambda: rf(seed), smote=True, seed=seed)
        elif base == 'CASC-noRS': casc = Cascade(lambda: rf(seed), seed, s1=None, s23=None)
        elif base == 'TSCMC': casc = Cascade(lambda: rf(seed), seed)
        elif base == 'TSCMC-NN': casc = Cascade(lambda: nn(seed), seed)
        elif base == 'TWOSTEP-RF': casc = Cascade(lambda: rf(seed), seed, two_step=True)
        elif base == 'TSCMC-swap': casc = Cascade(lambda: rf(seed), seed, s1='ro', s23='smote')
        elif base == 'TSCMC-smoteall': casc = Cascade(lambda: rf(seed), seed, s1='smote', s23='smote')
        elif base == 'TSCMC-partial': casc = Cascade(lambda: rf(seed), seed, strat3='partial')
        elif base == 'TSCMC-hard': casc = Cascade(lambda: rf(seed), seed, strat3='hard')
        elif base.startswith('TOP'):
            if rank is None:
                rank = np.argsort(-rf(seed).fit(Xtr, ytr).feature_importances_)
            m = Flat(lambda: rf(seed), transform=TopK(int(base[3:]), rank))
        elif base == 'LDA': m = Flat(lambda: rf(seed), transform=LinearDiscriminantAnalysis(n_components=14))
        elif base == 'PLS': m = Flat(lambda: rf(seed), transform=PLSX(10))
        elif base == 'SFM':
            sfm = SelectFromModel(rf(seed).fit(Xtr, ytr), threshold='median', prefit=True)
            m = Flat(lambda: rf(seed), transform=Prefit(sfm))
        else: raise ValueError(name)
        if casc is not None:
            casc.fit(A, ytr); (hp, hc), (sp, scf) = casc.both(B); secs = time.time() - t
            save(scheme, f, name, te, hp, hc, secs=secs); save(scheme, f, name + '-soft', te, sp, scf, secs=secs)
        else:
            m.fit(A, ytr); P = m.proba(B); secs = time.time() - t
            save(scheme, f, name, te, P.argmax(1) + 1, P.max(1), secs=secs)

def run(scheme, names, extras=False):
    for f, (tr, te) in enumerate(get_folds(scheme)):
        run_fold(scheme, f, tr, te, names, extras=extras)

def perm_importance(scheme='wafer'):
    for f, (tr, te) in enumerate(get_folds(scheme)):
        p = os.path.join(C, f'{scheme}__{f}__permimp.npz')
        if os.path.exists(p): continue
        t = time.time(); trs = tr[y15[tr] > 0]; tes = te[y15[te] > 0]
        sc = StandardScaler().fit(X[trs]); m = rf(f).fit(sc.transform(X[trs]), y15[trs])
        pi = permutation_importance(m, sc.transform(X[tes]), y15[tes], n_repeats=5, random_state=f, scoring='accuracy', n_jobs=1)
        np.savez(p, mean=pi.importances_mean, std=pi.importances_std, impurity=m.feature_importances_)
        log(f'{scheme} f{f} permimp ({time.time()-t:.0f}s)')

if __name__ == '__main__' or True:
    log('=== start')
    run('wafer', MAIN, extras=True)
    run('random', MAIN, extras=True)
    run('step', MAIN, extras=True)
    run('lot', MAIN, extras=True)
    run('wafer', ABL + PCAS)
    run('wafer', R21)
    run('wafer', R22)
    perm_importance('wafer')
    log('=== ALL DONE')
