import pandas as pd, numpy as np, json
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

df = pd.read_csv('./SAMPLE_Total.csv', low_memory=False)
df = df[df['Col0'].notna()].copy()
assert len(df) == 83663
# corrections per explanation sheet
for c in ['Col9', 'Col15', 'Col49', 'Col60']:
    s = df[c].astype(str).str.replace("'", '', regex=False).str.strip()
    s = s.replace('Classification not attempted', '0')
    df[c] = pd.to_numeric(s, errors='coerce')
drop_const = ['Step', 'Col2', 'Col7', 'Col8', 'Col10', 'Col19', 'Col23', 'Col45', 'Col50']
drop_missing = ['Col1', 'Col24', 'Col25', 'Col47', 'Col48', 'Col55'] + [f'Col{i}' for i in range(29, 45)]
feat_cols = [c for c in df.columns if c not in drop_const + drop_missing + ['Col0']]
assert len(feat_cols) == 30, len(feat_cols)
X_all = df[feat_cols].astype(float)
assert X_all.isna().sum().sum() == 0, X_all.isna().sum()[X_all.isna().sum() > 0]
code = df['Col0'].astype(int)

# paper class <- original code
CODE2CLASS = {9: 1, 45: 2, 75: 3, 70: 4, 65: 5, 77: 6, 21: 7, 28: 8, 78: 9, 82: 10, 23: 11, 104: 12, 74: 13, 33: 14, 22: 15}
y_all = code.map(CODE2CLASS)
mask = y_all.notna()
X = X_all[mask].reset_index(drop=True); y = y_all[mask].astype(int).reset_index(drop=True)
print('rows kept', len(X), '(paper: 74,731)')
print(y.value_counts().sort_index().to_dict())
CAT = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 5, 15: 6}
print('category counts', y.map(CAT).value_counts().sort_index().to_dict())

# min-max + VIF + PCA (fit on all data, as in the paper's preprocessing description)
Xn = MinMaxScaler().fit_transform(X)
def vif(Xm):
    out = []
    for i in range(Xm.shape[1]):
        others = np.delete(Xm, i, axis=1); A = np.c_[others, np.ones(len(Xm))]
        coef, *_ = np.linalg.lstsq(A, Xm[:, i], rcond=None)
        r2 = 1 - ((Xm[:, i] - A @ coef) ** 2).sum() / max(((Xm[:, i] - Xm[:, i].mean()) ** 2).sum(), 1e-12)
        out.append(1 / max(1 - r2, 1e-12))
    return np.array(out)
v = vif(Xn)
print('VIF>5:', int((v > 5).sum()), 'VIF>10:', int((v > 10).sum()), '(paper: 5 and 3)')
print('VIF values:', np.round(v, 1).tolist())
pca = PCA(n_components=0.95, svd_solver='full').fit(Xn)
print('PCA components for 95%:', pca.n_components_, '(paper: 14)')
np.save('./X30.npy', Xn); np.save('./y.npy', y.values)
json.dump(feat_cols, open('./feat_cols.json', 'w'))
