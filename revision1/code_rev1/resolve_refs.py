"""Make main.tex compile on its own (journal submission): replace every cross-document reference \\ref{S-label} by the
number that supplementary.aux gives for label, and drop the xr-hyper lines that read the other document.
usage: python resolve_refs.py main.tex supplementary.aux out.tex"""
import re, sys
src, aux, out = sys.argv[1:4]
num = dict(re.findall(r'\\newlabel\{([^}]*)\}\{\{([^}]*)\}', open(aux, encoding='utf-8').read()))
T = open(src, encoding='utf-8').read()
missing = []
def rep(m):
    lab = m.group(1)
    if lab not in num: missing.append(lab); return m.group(0)
    return num[lab]
T = re.sub(r'\\ref\{S-([^}]*)\}', rep, T)
T = T.replace('\\usepackage{xr-hyper}\n', '').replace('\\externaldocument[S-]{supplementary}\n', '')
if missing: sys.exit(f'unresolved supplementary labels: {sorted(set(missing))}')
assert '\\ref{S-' not in T and 'externaldocument' not in T
open(out, 'w', encoding='utf-8').write(T)
print('resolved', src, '->', out)
