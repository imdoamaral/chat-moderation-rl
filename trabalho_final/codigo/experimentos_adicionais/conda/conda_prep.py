# CONDA (Weld et al., 2021): divide as partidas ao meio. Metade treina o detector (TF-IDF +
# regressao logistica); a outra vira o conjunto do experimento.
# python3 -I conda_prep.py <pasta do CONDA> <saida.csv>   A saida nao tem texto nem jogador.
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_union

R, S = sys.argv[1:3]
d = pd.concat([pd.read_csv(f'{R}/data/CONDA_{x}.csv') for x in ('train', 'valid')])
d = d.dropna(subset=['utterance']).reset_index(drop=True)
d = d.drop_duplicates('Id')
lex = pd.read_csv(f'{R}/resources/lexicon_refined_1209.csv')
T = set(lex['T'].dropna().astype(str).str.lower().str.strip())
d['texto'] = d.utterance.str.replace('[SEPA]', ' ', regex=False).str.lower()
d['termo'] = [int(any(w in T for w in re.findall(r"[^\s.,!?;:\"()]+", t))) for t in d.texto]
d['toxica'] = d.intentClass.isin(['E', 'I']).astype(int)

# detector treinado numa metade das partidas, aplicado na outra
m = np.sort(d.matchId.unique())
r = np.random.default_rng(20261224).permutation(m)
det = set(r[:len(r) // 2])
k = d.matchId.isin(det)
V = make_union(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r'\S+', sublinear_tf=True),
    TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True))
C = LogisticRegression(C=3, max_iter=2000).fit(V.fit_transform(d.texto[k]), d.toxica[k])
x = d[~k].copy()
x['nota'] = C.predict_proba(V.transform(x.texto))[:, 1].clip(0, .999999)

print('detector', k.sum(), 'experimento', len(x), 'toxicas', x.toxica.sum(),
      x.intentClass.value_counts().to_dict(), 'partidas', x.matchId.nunique())
print('AUC', round(roc_auc_score(x.toxica, x.nota), 3),
      'AP', round(average_precision_score(x.toxica, x.nota), 3),
      'termo: P(tox|termo)', x[x.termo == 1].toxica.mean().round(3),
      'cobertura', x[x.toxica == 1].termo.mean().round(3), 'freq termo', x.termo.mean().round(3))
print(x.groupby((x.nota * 5).astype(int)).toxica.agg(['size', 'mean']).round(3))
x[['matchId', 'chatTime', 'intentClass', 'toxica', 'nota', 'termo']].to_csv(S, index=False)
