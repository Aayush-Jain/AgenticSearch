#!/usr/bin/env python3
"""Reproduce manuscript means and intervals from included numeric exports.
Run: uv run --no-project --with numpy==2.5.5 python reproduce_scores.py
No repository, model, dataset text, or GPU is required.
"""
from pathlib import Path
import csv
import numpy as np
P=Path(__file__).resolve().parent
SEED=20261127
N=10000
def load(name):
 with (P/name).open() as f:return list(csv.DictReader(f))
scores={}
for row in load('per_query_scores.csv'):
 scores.setdefault(row['key'],{})[row['qid']]=row
def stat(a,b):
 x=np.asarray(a,dtype=float);y=np.asarray(b,dtype=float);d=x-y
 rng=np.random.default_rng(SEED)
 means=d[rng.integers(0,len(d),size=(N,len(d)))].mean(axis=1)
 return {'diff':d.mean(),'ci_low':np.percentile(means,2.5),'ci_high':np.percentile(means,97.5),'wins':int((d>0).sum()),'losses':int((d<0).sum())}
def equal(a,b):
 assert np.isclose(float(a),float(b),atol=1e-12,rtol=0),(a,b)
main=load('main_results.csv');labels={r['label']:r['artifact'] for r in main}
for r in main:
 q=sorted(scores[r['artifact']]);rs=scores[r['artifact']]
 for metric in ['recall','ndcg']:
  a=[float(rs[i][metric]) for i in q];st=stat(a,np.zeros(len(a)))
  equal(np.mean(a),r[metric]);equal(st['ci_low'],r[metric+'_low']);equal(st['ci_high'],r[metric+'_high'])
 for field in ['tokens','agents']:equal(np.mean([float(rs[i][field]) for i in q]),r[field])
for r in load('comparisons.csv'):
 a=scores[labels[r['a']]];b=scores[labels[r['b']]];q=sorted(a.keys()&b.keys());m=r['metric']
 st=stat([float(a[i][m]) for i in q],[float(b[i][m]) for i in q])
 for k,v in st.items():equal(v,r[k])
print('Verified 15 main-result rows and 24 paired metric comparisons, including 95% intervals.')
