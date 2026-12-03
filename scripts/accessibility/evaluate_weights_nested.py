import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
A=np.arange(11)/10
L=[0,1,2]
def score(y,p): return f1_score(y,p,labels=L,average='macro',zero_division=0)
def metrics(y,p):
 c=confusion_matrix(y,p,labels=L)
 return dict(accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),macro_f1=score(y,p),recall_severe=c[2,2]/c[2].sum(),severe_as_accessible=c[2,0])
def split(y,g,n,seed):
 s=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,g))
 for tr,te in s:
  assert not set(g[tr])&set(g[te]);assert set(y[tr])==set(L)
 return s
def predict(X,y,tr,te,seed):
 return make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,class_weight='balanced',solver='lbfgs',random_state=seed)).fit(X[tr],y[tr]).predict(X[te])
def oof(X,y,s,seed):
 p=np.full(len(y),-1)
 for tr,te in s:p[te]=predict(X,y,tr,te,seed)
 assert (p>=0).all();return p
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--qr',default='results/final/qr_synthetic_instances.csv');ap.add_argument('--gt',default='results/final/accessibility_gt.csv');ap.add_argument('--merged');ap.add_argument('--out',default='weight_results');ap.add_argument('--repeats',type=int,default=50);args=ap.parse_args()
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 if args.merged: df=pd.read_csv(args.merged)
 else:
  df=pd.read_csv(args.qr).merge(pd.read_csv(args.gt)[['image','instance_id','accessibility_gt']],on=['image','instance_id'],how='outer',validate='one_to_one',indicator=True);assert df._merge.eq('both').all()
 assert len(df)==61 and df.image.nunique()==53 and not df.duplicated(['image','instance_id']).any()
 assert df[['q','r1','r2']].notna().all().all() and df[['q','r1','r2']].ge(0).all().all() and df[['q','r1','r2']].le(1).all().all() and df.z2_valid.isin([0,1]).all() and df.accessibility_gt.isin(L).all()
 y=df.accessibility_gt.to_numpy(int);g=df.image.to_numpy();q=df.q.to_numpy();r1=df.r1.to_numpy();r2=df.r2.to_numpy();valid=df.z2_valid.to_numpy(bool);assert np.bincount(y).tolist()==[20,30,11]
 R={a:np.where(valid,a*r1+(1-a)*r2,r1) for a in A}
 if 'r' in df:np.testing.assert_allclose(R[.7],df.r,atol=1e-12)
 X={(m,a):np.column_stack([R[a]]) if m=='M2' else np.column_stack([q,R[a]]) for m in ['M2','M3'] for a in A}
 fixed=[];nested=[];choices=[];inner_scores=[]
 for seed in [42]+list(range(1000,1000+args.repeats)):
  outer=split(y,g,5,seed);p1=oof(q[:,None],y,outer,seed);nested.append(dict(seed=seed,method='M1',**metrics(y,p1)))
  pf={}
  for (m,a),xx in X.items():
   p=oof(xx,y,outer,seed);pf[m,a]=p;fixed.append(dict(seed=seed,method=m,alpha=a,**metrics(y,p)))
  preds={k:np.full(len(y),-1) for k in ['M2_tuned','M3_shared_M2_alpha','M3_tuned']}
  for fold,(tr,te) in enumerate(outer,1):
   inner=split(y[tr],g[tr],3,seed+fold);chosen={}
   for m in ['M2','M3']:
    scores={a:score(y[tr],oof(X[m,a][tr],y[tr],inner,seed)) for a in A}
    a=min(A,key=lambda a:(-round(scores[a],12),round(abs(a-.5),12),a));chosen[m]=a
    choices.append(dict(seed=seed,fold=fold,method=m,alpha=a,inner_macro_f1=scores[a],n_train=len(tr),n_test=len(te)))
    inner_scores.extend(dict(seed=seed,fold=fold,method=m,alpha=b,inner_macro_f1=s) for b,s in scores.items())
   for name,m,a in [('M2_tuned','M2',chosen['M2']),('M3_shared_M2_alpha','M3',chosen['M2']),('M3_tuned','M3',chosen['M3'])]:preds[name][te]=predict(X[m,a],y,tr,te,seed)
  for name,p in preds.items():assert (p>=0).all();nested.append(dict(seed=seed,method=name,**metrics(y,p)))
  for m in ['M2','M3']:
   for a in [.5,.7]:nested.append(dict(seed=seed,method=f'{m}_fixed_{a}',**metrics(y,pf[m,a])))
  if seed==42:
   pframe=df[['image','instance_id','accessibility_gt']].copy();pframe['M1']=p1
   for name,p in preds.items():pframe[name]=p
   for (m,a),p in pf.items():pframe[f'{m}_fixed_{a:.1f}']=p
   pframe.to_csv(out/'predictions_seed42.csv',index=False)
  if seed==42 or seed%10==9:print('completed seed',seed,flush=True)
 f=pd.DataFrame(fixed);n=pd.DataFrame(nested);c=pd.DataFrame(choices)
 for name,d in [('fixed_grid',f),('nested_metrics',n),('selected_alpha',c),('inner_scores',pd.DataFrame(inner_scores))]:d.to_csv(out/(name+'.csv'),index=False)
 fs=f[f.seed!=42].groupby(['method','alpha'])['macro_f1'].agg(['mean','std']).reset_index();fs.to_csv(out/'fixed_grid_summary.csv',index=False)
 ns=n[n.seed!=42].groupby('method')[['accuracy','balanced_accuracy','macro_f1','recall_severe']].agg(['mean','std']);ns.to_csv(out/'nested_summary.csv')
 print('scikit-learn',sklearn.__version__,'valid z2',valid.sum());print('SEED 42\n',n[n.seed==42].to_string(index=False));print('GRID\n',fs.to_string(index=False));print('NESTED\n',ns.to_string());print('ALPHA COUNTS\n',pd.crosstab(c[c.seed!=42].alpha,c[c.seed!=42].method).to_string());print('SEED42 ALPHAS\n',c[c.seed==42].to_string(index=False))
if __name__=='__main__':main()
