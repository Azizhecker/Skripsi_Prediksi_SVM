from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib, json, argparse
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Data dan audit
root=Path(__file__).resolve().parent
def locate(name):
    p=root/(name+'.xlsx')
    if p.exists(): return p
    matches=list(root.glob(name+'(*).xlsx'))
    if len(matches)!=1: raise ValueError(f'Pilih satu file untuk {name}: {matches}')
    return matches[0]
parser=argparse.ArgumentParser()
parser.add_argument('--kampus', type=Path)
parser.add_argument('--kuesioner', type=Path)
parser.add_argument('--output', type=Path, default=root/'hasil_revisi')
args=parser.parse_args()
k=pd.concat([d.assign(Angkatan_kampus=t) for t,d in pd.read_excel((args.kampus or locate('data_kampus')),sheet_name=['2018','2019','2020','2021'],usecols=['NIM','Nama']).items()],ignore_index=True)
q = pd.read_excel((args.kuesioner or locate('Kuesioner_Final_600_Terbaharu')))
raw=len(k)
for d in [k,q]:
    d['NIM']=d.NIM.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    d.dropna(subset=['NIM'],inplace=True)
    if d.NIM.duplicated().any(): raise ValueError('NIM duplikat: periksa sumber')
features=list(q.columns[3:19]); target=q.columns[20]
assert len(features)==16 and 'IPK' in features[0] and 'lulus' in target
m=k.merge(q,on='NIM',validate='one_to_one')
X=m[features].copy(); X.iloc[:,0]=pd.to_numeric(X.iloc[:,0],errors='raise')
for c in features[1:]: X[c]=X[c].astype(str).str.strip().map({'Ya':1,'Tidak':0})
y=m[target].astype(str).str.strip().map({'Ya':1,'Tidak':0,'Tepat Waktu':1,'Tidak Tepat Waktu':0})
assert not X.isna().any().any() and not y.isna().any(), 'Periksa kategori atau nilai kosong'
X=X.to_numpy(dtype=float); y=y.to_numpy(dtype=int)
print('Audit:',raw,len(k),len(q),len(m),np.bincount(y))
tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
def build(kernel, scaled, p):
    svm=SVC(C=10**float(p[0]),kernel=kernel, **({'gamma':10**float(p[1])} if kernel=='rbf' else {}))
    return make_pipeline(StandardScaler(),svm) if scaled else svm
logs=[]; candidates=[]
for kernel,scaled in [('linear',False),('linear',True),('rbf',True)]:
    dim=1 if kernel=='linear' else 2
    lo=np.array([-3,-4][:dim]); hi=np.array([2,1][:dim]); rng=np.random.default_rng(42)
    def fitness(p): return cross_val_score(build(kernel,scaled,p),X[tr],y[tr],cv=cv,scoring='accuracy').mean()
    pos=rng.uniform(lo,hi,(15,dim)); vel=np.zeros_like(pos); pb=pos.copy(); pf=np.array([fitness(p) for p in pos]); gb=pb[pf.argmax()].copy(); gf=float(pf.max())
    for i in range(21):
        for j in range(15):
            old=pos[j].copy(); v=vel[j].copy(); pp=pb[j].copy(); gg=gb.copy(); r1,r2=rng.random((2,dim))
            if i:
                vel[j]=.5*v+1.5*r1*(pp-old)+1.5*r2*(gg-old); pos[j]=np.clip(old+vel[j],lo,hi); f=fitness(pos[j])
                if f>pf[j]: pb[j]=pos[j].copy(); pf[j]=f
                if f>gf: gb=pos[j].copy(); gf=float(f)
            else: f=pf[j]
            logs.append(dict(kernel=kernel,scaled=scaled,iterasi=i,partikel=j+1,pos_awal=old.tolist(),velocity_awal=v.tolist(),pbest_awal=pp.tolist(),gbest_awal=gg.tolist(),r1=r1.tolist(),r2=r2.tolist(),pos=pos[j].tolist(),velocity=vel[j].tolist(),C=10**pos[j,0],gamma=10**pos[j,1] if dim==2 else None,fitness=f,pbest=pb[j].tolist(),gbest=gb.tolist(),gbest_fitness=gf))
    candidates.append((gf,kernel,scaled,gb.copy())); print(kernel,scaled,gf,10**gb,flush=True)
gf,kernel,scaled,gb=max(candidates,key=lambda a:a[0]); model=build(kernel,scaled,gb).fit(X[tr],y[tr]); baseline=SVC(C=1,kernel='linear').fit(X[tr],y[tr]); rows=[]
for name,est in [('SVM',baseline),('SVM-PSO',model)]:
    pred=est.predict(X[te]); tn,fp,fn,tp=confusion_matrix(y[te],pred,labels=[0,1]).ravel(); rows.append(dict(Model=name,Accuracy=accuracy_score(y[te],pred),Precision=precision_score(y[te],pred,zero_division=0),Recall=recall_score(y[te],pred,zero_division=0),F1=f1_score(y[te],pred,zero_division=0),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp)))
print(pd.DataFrame(rows).to_string(index=False)); out=args.output;out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(logs).to_csv(out/'pso.csv',index=False); pd.DataFrame(rows).to_csv(out/'evaluasi.csv',index=False)
pd.DataFrame([dict(fitness_cv=f,kernel=k,scaled=s,C=10**p[0],gamma=10**p[1] if k=='rbf' else None) for f,k,s,p in candidates]).to_csv(out/'validasi.csv',index=False)
joblib.dump(model,out/'model_svm_skripsi.pkl'); pred=model.predict(X[te]); summary=dict(total_mahasiswa=len(y),akurasi=round(rows[-1]['Accuracy']*100,2),terlambat=int((model.predict(X)==0).sum()),confusion_matrix=confusion_matrix(y[te],pred,labels=[0,1]).tolist(),C=float(10**gb[0]),gamma=float(10**gb[1]) if kernel=='rbf' else None,kernel=kernel,scaled=scaled,fitness_cv=gf,evaluasi=rows,fitur=features)
(out/'performa_model.json').write_text(json.dumps(summary,indent=2)); print(summary)

# Ekspor baris yang benar-benar dipakai dalam training untuk sinkronisasi DB.
pd.DataFrame({"nim":m["NIM"],"nama":m["Nama_x"] if "Nama_x" in m else m["Nama"],"ipk":X[:,0],"status_kelulusan":np.where(y==1,"Ya","Tidak")}).to_csv(out/"dataset_aktif.csv",index=False)
