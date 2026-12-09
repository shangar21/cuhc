"""Re-run the 20,000-row Covertype benchmark reported in the README.

The first run downloads the public dataset. Timings exclude data preparation.
"""
import os, time, json
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np, sklearn, scipy, cuhc
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

print('Loading UCI Covertype',flush=True)
data=fetch_covtype()
rng=np.random.default_rng(42)
idx=rng.choice(len(data.data),size=20000,replace=False)
# Use the ten continuous measurements; leave out the binary wilderness and soil indicators.
X=StandardScaler().fit_transform(data.data[idx,:10]).astype(np.float32)
print('Dataset',len(data.data),'sample',X.shape,'seed',42,'float32',flush=True)
print('Versions numpy',np.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__,flush=True)
print('Warmup',flush=True)
cuhc.AgglomerativeClustering(n_clusters=7).fit(X[:1000])
cuhc.HDBSCAN(min_cluster_size=50,min_samples=10).fit(X[:1000])
with threadpool_limits(limits=1):
 for name in ['ward','single','hdbscan']:
  times={}; result={}
  for library in ['cuhc','sklearn']:
   cls = cuhc if library=='cuhc' else sklearn.cluster
   if name=='hdbscan':
    model=lambda: cls.HDBSCAN(min_cluster_size=50,min_samples=10)
   else:
    model=lambda: cls.AgglomerativeClustering(n_clusters=7,linkage=name)
   durations=[]
   for i in range(3):
    start=time.perf_counter(); fit=model().fit(X); duration=time.perf_counter()-start
    durations.append(duration); print(name,library,'run',i+1,'seconds',round(duration,5),flush=True)
   times[library]=durations;result[library]=fit.labels_.copy()
  a,b=result['cuhc'],result['sklearn']
  print('RESULT',name,json.dumps({'times':times,'ari':adjusted_rand_score(a,b), 'clusters_cuhc':int(len(set(a)-{-1})), 'clusters_sklearn':int(len(set(b)-{-1})), 'noise_cuhc':int(np.sum(a==-1)), 'noise_sklearn':int(np.sum(b==-1))}),flush=True)
