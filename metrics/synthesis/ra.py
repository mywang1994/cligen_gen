"""Vectorized RAscore ChEMBL neural network (Reymond group, MIT)."""
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from scipy.special import expit
from rdkit.Chem import rdFingerprintGenerator as fp

HERE=Path(__file__).resolve().parent / 'weights'
_generator=fp.GetMorganGenerator(radius=3, fpSize=2048,
                                atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen())

@lru_cache(maxsize=1)
def layers():
    meta=(HERE/'saved_model.pb').read_bytes()
    units=[2048]+[int(d) for d in re.findall(rb'"units": (\d+)',meta)[:11]]
    acts=[s.decode('ascii') for s in re.findall(rb'"activation": "(\w+)"',meta)[:11]]
    if units != [2048,512,512,128,512,256,128,128,128,512,512,1]:
        raise ValueError('Not the expected RAscore ChEMBL model')
    params=[]
    with (HERE/'parameters.f32').open('rb') as src:
        for nx,ny,act in zip(units,units[1:],acts):
            kernel=np.fromfile(src,dtype='<f4',count=nx*ny).reshape(nx,ny)
            bias=np.fromfile(src,dtype='<f4',count=ny).reshape(ny)
            params.append((kernel,bias,act))
    return params

def features(mols):
    if len(mols)==0:
        return np.empty((0,2048),dtype=np.float32)
    return np.asarray([_generator.GetCountFingerprintAsNumPy(m) for m in mols],dtype=np.float32)

def score_features(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=2048:
        raise ValueError('Expected a 2D array of shape (N,2048)')
    for kernel,bias,act in layers():
        x=x@kernel
        x+=bias
        if act=='relu':
            np.maximum(x,0,out=x)
        elif act in ('elu','selu'):
            mask=x<0
            x[mask]=np.expm1(x[mask])*(1.6732632423543772 if act=='selu' else 1.)
            if act=='selu':
                x*=1.0507009873554805
        elif act=='sigmoid':
            expit(x,out=x)
        elif act!='linear':
            raise ValueError(act)
    return x[:,0]

def predict(mols,batch_size=1024):
    out=np.empty(len(mols),dtype=np.float32)
    for i in range(0,len(mols),batch_size):
        out[i:i+batch_size]=score_features(features(mols[i:i+batch_size]))
    return out
