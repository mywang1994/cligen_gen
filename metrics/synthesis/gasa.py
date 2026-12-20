"""GASA by Yu et al. (2022), DOI 10.1021/acs.jcim.2c00038. GPL-2.0."""
from functools import lru_cache
from pathlib import Path
from itertools import islice
import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

@lru_cache(maxsize=1)
def _weights():
    filename=Path(__file__).resolve().parent / 'weights/gasa.pth'
    return torch.load(filename,map_location='cpu',weights_only=True)['model_state_dict']

BT={Chem.BondType.SINGLE:0,Chem.BondType.DOUBLE:1,Chem.BondType.TRIPLE:2,Chem.BondType.AROMATIC:3}
def _graphs(mols):
    sizes=[];a=[];b=[];features=[]
    start=0
    for m in mols:
        if isinstance(m,str):m=Chem.MolFromSmiles(m)
        if m is None or not m.GetNumAtoms(): raise ValueError('GASA requires nonempty, sanitized RDKit molecules or valid SMILES')
        size=m.GetNumAtoms()
        sizes.append(size)
        for bond in m.GetBonds():
            a.append(start+bond.GetBeginAtomIdx())
            b.append(start+bond.GetEndAtomIdx())
            features.append((BT.get(bond.GetBondType(),4),int(bond.GetIsConjugated()),int(bond.IsInRing()),int(bond.GetStereo())))
        start+=size
    n=len(a)
    src=np.empty(2*n+start,dtype=np.int64);dst=np.empty_like(src)
    src[:2*n:2]=dst[1:2*n:2]=a
    src[1:2*n:2]=dst[:2*n:2]=b
    src[2*n:]=dst[2*n:]=np.arange(start)
    edge=np.zeros((2*n+start,11),dtype=np.float32)
    if n:
        bt,conj,ring,stereo=np.asarray(features,dtype=np.int32).T
        ind=2*np.arange(n)
        mask=bt<4
        edge[ind[mask],bt[mask]]=1
        edge[ind,4]=conj
        edge[ind,5]=ring
        mask=stereo<4
        edge[ind[mask],6+stereo[mask]]=1
        edge[ind+1]=edge[ind]
    edge[2*n:,10]=1
    degree=np.bincount(dst,minlength=start)
    return tuple(torch.from_numpy(x) for x in (np.asarray(sizes),src,dst,edge,degree))


def _linear(w,name,inp):
    return F.linear(inp,w[name+'.weight'],w.get(name+'.bias'))

def _gat(w,name,features,src,dst):
    n=features.shape[0]
    left,right=w[name+'.attn_l'],w[name+'.attn_r']
    h=_linear(w,name+'.fc',features).view(n,*left.shape[1:])
    el=(h*left).sum(-1)
    er=(h*right).sum(-1)
    logits=F.leaky_relu(el.index_select(0,src)+er.index_select(0,dst),.2)
    maxlog=logits.new_full((n,logits.shape[1]),float('-inf'))
    maxlog.scatter_reduce_(0,dst[:,None].expand_as(logits),logits,'amax')
    unnorm=(logits-maxlog.index_select(0,dst)).exp_()
    z=torch.zeros_like(maxlog).index_add_(0,dst,unnorm)
    alpha=unnorm/z.index_select(0,dst)
    message=h.index_select(0,src).mul_(alpha.unsqueeze(-1))
    out=torch.zeros_like(h).index_add_(0,dst,message).flatten(1)
    if name+'.bias' in w: out+=w[name+'.bias']
    return out

def _initial(w,degree,src,dst):
    n=degree.numel()
    d=degree.numpy()
    u,v=src.numpy(),dst.numpy()
    maxd=d.max()
    if maxd>10:
        return _linear(w,'gnn.full',F.leaky_relu(_gat(w,'gnn',degree.float().view(-1,1),src,dst)))
    base=maxd+1
    sig=d.copy()
    np.add.at(sig,v,np.power(base,d[u]))
    _,ix,inv=np.unique(sig,return_index=True,return_inverse=True)
    order=np.argsort(v,kind='stable')
    lengths=d[ix];starts=d.cumsum()[ix]-lengths
    source_indices=np.concatenate([order[k:k+length] for k,length in zip(starts,lengths)])
    uud=u[source_indices]
    compact=torch.from_numpy(np.concatenate([lengths,np.arange(1,maxd+1)])).float().view(-1,1)
    uu=torch.from_numpy(len(ix)-1+d[uud])
    vv=torch.from_numpy(np.repeat(np.arange(len(ix)),lengths))
    agg=_gat(w,'gnn',compact,uu,vv)[:len(ix)]
    ft=_linear(w,'gnn.full',F.leaky_relu(agg))
    return ft.index_select(0,torch.from_numpy(inv))

def _batch(mols):
    w=_weights()
    sizes,src,dst,edge,degree=_graphs(mols)
    ft=_initial(w,degree,src,dst)
    msg=torch.tanh(_linear(w,'gnn.linears1',torch.cat((ft.index_select(0,src),edge),dim=1)))
    mean=torch.zeros_like(ft).index_add_(0,dst,msg)/degree[:,None]
    x=torch.tanh(_linear(w,'gnn.linears2',torch.cat((ft,mean),dim=1)))
    for name in ('gat1','gat2','gat3'):
        x=F.elu(_gat(w,name,x,src,dst))
    gates=torch.sigmoid(_linear(w,'readout.weight_and_sum.atom_weighting.0',x))
    agg=torch.segment_reduce(x*gates,'sum',lengths=sizes)
    peak=torch.segment_reduce(x,'max',lengths=sizes)
    y=_linear(w,'predict.0',torch.cat([agg,peak],1))
    p=F.softmax(_linear(w,'predict.1',y),1)
    return p.numpy()

@torch.inference_mode()
def predict_proba(mols, batch_size=512):
    if batch_size<1: raise ValueError('batch_size must be positive')
    if isinstance(mols,(str,Chem.Mol)):mols=[mols]
    it=iter(mols);values=[]
    while batch:=list(islice(it,batch_size)):
        values.append(_batch(batch))
    return np.vstack(values) if values else np.empty((0,2),np.float32)
