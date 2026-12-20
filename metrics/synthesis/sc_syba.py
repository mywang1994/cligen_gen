from pathlib import Path
from functools import lru_cache
import gzip, json
from hashlib import sha256
import numpy as np
from rdkit.Chem import rdFingerprintGenerator as fp, rdMolDescriptors as desc

HERE=Path(__file__).resolve().parent / 'weights'
SC=fp.GetMorganGenerator(radius=2,fpSize=1024,includeChirality=True)
SY=fp.GetMorganGenerator(radius=4,includeChirality=False)
SC_HASH='fa90bd552307b2efd05eb1e53033bc9eadadfd5bdca682e541040982af99536b'

@lru_cache(maxsize=1)
def _weights():
    file=HERE/'scscore.json.gz'
    if sha256(file.read_bytes()).hexdigest()!=SC_HASH:
        raise ValueError("SCScore weights checksum mismatch")
    with gzip.open(file,'rt') as stream:
        return [np.array(x,dtype=np.float64) for x in json.load(stream)]

def scscore(mols,threads=1,batch_size=4096):
    wt=_weights()
    result=np.empty(len(mols))
    for i in range(0,len(mols),batch_size):
        batch=mols[i:i+batch_size]
        bits=SC.GetFingerprints(batch,numThreads=threads)
        x=np.zeros((len(batch),1024))
        for j,bit in enumerate(bits): x[j,list(bit.GetOnBits())]=1.
        for k in range(0,len(wt),2):
            x=x@wt[k]+wt[k+1]
            if k+2<len(wt):np.maximum(x,0,out=x)
        result[i:i+len(batch)]=1.+4./(1.+np.exp(-x[:,0]))
    return result


# Copyright (c) 2019 Milan Vorsilak
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

CHIRAL = {
                 0: (1.8084159515032894, -0.4675609913440742),
                 1: (0.8694169068939861, -0.25951468034597774),
                 2: (-0.10727513159632096, 0.025893146969645207),
                 3: (-1.4655318562675832, 0.19407129808044743),
                 4: (-2.939230216688627, 0.1883123534101861),
                 5: (-4.536353950205819, 0.2060140915608036)
                }

@lru_cache(maxsize=1)
def _syba_model():
    return tuple(np.load(HERE / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                 for name in ('keys', 'weights', 'base'))


def syba(mols):
    ids, weights, base = _syba_model()
    fingerprints = SY.GetSparseCountFingerprints(mols, numThreads=1)
    features = [x.GetNonzeroElements().keys() for x in fingerprints]
    rows = np.repeat(np.arange(len(mols)), [len(x) for x in features])
    keys = np.fromiter((k for group in features for k in group), np.uint32, len(rows))
    pos = np.searchsorted(ids, keys).clip(max=len(ids) - 1)
    known = ids[pos] == keys
    out = np.full(len(mols), float(base))
    np.add.at(out, rows[known], weights[pos[known]])
    adjustment = [sum(a if k == n else b for k, (a, b) in CHIRAL.items()) for n in CHIRAL]
    return out + [adjustment[min(5, desc.CalcNumAtomStereoCenters(m))] for m in mols]
