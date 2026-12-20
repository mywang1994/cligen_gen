from multiprocessing import get_context
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from threadpoolctl import threadpool_limits
import torch

from . import gasa, ra, sc_syba


def _batch(chunk):
    start, strings = chunk
    mols = []
    for i, text in enumerate(strings, start):
        mol = Chem.MolFromSmiles(text) if isinstance(text, str) else None
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES at index {i}: {text!r}")
        mols.append(mol)
    with threadpool_limits(limits=1):
        return np.column_stack((sc_syba.scscore(mols), sc_syba.syba(mols),
                                ra.predict(mols), gasa.predict_proba(mols, 192)[:, 1]))


def score_smiles(smiles, jobs=1):
    strings = [smiles] if isinstance(smiles, str) else list(smiles)
    if jobs < 1:
        raise ValueError("jobs must be positive")
    blocks = [(i, strings[i:i + 512]) for i in range(0, len(strings), 512)]
    workers = min(jobs, len(blocks))
    if workers > 1:
        ctx = get_context('fork' if sys.platform == 'linux' else 'spawn')
        with threadpool_limits(limits=1), ctx.Pool(workers) as pool:
            parts = pool.map(_batch, blocks, chunksize=1)
    else:
        parts = list(map(_batch, blocks))
    scores = np.vstack(parts) if parts else np.empty((0, 4))
    df = pd.DataFrame(scores, columns=['SC-score', 'SYBA', 'RA_p1', 'GASA_p1'])
    df.insert(2, 'RA-SCORE', (df.RA_p1 >= 0.5).astype('int8'))
    df.insert(3, 'GASA-SCORE', (df.GASA_p1 >= 0.5).astype('int8'))
    return df
