from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED

ROOT = Path(__file__).resolve().parent


def descriptors(pair):
    mol, fragment = map(Chem.MolFromSmiles, pair)
    values = [Descriptors.MolWt(fragment), Descriptors.MolWt(mol), Crippen.MolLogP(mol), QED.qed(mol)]
    return [*np.round(np.round(values, 6), 2),
            len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
            Lipinski.NumRotatableBonds(mol), Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)]


def properties(jobs):
    df = pd.read_csv(ROOT / "figure02_smi.csv")
    with Pool(jobs) as pool:
        rows = pool.map(descriptors, zip(df.SMILES, df.Mediate_SMILES), chunksize=100)
    return np.array(rows).T


def synthesis_scores(jobs):
    from synthesis import score_smiles

    df = pd.read_csv(ROOT / "figure03_smi.csv")
    scores = score_smiles(df.SMILES.tolist(), jobs=min(10, jobs))
    return scores.assign(model=df.model)


def pose_rmsd():

    ref = Chem.SDMolSupplier(str(ROOT / "figure07_ideal.sdf"), removeHs=True)
    gen = Chem.SDMolSupplier(str(ROOT / "figure07_gen.sdf"), removeHs=True)
    poses = {m.GetProp("_Name"): m for m in gen}
    if len(poses) != len(gen) or len(poses) != len(ref):
        raise ValueError("The SDF files have different pose counts or duplicate IDs")

    with Chem.ForwardSDMolSupplier(str(ROOT / "figure06_docked.sdf"), sanitize=False, removeHs=False) as sdf:
        labels = [(m.GetProp("candidate_ID"), m.GetProp("model")) for m in sdf
                  if m.GetProp("candidate_ID") in poses]
    groups = dict(labels)
    if len(labels) != len(groups) or groups.keys() != poses.keys():
        raise ValueError("The group assignments do not match the pose IDs")

    rows = []
    for a in ref:
        uid = a.GetProp("_Name")
        b = poses.pop(uid)
        if (Chem.MolToSmiles(a) != Chem.MolToSmiles(b)
                or [atom.GetAtomicNum() for atom in a.GetAtoms()] != [atom.GetAtomicNum() for atom in b.GetAtoms()]
                or not np.array_equal(Chem.GetAdjacencyMatrix(a, useBO=True),
                                      Chem.GetAdjacencyMatrix(b, useBO=True))):
            raise ValueError(f"Molecule or atom order mismatch for {uid}")
        delta = a.GetConformer().GetPositions() - b.GetConformer().GetPositions()
        rmsd = np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))
        rows.append((groups[uid], rmsd))
    return pd.DataFrame(rows, columns=["method", "rmsd"])
