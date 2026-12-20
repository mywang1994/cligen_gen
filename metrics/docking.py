from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from vina import Vina

ROOT = Path(__file__).resolve().parent
CENTERS = {
    "SARS": [-20.096294, 18.843618, -27.393765],
    "ROCK1": [5.118958, -2.798042, -3.440500],
    "AA2AR": [0.204760, 98.276600, 53.330640],
}
FP = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=2048)


def to_pdbqt(mol):
    """Ring closure points use index 0 and carry their own coordinates."""
    xyz = mol.GetConformer().GetPositions()
    lines = []
    for line in mol.GetProp("VINA_TREE").splitlines():
        if line.startswith("ATOM "):
            _, serial, index, name, charge, kind, *extra = line.split()
            i = int(index)
            x, y, z = xyz[i - 1] if i else map(float, extra)
            line = (f"ATOM  {int(serial):5d} {name:^4} UNL     1    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00  {charge:>8} {kind:<2}")
        lines.append(line)
    return "\n".join(lines) + "\n"


def read_poses():
    poses = {}
    with Chem.ForwardSDMolSupplier(str(ROOT / "figure06_docked.sdf"), removeHs=False) as sdf:
        for mol in sdf:
            key = tuple(mol.GetProp(k) for k in ("SMILES", "target", "model"))
            if key in poses or Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False) != key[0]:
                raise ValueError(f"Duplicate pose or structure mismatch for {mol.GetProp('candidate_ID')}")
            poses[key] = to_pdbqt(mol)
    return poses


def score_batch(task):
    target, rows = task
    vina = Vina(sf_name="vina", cpu=1, seed=210614, verbosity=0)
    vina.set_receptor(str(ROOT / f"{target}.pdbqt"))
    vina.compute_vina_maps(center=CENTERS[target], box_size=[24, 24, 24], spacing=0.375)
    path = ROOT / "active_molecules" / f"{target}.smi"
    active = [Chem.MolFromSmiles(s.split()[0]) for s in path.read_text().splitlines() if s.strip()]
    references = list(FP.GetFingerprints(active, numThreads=1))

    results = []
    for index, smiles, pose in rows:
        mol = Chem.MolFromSmiles(smiles)
        vina.set_ligand_from_string(pose)
        score = float(vina.score()[0])
        le = -score / mol.GetNumHeavyAtoms()
        similarity = max(DataStructs.BulkTanimotoSimilarity(FP.GetFingerprint(mol), references))
        results.append((index, score, le, similarity))
    return results


def docking_metrics(jobs):
    df = pd.read_csv(ROOT / "figure06_smi.csv")
    poses = read_poses()
    keys = list(zip(df.SMILES, df.target, df.model))
    if len(poses) != len(keys) or set(poses) != set(keys):
        raise ValueError("Molecules, targets, and groups must match one-to-one across the CSV and SDF files")
    batches = []
    for target, group in df.groupby("target", sort=False):
        rows = [(i, df.at[i, "SMILES"], poses[keys[i]]) for i in group.index]
        batches.extend((target, rows[k::jobs]) for k in range(min(jobs, len(rows))))
    with Pool(jobs) as pool:
        records = [row for batch in pool.map(score_batch, batches, chunksize=1) for row in batch]
    metrics = pd.DataFrame(records, columns=["index", "score", "le", "similarity"]).set_index("index")
    if not np.isfinite(metrics.to_numpy()).all():
        raise ValueError("Docking results contain non-finite values")
    return df.join(metrics)
