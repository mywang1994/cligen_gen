from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors as D
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'molecules'
TARGETS = ['SARS', 'ROCK1', 'AA2AR']
MODELS = ['ClickGen', 'ClickGen-inpainting', 'BBAR', 'SynNet']
SEED = 114514
INIT_NOISE = 0.01
ECFP6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
ECFP6_WEIGHT, PROPERTY_WEIGHT = 0.20, 0.80


def ecfp6_distances(query, fingerprints):
    return DataStructs.BulkTanimotoSimilarity(query, fingerprints, returnDistance=True)


def molecular_properties(mol):
    n = mol.GetNumHeavyAtoms()
    return (D.CalcTPSA(mol), D.CalcFractionCSP3(mol), D.CalcKappa2(mol) / n,
            D.CalcChi3v(mol) / n, sum(a.GetIsAromatic() for a in mol.GetAtoms()) / n)


def features(smiles):
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    ecfp6 = list(ECFP6.GetFingerprints(mols))
    properties = np.array([molecular_properties(mol) for mol in mols])
    return properties, ecfp6


def scale(properties, ecfp6):
    n = len(ecfp6)
    total = sum(sum(ecfp6_distances(fp, ecfp6[:i])) for i, fp in enumerate(ecfp6) if i)
    mean, sd = properties.mean(0), properties.std(0)
    return mean, sd, pdist((properties - mean) / sd).mean(), 2 * total / (n * (n - 1))


def project(properties, ecfp6, scales, rng):
    mean, sd, property_scale, ecfp6_scale = scales
    x = (properties - mean) / sd
    perplexity = 100
    n, k = len(x), 3 * perplexity + 2
    edges = np.empty((n, k), np.int32)
    values = np.empty((n, k), np.float32)
    for start in range(0, n, 256):
        block = slice(start, start + 256)
        d = cdist(x[block], x) * (PROPERTY_WEIGHT / property_scale)
        for i, fp in enumerate(ecfp6[block]):
            d[i] += np.asarray(ecfp6_distances(fp, ecfp6)) * (ECFP6_WEIGHT / ecfp6_scale)
            d[i, start + i] = -1
        d = d.astype(values.dtype, copy=False)
        ix = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(d, ix, 1), axis=1, kind='stable')
        edges[block] = np.take_along_axis(ix, order, 1)
        values[block] = np.take_along_axis(d, edges[block], 1)
    values[:, 0] = 0
    graph = csr_matrix((values.ravel(), edges.ravel(), np.arange(n + 1) * k), shape=(n, n))
    with threadpool_limits(limits=4):
        pc = PCA(2, svd_solver='full').fit_transform(x.clip(-3.5, 3.5)).astype(np.float32)
        init = pc * (21 / pc[:, 0].std())
        init += rng.normal(0, INIT_NOISE * init[:, 0].std(), init.shape)
        return TSNE(metric='precomputed', init=init, perplexity=perplexity, max_iter=750,
                    angle=.6, random_state=SEED, learning_rate=50, early_exaggeration=1).fit_transform(graph)


def fit(job):
    target, real, scales = job
    gen = pd.read_csv(DATA / 'generated.csv')
    gen = gen[gen.target == target]
    if real:
        gen = gen[gen.model.isin(MODELS[:2])]
    ref = pd.read_csv(DATA / f'{"REAL" if real else "active"}_{target}.csv')
    properties, ecfp6 = features([*gen.SMILES, *ref.SMILES])
    rng = np.random.default_rng([SEED, int(real), TARGETS.index(target)])
    xy = project(properties, ecfp6, scales, rng)
    return gen, xy[:len(gen)], xy[len(gen):]


def draw(name, panels, real):
    targets = ['SARS-CoV-2 Mpro', 'ROCK1', 'AA2AR']
    models = MODELS[:2]
    rows, cols = (targets, models) if real else (models, targets)
    width, height = len(cols) * 5, len(rows) * (4.5 if real else 3.8)
    gutter = 0 if real else .95
    w, h = width + 1.8 + gutter, height + .45
    fig = Figure(figsize=(w, h))
    axes = fig.subplots(len(rows), len(cols))
    fig.subplots_adjust(1 - (.995*width + gutter)/w, .005*height/h, 1 - (.005*width + gutter)/w,
                        .995*height/h, wspace=.025, hspace=.028)
    style = dict(color='#20354a', weight='bold', fontsize=15)
    for ax, label in zip(axes[0], cols):
        ax.set_title(label, pad=11, **style)
    for ax, label in zip(axes[:, 0], rows):
        label = label.replace(' Mpro', '\nMpro').replace('-inpainting', '-\ninpainting')
        ax.set_ylabel(label, rotation=0, ha='right', va='center', labelpad=12, **style)
    panel_size = axes[0, 0].get_position().size * fig.get_size_inches()
    for t, (gen, xy, ref) in enumerate(panels):
        all_xy = np.vstack((xy, ref))
        center = (all_xy.min(0) + all_xy.max(0)) / 2
        radius = panel_size * max(np.ptp(all_xy, axis=0) / panel_size) * (.60 if real else .54)
        limits = np.column_stack((center - radius, center + radius))
        for m, model in enumerate(models):
            ax = axes[t, m] if real else axes[m, t]
            mask = gen.model == model
            if real:
                ax.set_facecolor('#eaeaf2')
                ax.scatter(*ref.T, s=20, color='#bf8f72', edgecolors='white', linewidths=.55)
                ax.scatter(*xy[mask].T, s=22, color='#647898', edgecolors='white', linewidths=.60)
            else:
                points = ax.scatter(*xy[mask].T, s=15, c=gen.Vina[mask], cmap='YlGnBu',
                                    vmin=-13.2, vmax=-7.1, linewidths=.12, edgecolors='white')
                ax.scatter(*ref.T, s=6, color='#ff6255', alpha=.77, linewidths=0)
                if t == len(targets) - 1:
                    cax = ax.inset_axes([1.045, 0, .038, 1])
                    fig.colorbar(points, cax=cax, ticks=range(-13, -7))
                    cax.tick_params(labelsize=15)
            ax.set(xticks=[], yticks=[], xlim=limits[0], ylim=limits[1])
            for spine in ax.spines.values():
                spine.set_visible(not real)
    fig.savefig(ROOT / f'{name}.png', dpi=300, metadata={'Software': None}, pil_kwargs={'dpi': None})


if __name__ == '__main__':
    gen = pd.read_csv(DATA / 'generated.csv')
    clicks = pd.concat([gen[gen.model == m] for m in MODELS[:2]])
    scales = scale(*features(clicks.SMILES))
    jobs = [(t, real, scales) for real in (True, False) for t in TARGETS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(fit, jobs))
    draw('figure4', results[:3], True)
    draw('figure6', results[3:], False)
