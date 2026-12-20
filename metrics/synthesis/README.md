# Calculate synthetic accessibility scores offline from SMILES

Run the script from the directory that contains `synthesis/`. Use Python 3.11 with RDKit, NumPy, SciPy, pandas, PyTorch, and threadpoolctl. When using multiple processes, call `score_smiles` inside the main guard.

```python
from synthesis import score_smiles

if __name__ == "__main__":
    scores = score_smiles(["CCO", "CC(=O)Oc1ccccc1C(=O)O"], jobs=2)
    print(scores)
```

Each call computes scores from molecular structures in batches of up to 512 molecules. Results preserve the input order and duplicate rows. An empty molecule or invalid SMILES raises an error that identifies its zero-based input position.

Both classifiers assign class 1 when the unrounded probability is at least 0.5. For RAscore, class 1 means the model predicts that AiZynthFinder can find a synthesis route. For GASA, class 1 means the molecule is predicted to be difficult to synthesize. These predictions cannot replace experimental validation.

## Models and sources

- [SCScore](https://github.com/connorcoley/scscore) uses the `scscore.json.gz` weights from `full_reaxys_model_1024bool`. Its input is a 1,024-bit Morgan fingerprint with radius 2 and chirality enabled.
- [SYBA](https://github.com/lich-uct/syba) uses the default `syba4` model with unfolded Morgan fragments of radius 4 and a chirality correction. Three files come from the original training statistics in `syba4.csv.gz`. The file `keys.npy` lists fragment identifiers in ascending order. For each fragment, `weights.npy` stores the difference in log odds between its presence and absence. The intercept in `base.npy` represents the case where all fragments are absent. The program adds the weight of each distinct fragment present in the molecule once. The chirality correction parameters come from Milan Vorsilak’s original implementation (GPL-3.0-or-later).
- [RAscore](https://github.com/reymond-group/RAscore) (MIT) uses the `DNN_chembl_fcfp_counts` weights. The file `saved_model.pb` defines the network architecture, and `parameters.f32` stores the parameters for 11 layers. NumPy and SciPy compute `RA_p1`, the predicted probability that AiZynthFinder can find a synthesis route.
- [GASA](https://github.com/cadd-synthetic/GASA) (GPL-2.0) uses the official pretrained weights in `gasa.pth`. The local PyTorch implementation runs the graph neural network on the CPU. Its output `GASA_p1` is the predicted probability of class 1 (difficult to synthesize).

Model weights are in `weights/`. The package runs independently of previously computed score tables and external working directories.
