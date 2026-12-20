# Molecular Evaluation

Since the source data downloaded from the publisher’s website are somewhat disorganized and difficult to work with, use `metrics/plot_figures.py` to regenerate important figures from the molecular data included in this project.

## Download the data and model weights

Download [metrics-data-v1.zip](https://github.com/mywang1994/cligen_gen/releases/download/metrics_data/metrics-data-v1.zip) from the **metrics-v1** release. Save it in this `metrics/` directory.

From the repository root, run the following commands to extract the files.

```bash
cd metrics
python -m zipfile -e metrics-data-v1.zip .
```

After extraction, `figure06_docked.sdf` should be next to `plot_figures.py`, and `weights.npy` should be in `synthesis/weights/`.

The SHA-256 checksum of `metrics-data-v1.zip` is `f3776f111408fd2178d810fc5230e6ac73877b124cad186e7969a1cb48372b2f`.

## Start

Run these commands from `metrics/` using Python 3.11.

```bash
python -m pip install -r requirements.txt
python -B plot_figures.py --jobs 4
```

`--jobs` sets the number of worker processes 

## Output 

The script creates `figures/` if needed and saves each plot as a 240 dpi PNG.

| File | What the figure shows |
| --- | --- |
| [figure02.png](figures/figure02.png) | Distributions of eight molecular and fragment properties, including molecular weight, logP, and QED. |
| [figure03.png](figures/figure03.png) | Synthetic accessibility scores (SC-score, RA-score, GASA, and SYBA) for SynNet, BBAR, ClickGen, and ClickGen-inpainting. |
| [figure06.png](figures/figure06.png) | Docking scores, ligand efficiency, and maximum similarity across three targets. |
| [figure07.png](figures/figure07.png) | Root-mean-square deviation (RMSD) between generated poses and ideal poses for ClickGen and ClickGen-inpainting. |
