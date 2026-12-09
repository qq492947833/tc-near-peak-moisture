# Basin influence and low-frequency spatial structure

[Publication figures](https://github.com/qq492947833/tc-near-peak-moisture/releases/tag/figures-20261210-s11-r01) include the compact Supplementary Figure 11. See the [plotting instructions](S11.md) and [standalone inputs and code](https://github.com/qq492947833/tc-near-peak-moisture/releases/download/figures-20261210-s11-r01/s11-replay.zip). The v2.1.8 packages retain the original rendering.

[Download the derived inputs and code](https://github.com/qq492947833/tc-near-peak-moisture/releases/download/v2.1.8/basin-lowfreq-replay-v2.1.8.zip). Extract the archive and run the following commands at its root. Use Python 3.11 with the [numerical dependencies](stats/requirements.txt). Figure export also uses Matplotlib, Pillow and Arial. Install lxml for the optional archive verification. The public verifier requires an exact match to every approved member digest.

```sh
python -B stats/replay.py --jobs 4 --out results
python -B plot_s11.py --out figures
```

For a checkout of the tagged source, add `--inputs PATH_TO_EXTRACTED/stats/inputs` to the first command. The [statistical methods](stats/README.md) describe the frozen paired records and derived spatial grids, sampling rules, upstream processing and numerical checks. This replay starts after field extraction and transformation.

[Archive definitions](archive/README.md) and the [entry index](archive/entry_index.csv) describe all three added sheets. [Figure inputs](figure_data_map.csv) link each plotted quantity to its full-precision record. Supplementary Figure 11 uses paired inner-minus-outer contrasts, separate phase intervals for signed temperature and descriptive radial differences in record-level RMS.

The reference rendering used Python 3.11.7, Matplotlib 3.8.0, FreeType 2.12.1, NumPy 1.26.4 and Pillow 10.2. For identical raster output use the same libraries and Arial files. SHA-256 for regular is edfbd22a3d088fc2f5d7c79b8c9c732df6dc878a60f0a80be0f92a3c7a634404 and for bold is 4d59199834e7439c67ea4949407639961060b21b173833f566eb60ac6fd8f5af. Font files are supplied by the user.

