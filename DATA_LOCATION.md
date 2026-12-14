# Data Location

Raw VisDrone2019 detection splits live locally inside `data/raw/VisDrone2019/` (gitignored):

```text
data/raw/VisDrone2019/
├── VisDrone2019-DET-train/      # 6,471 images + annotations
├── VisDrone2019-DET-val/        # 548 images + annotations (official DET val split)
├── VisDrone2019-DET-test-dev/   # 1,610 images + annotations (held-out DET test split)
└── VisDrone2019-VID-val/        # 7 labeled MOT video sequences (2,846 frames, from VisDrone2019-MOT-val.zip)
```

`VisDrone2019-VID-val/` holds both `sequences/` and `annotations/` used by `cpp/build/Release/visdrone_track_cli.exe` and `scripts/08_eval_mot.py`.

To point scripts to another dataset location (for example on Google Colab Pro), set `VISDRONE_DATA_ROOT`:

```bash
export VISDRONE_DATA_ROOT="/content/datasets/VisDrone2019"
```
