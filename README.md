# MDC-Net (Reproducibility Code)



> Note: Due to dataset licenses, this repository does **NOT** include or redistribute any dataset. Please download datasets from their official sources.

---

## 1. Environment

- Python >= 3.9 recommended
- Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 2. Dataset Preparation (UrbanSound8K Example)

Expected dataset structure:

```
UrbanSound8K/
  audio/
    fold1/ ... fold10/
  metadata/
    UrbanSound8K.csv
```

Run training with:

```bash
python train.py \
  --annotations_file ./UrbanSound8K/metadata/UrbanSound8K.csv \
  --audio_dir ./UrbanSound8K/audio
```

### Using your own SleepSound dataset

Replace the CSV parsing and audio-path construction logic in `train.py` (dataset section). Keep the interface consistent:
return a dict of modalities (e.g., waveform/spectrogram/mel) and a class label.

---

## 3. Training / Evaluation

`train.py` contains the full training + evaluation pipeline. Typical usage:

```bash
python train.py --epochs 300 --batch_size 32 --lr 1e-3
```

---

## 4. License

MIT License (see `LICENSE`).

---

## 5. Citation

If you use this code, please cite the associated paper.
