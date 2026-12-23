# ZarNet

Code for the paper **"ZarNet: A Quantization-Based Lightweight CNN Framework for Wheat Disease Classification"**
(IEEE Access, under review).

ZarNet is a lightweight convolutional neural network for five wheat leaf classes (black rust, brown rust,
healthy, Septoria, yellow rust), designed so that its predictions stay the same after static INT8
post-training quantization. It has 1.21 M parameters and needs 0.357 GMACs per 224 x 224 image.

This repository contains:

- the ZarNet model (`zarnet/model.py`);
- the image list and every split used in the paper (`splits/wheat_v2.csv`), plus a script that rebuilds
  the exact images from the five public datasets (`scripts/prepare_data.py`);
- training (`scripts/train.py`), FP32 and INT8 evaluation (`scripts/evaluate.py`) and a summary over
  seeds (`scripts/summarize.py`) for the main split and the leave-one-source-out (LOSO) folds.

No images or trained weights are stored in this repository.

## Installation

Python 3.11 or newer (the pinned NumPy needs 3.11). The paper's runs used Python 3.11 and the versions
pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For a CUDA build of PyTorch, install `torch` and `torchvision` from the PyTorch index first
(see <https://pytorch.org/get-started/locally/>). Training needs a GPU; evaluation also runs on CPU.

## Data

Download the five public datasets and extract each one into its own folder under one root:

| Folder under `--raw_root` | Name in the paper | Source | Licence |
|---|---|---|---|
| `cgiar_wheat_rust/` | CGIAR | <https://www.kaggle.com/datasets/shadabhussain/cgiar-computer-vision-for-crop-disease> | see the dataset page |
| `wheat_plant_diseases/` | Kaggle | <https://www.kaggle.com/datasets/kushagra3204/wheat-plant-diseases> | see the dataset page |
| `mendeley_iari_leaf_rust/` | Arya | <https://data.mendeley.com/datasets/th422bg4yd/1> | CC BY 4.0 |
| `mendeley_wheat_leaf_ethiopia/` | Ethiopia | <https://data.mendeley.com/datasets/wgd66f8n6h/1> | CC BY 4.0 |
| `nwrd/` | NWRD | <https://zenodo.org/records/21672928> | CC BY 4.0 |

The `dataset_path` column of `splits/wheat_v2.csv` gives each image's path relative to `--raw_root`, so
the folders must look like this (top levels only):

```
raw/
  cgiar_wheat_rust/train/train/{healthy_wheat,leaf_rust,stem_rust}/...
  wheat_plant_diseases/{train,valid,test}/<class folder>/...
  mendeley_iari_leaf_rust/WheatLeafRust/{train,val,test}/{control,diseased}/...
  mendeley_wheat_leaf_ethiopia/wheat_leaf/{Healthy,septoria,stripe_rust}/...
  nwrd/{train,test}/{images,masks}/...
```

The script stops and lists examples if any original image is missing. Then run:

```bash
python scripts/prepare_data.py --raw_root /path/to/raw --out data
```

This writes the 5,898 processed images to `data/images/` (upright RGB, long side at most 512 px, JPEG
quality 92; NWRD images are cut into 384 x 384 tiles) and lays out one folder per split:

```
data/experiments/main/{train,valid,test}/<class>/            5037 / 561 / 300 images
data/experiments/loso_<fold>/{train,valid,heldout,nwrd}/<class>/   fold = cgiar, kaggle, arya, ethiopia
```

### Splits

`splits/wheat_v2.csv` has one row per image:

| Column | Meaning |
|---|---|
| `id` | file name of the processed image (`<id>.jpg`) |
| `label` | `black_rust`, `brown_rust`, `healthy`, `septoria` or `yellow_rust` |
| `source` | `cgiar`, `kaggle`, `arya`, `ethiopia` or `nwrd` |
| `dataset_path`, `crop` | original image under `--raw_root`; for NWRD tiles, `left,top,size` of the tile |
| `group` | near-duplicate group; all images of a group are in the same split |
| `split_main` | `train` / `val` / `test` of the main split |
| `loso_cgiar`, `loso_kaggle`, `loso_arya`, `loso_ethiopia` | per LOSO fold: `train` / `val` (training sources), `test` (the held-out source), `nwrd` (never trained on) or `excluded` |

How the images were cleaned and grouped:

- **Exact copies.** Images with identical RGB pixels were reduced to one copy.
- **Candidate pairs.** Near-duplicate candidates were found with a perceptual hash (Hamming distance
  at most 6) or DINOv2 ViT-S/14 embeddings (cosine similarity at least 0.95).
- **Same photograph.** A pair counts as the same photograph when either check passes:
  - the mean absolute RGB difference of 64 x 64 thumbnails is at most 3.0, over pixels that are not
    near-black in either image;
  - the embedding similarity is at least 0.95.
- **Similar only.** A hash match without either confirmation is a "similar" link. Both images are kept,
  in the same split.
- **Dark backgrounds.** Some pairs have both images on dark backgrounds, meaning at least 40% of
  pixels below luminance 25/255. For these pairs only the pixel check counts, because on black
  backgrounds (mostly Arya) the hash and the embeddings also match different leaves. If the pixel check
  fails, the pair stays unlinked.
- **Removal across sources.** A same-photograph cluster that spans sources keeps only the images of the
  highest-priority source. The other images are removed and appear in no split.
- **Grouping.** Images linked within one source are all kept and form one group with their links.
  Tiles cut from the same NWRD photograph form one group.
- **Partition.** Splits are assigned by group, never by image.

**Main split.** All five sources contribute to training.
- **Test:** 60 images per class (300 in total), spread as evenly as possible over the sources that
  have the class.
- **Validation:** a stratified 10% of the remaining images, per class and source.
- **Training:** groups spanning more than one class-and-source cell go to training.

**LOSO folds.** All images of one source are held out, and NWRD is never used for training. When CGIAR
or Kaggle is held out, the five images of the other source that share a group with held-out images
are excluded.

## Training

The recipe is in `configs/zarnet.yaml`:
- 100 epochs, AdamW (learning rate 1e-3, weight decay 5e-4), batch size 32
- 5 warm-up epochs, then cosine decay
- label smoothing 0.1, mixed precision
- a sampler that weights every class equally, and every source equally within a class

The checkpoint with the best validation accuracy (earliest on ties) is kept. Test scores are logged
each epoch for the curves only.

```bash
# main split, the three seeds of the paper
for seed in 42 0 123; do
  python scripts/train.py --exp_dir data/experiments/main --seed $seed
done

# leave-one-source-out folds
for fold in cgiar kaggle arya ethiopia; do
  for seed in 42 0 123; do
    python scripts/train.py --exp_dir data/experiments/loso_$fold --seed $seed
  done
done
```

Runs are written to `<exp_dir>/runs/zarnet/zarnet_seed<seed>/`. A run that stops resumes from `last.pth`
when the same command is run again. In our tests, the same seed on the same GPU gave identical results;
PyTorch does not guarantee this for every CUDA operation or across GPU types.

## Evaluation and INT8 quantization

```bash
python scripts/evaluate.py --ckpt data/experiments/main/runs/zarnet/zarnet_seed42/best_model.pth \
    --exp_dir data/experiments/main --int8
```

This scores the FP32 model and two static INT8 models built with ONNX Runtime. Both INT8 models use:
- QDQ format;
- signed INT8 weights and activations, symmetric (zero-point 0);
- min-max calibration on 60 training images per class (seed 0).

`int8_pertensor` uses one scale per weight tensor, and `int8_perchannel` uses one scale per output channel. For every set the script reports:
- accuracy and macro-F1 (over the classes present);
- per-class recall;
- ECE before and after temperature scaling;
- selective prediction at confidence 0.9.

Outputs are saved next to the checkpoint: `shift_eval.json`, the ONNX models and per-image predictions.

Summarize all evaluated runs (mean ± SD over seeds, and the share of predictions changed by INT8):

```bash
python scripts/summarize.py --exp_root data/experiments
```

## Pretrained model

`weights/` holds one trained ZarNet model for testing: the main-split model trained with seed 0.
Its test accuracy equals the mean of the paper's three seeds. The folder contains:
- `zarnet_fp32.pth`, the PyTorch checkpoint;
- `zarnet_int8_perchannel.onnx` and `zarnet_int8_pertensor.onnx`, the static INT8 models built by
  `scripts/evaluate.py --int8`;
- `test_metrics.json`, the full evaluation output;
- `SHA256SUMS`, the checksums.

On the 300 test images, test accuracy is 90.7% in FP32, 90.7% with INT8 per-tensor and 90.7% with
INT8 per-channel.

Load a checkpoint in PyTorch:

```python
import torch
from zarnet import build_model

ck = torch.load("weights/zarnet_fp32.pth", map_location="cpu", weights_only=False)
model = build_model().eval()
model.load_state_dict(ck["model_state_dict"])
```

Run the INT8 model with ONNX Runtime. The input is a 224 x 224 RGB image, resized to 256 and
center-cropped, with ImageNet normalization, shape `(N, 3, 224, 224)`:

```python
import onnxruntime as ort
sess = ort.InferenceSession("weights/zarnet_int8_perchannel.onnx")
logits = sess.run(None, {"input": x})[0]  # x: float32 numpy array
```

Score a released checkpoint on your rebuilt data with
`python scripts/evaluate.py --ckpt weights/zarnet_fp32.pth --exp_dir data/experiments/main`.

## Reproduction check

We tested this code against the code that produced the paper:
- The rebuilt images are byte-identical to the paper's images, and all five splits contain the same files.
- ZarNet's initial weights for a given seed are identical.
- Two training epochs give identical losses and accuracies.
- On a paper checkpoint (main split, seed 42), the scores and predictions are identical: test accuracy 92.3% in FP32 and 92.0% after INT8 per-channel quantization, with 1 of 300 predictions changed.

## Not included

The paper also reports results that this repository does not reproduce:
- the pretrained baselines (MobileNetV2, MobileNetV3-Small, ShuffleNetV2, GhostNet);
- ACR CNN, which is available from its authors;
- the architecture and training ablations;
- smartphone latency and on-device agreement;
- INT16 and robustness experiments.

## Citation

```bibtex
@article{waheed2026zarnet,
  title   = {ZarNet: A Quantization-Based Lightweight CNN Framework for Wheat Disease Classification},
  author  = {Waheed, Hamza and Khan, Suleman and Iqbal, Maryam and others},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences.
