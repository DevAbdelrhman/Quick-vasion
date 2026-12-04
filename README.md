# Quick-Vasion

**A neuro-symbolic toolkit for video understanding and spatial-temporal scene graphs**

Updated: December 4, 2026

Quick-Vasion processes video to identify objects, actions, and relationships over time. The repository includes model code, preprocessing utilities, training and evaluation scripts, and a demo notebook.

## Features

- Generate object masks and detections with GroundingDINO and SAM2 integrations.
- Learn visual and language representations for scene graph predicates.
- Prepare weakly supervised data from video captions and temporal specifications.
- Train and evaluate models with the supplied scripts and datasets.

## Repository Layout

| Path | Contents |
| --- | --- |
| `laser/` | Python package: preprocessing, models, training, and evaluation |
| `scripts/` | Training, evaluation, conversion, and preprocessing entry points |
| `demo/` | Video examples and inference notebook |
| `environments/` | Conda environment specifications |

The Python import namespace remains `laser` for compatibility with the modules and scripts in this repository.

## Setup

Python 3.10 or later is required. To install the package and its base dependencies:

```bash
python -m pip install -e .
```

The project also provides a Conda environment specification:

```bash
conda env create -f environments/laser_env.yml
conda activate laser_env
```

Model training and video preprocessing may require additional CUDA-enabled dependencies and external tools. See [`laser/preprocess/README.md`](laser/preprocess/README.md) and the environment files for details.

## Usage

Run the import smoke test:

```bash
python test.py
```

For an interactive example, open [`demo/inference.ipynb`](demo/inference.ipynb). Training and evaluation entry points are in `scripts/`, including `train_sgclip.py`, `eval_sgclip.py`, and `eval_sgclip_jax.py`.

## Data and Models

The repository does not include the full video datasets or model checkpoints. The original project data and pretrained model are available from [Hugging Face](https://huggingface.co/video-fm), including the [ESCA video dataset](https://huggingface.co/datasets/video-fm/ESCA-video-87K) and [SGCLIP model](https://huggingface.co/video-fm/vine_v0).

## Project Background

Quick-Vasion builds on the LASER research codebase and its work on weakly supervised spatial-temporal scene graph learning. See the [original paper](https://arxiv.org/abs/2304.07647) and [upstream repository](https://github.com/video-fm/LASER) for research context and attribution. Follow-up work is described in [ESCA](https://github.com/video-fm/ESCA).

```bibtex
@inproceedings{huang2025laser,
  title={LASER: A Neuro-Symbolic Framework for Learning Spatial-Temporal Scene Graphs with Weak Supervision},
  author={Huang, Jiani and Li, Ziyang and Naik, Mayur and Lim, Ser-Nam},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
```
