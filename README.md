# RVLoss: Runoff Vote Loss for Self-Supervised LiDAR Scene Flow Estimation

[Shiming Wang](https://www.tudelft.nl/staff/s.wang.15/)<sup>1</sup>, [Liangliang Nan](https://3d.bk.tudelft.nl/liangliang/)<sup>1</sup>, [Julian F. P. Kooij](https://jkooij.github.io/)<sup>1</sup>, [Holger Caesar](https://sites.google.com/it-caesar.de/homepage/)<sup>1</sup>, [Yancong Lin](https://yanconglin.github.io/)<sup>2</sup>

<sup>1</sup>TU Delft, the Netherlands &nbsp; <sup>2</sup>University of Nottingham, UK

**NeurIPS 2026** · [Paper (arXiv)](https://arxiv.org/abs/2608.18864) · [Project page](https://tudelft-iv.github.io/RVLoss/) · [Models (Hugging Face)](https://huggingface.co/ShimingWang/RVLoss)

RVLoss is a self-supervised loss for feed-forward LiDAR scene flow. Instead of nearest-neighbour Chamfer matching, it runs a two-stage *runoff vote* per point cluster (top-k voting over nearest-neighbour displacements, then top-1 voting over the compensated candidates) and turns the winner into cluster-wise rigid and free-form pseudo-labels. It trains existing backbones (DeFlow, DeltaFlow) without changing their architecture.

This repository is built on [OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow). Everything that is not RVLoss-specific (data processing, backbones, evaluation, leaderboard submission) follows OpenSceneFlow; see [README_OpenSceneFlow.md](README_OpenSceneFlow.md) for the full documentation.

## Where RVLoss lives

| File | Content |
|---|---|
| [`src/lossfuncs/selfsupervise.py`](src/lossfuncs/selfsupervise.py) | `histflowLoss` (RVLoss), `voting_topk`, `voting_top1`, `vote_refinement_module` |
| [`src/autolabel.py`](src/autolabel.py) | `histflow_auto` (HDBSCAN cluster labels for AV2), `histflow_auto_waymo` |
| [`src/trainer.py`](src/trainer.py) | RVLoss training step and the optional runoff-vote refinement at evaluation (`eval_with_refinement`) |

In code and configs the loss is called `histflowLoss` and its label source `histflow_auto`.

## Installation

```bash
git clone https://github.com/tudelft-iv/RVLoss.git
cd RVLoss && conda env create -f environment.yaml
conda activate opensf
```

`environment.yaml` is the OpenSceneFlow environment plus `pytorch3d` (used for the k-NN search in RVLoss). Docker and CUDA-extension notes are in [README_OpenSceneFlow.md](README_OpenSceneFlow.md#0-installation).

## Data

1. Download and convert the dataset to `.h5` as described in [dataprocess/README.md](dataprocess/README.md).
2. Generate the cluster labels RVLoss uses (HDBSCAN, `min_cluster_size=20`, `cluster_selection_epsilon=0.7`, `alpha=1.1`), stored under the `cluster` key:

```bash
python process.py --data_dir data/av2/h5py/sensor/train --scene_range 0,701
```

Run the same command on `val` as well if you want the runoff-vote refinement at evaluation time.

## Pretrained models

The two AV2 checkpoints from the paper are on [Hugging Face](https://huggingface.co/ShimingWang/RVLoss). They are standard OpenSceneFlow checkpoints and load directly with `eval.py` and `save.py`.

| Checkpoint | Backbone | Input frames | AV2 test, mean dynamic normalized EPE ↓ | AV2 val ↓ |
|---|---|---:|---:|---:|
| [`deltaflow-rvloss-av2.ckpt`](https://huggingface.co/ShimingWang/RVLoss/resolve/main/deltaflow-rvloss-av2.ckpt) | DeltaFlow | 5 | **0.163** | 0.179 |
| [`deflow-rvloss-av2.ckpt`](https://huggingface.co/ShimingWang/RVLoss/resolve/main/deflow-rvloss-av2.ckpt) | DeFlow | 2 | 0.256 | 0.262 |

```bash
wget https://huggingface.co/ShimingWang/RVLoss/resolve/main/deltaflow-rvloss-av2.ckpt
python eval.py checkpoint=deltaflow-rvloss-av2.ckpt dataset_path=data/av2/h5py/sensor data_mode=val
```

## Training

DeltaFlow + RVLoss (the main AV2 model; about 3 days on 4× A40):

```bash
python train.py model=deltaflow epochs=20 batch_size=16 num_frames=5 train_aug=True \
  "voxel_size=[0.15, 0.15, 0.15]" "point_cloud_range=[-38.4, -38.4, -3, 38.4, 38.4, 3]" \
  optimizer.lr=2e-3 +optimizer.scheduler.name=WarmupCosLR \
  loss_fn=histflowLoss +ssl_label=histflow_auto \
  "+loss_cfg={num_stage: 2, topk: [10, 1], voting_size: 256, loss_type: offsets+knn}" \
  train_data=data/av2/h5py/sensor/train val_data=data/av2/h5py/sensor/val
```

DeFlow + RVLoss (used for the ablations):

```bash
python train.py model=deflow epochs=12 batch_size=16 \
  optimizer.lr=2e-4 +optimizer.scheduler.name=StepLR +optimizer.scheduler.step_size=9 \
  loss_fn=histflowLoss +ssl_label=histflow_auto \
  "+loss_cfg={num_stage: 2, topk: [10, 1], voting_size: 256, loss_type: offsets+knn}" \
  train_data=data/av2/h5py/sensor/train val_data=data/av2/h5py/sensor/val
```

`topk: [10, 1]` is the runoff vote (k = 10 in the first stage, top-1 in the second), `voting_size` the number of voting bins per axis, and `loss_type: offsets+knn` supervises with both the rigid and the free-form pseudo-labels. Add `eval_with_refinement=True` to also log the refined flow during validation.

## Evaluation

```bash
# AV2 val
python eval.py checkpoint=/path/to/model.ckpt dataset_path=data/av2/h5py/sensor data_mode=val

# AV2 val with offline runoff-vote refinement of the predicted flow (paper, Sec. A.6)
python eval.py checkpoint=/path/to/model.ckpt dataset_path=data/av2/h5py/sensor data_mode=val \
  +eval_with_refinement=True +ssl_label=histflow_auto \
  "+loss_cfg={num_stage: 2, topk: [10, 1], voting_size: 256, loss_type: offsets+knn}"
```

For test-set submission to the public leaderboard, see [README_OpenSceneFlow.md](README_OpenSceneFlow.md#submit-result-to-public-leaderboard).

## Citation

```bibtex
@inproceedings{wang2026rvloss,
  title     = {{RVLoss}: Runoff Vote Loss for Self-Supervised {LiDAR} Scene Flow Estimation},
  author    = {Wang, Shiming and Nan, Liangliang and Kooij, Julian F. P. and Caesar, Holger and Lin, Yancong},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

Please also cite [OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow#cite-us) and the backbone you use.

## Acknowledgements

Built on [OpenSceneFlow](https://github.com/KTH-RPL/OpenSceneFlow) (BSD-3-Clause, see [LICENSE](LICENSE)). This work was supported by the 3D Urban Understanding (3DUU) Lab funded by the TU Delft AI Initiative.
