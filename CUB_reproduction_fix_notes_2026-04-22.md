# CUB Reproduction Fix Notes

Date: 2026-04-22

This note records only the changes I made in this session to help reproduce the `422/AptGCD-master` CUB experiment. It does not try to describe unrelated local edits made before or after this session.

## Goal

The purpose of these changes was not to redesign the method, but to make the existing CUB training path actually runnable in the current environment:

- local dataset stored inside this repo
- single visible GPU (`cuda:0`)
- repo-provided DINO warmup weights
- no dependency on hardcoded machine-specific paths

## Most Important Fix: `torch/respmvit.py`

File: [torch/respmvit.py](/root/autodl-tmp/422/AptGCD-master/torch/respmvit.py:102)

### Problem

The attention code for `res_prompt` had a wrong `permute` call:

- `self.qkv(res_prompt).reshape(B, N, 3, self.num_heads, C // self.num_heads)` creates a 5-D tensor
- but the original code used `.permute(2, 0, 4)`, which only specifies 3 dimensions
- this causes a runtime crash as soon as the model reaches the prompt-attention branch

Observed error during smoke test:

```text
RuntimeError: permute(sparse_coo): number of dimensions in the tensor input
does not match the length of the desired ordering of dimensions
```

### Fix

I changed the `res_prompt` path to use the same layout as the normal `qkv` path:

```python
qkv_res_prompt = self.qkv(res_prompt).reshape(
    B, N, 3, self.num_heads, C // self.num_heads
).permute(2, 0, 3, 1, 4)
```

### Why this matters

This is the key code-level bug that prevented the training loop from running. After this fix, the CUB smoke run moved past initialization and entered real batch training.

## `torch/train.py`

File: [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:1)

### 1. Removed hardcoded device assumptions

The original code contained machine-specific CUDA usage:

- hardcoded `cuda:6`
- multiple direct `.cuda()` calls

I changed this to use a resolved runtime device:

- added `--device`, defaulting to `cuda`
- resolve to CPU automatically if CUDA is unavailable
- move tensors and modules with `.to(device)`
- keep `torch.cuda.set_device(...)` only when the resolved device is CUDA

Relevant area: [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:60), [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:381)

### 2. Fixed `PatchPrompter` device allocation

The prompt mask used to be created with direct `.cuda()`, which breaks on other devices.

I changed it to allocate on the input tensor device:

```python
fg_in_patch = torch.zeros(..., device=x.device, dtype=x.dtype)
```

Relevant area: [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:49)

### 3. Reworked warmup weight loading

The original code mixed two different initialization paths:

- optional `--warmup_model_dir`
- hardcoded `/pretrain_model/scars.pt`

This was risky for CUB and also machine-specific.

I changed it so that:

- the script can auto-detect `pretrained/dino_vitbase16_pretrain.pth`
- it can still use `--warmup_model_dir` if explicitly provided
- loading is done through a helper that unwraps common checkpoint layouts and strips prefixes like `module.`, `backbone.`, `student.`, `teacher.`
- the hardcoded `/pretrain_model/scars.pt` load was removed

Relevant area: [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:70), [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:100), [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:407)

### 4. Propagated device into train/test functions

The training and evaluation loops now receive the selected device explicitly instead of relying on hidden CUDA assumptions.

Relevant area: [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:118), [torch/train.py](/root/autodl-tmp/422/AptGCD-master/torch/train.py:307)

## `torch/model.py`

File: [torch/model.py](/root/autodl-tmp/422/AptGCD-master/torch/model.py:58)

### 1. Removed hardcoded `cuda:4`

`SupConLoss`, `info_nce_logits`, and `initial_qhat` were tied to `cuda:4`.

I changed them to infer device from runtime tensors or from CUDA availability:

- `device = features.device`
- `info_nce_logits(..., device=None)` defaults to `features.device`
- `initial_qhat(..., device=None)` now creates the tensor on the selected device

Relevant area: [torch/model.py](/root/autodl-tmp/422/AptGCD-master/torch/model.py:82), [torch/model.py](/root/autodl-tmp/422/AptGCD-master/torch/model.py:149), [torch/model.py](/root/autodl-tmp/422/AptGCD-master/torch/model.py:279)

### 2. Made short smoke runs safe

`DistillLoss` originally assumed:

```python
warmup_teacher_temp_epochs <= epochs
```

When running a 1-epoch smoke test with the default warmup of 30, it crashed with:

```text
ValueError: negative dimensions are not allowed
```

I fixed that by clamping:

```python
warmup_teacher_temp_epochs = min(warmup_teacher_temp_epochs, nepochs)
```

Relevant area: [torch/model.py](/root/autodl-tmp/422/AptGCD-master/torch/model.py:198)

## `torch/config.py`

File: [torch/config.py](/root/autodl-tmp/422/AptGCD-master/torch/config.py:1)

### Problem

The original config used fixed dataset paths such as:

- `/data/dataset/cub`

That does not match the current workspace, where CUB already exists under this repo:

- `422/AptGCD-master/datasets/CUB_200_2011`

### Fix

I changed config behavior so that:

- `cub_root` auto-resolves to this repo's `datasets/` directory if `CUB_200_2011` exists there
- `APTGCD_*` environment variables can override dataset roots
- `osr_split_dir` is now an absolute repo-local path
- `exp_root` is now an absolute repo-local path

This avoids silent path mismatches and makes runs reproducible from the repo directory.

Relevant area: [torch/config.py](/root/autodl-tmp/422/AptGCD-master/torch/config.py:5)

## `torch/data/imagenet.py`

File: [torch/data/imagenet.py](/root/autodl-tmp/422/AptGCD-master/torch/data/imagenet.py:1)

### Problem

This file had an import-time side effect:

```python
torchvision.datasets.ImageFolder("/data/zbp05/ZW/dataset/imagenet/val")
```

Even when training `cub`, importing `data.get_datasets` would import `imagenet.py`, which then immediately tried to access that nonexistent path and crashed before argument parsing or dataset selection finished.

### Fix

I removed that top-level line. This does not change ImageNet logic itself; it only removes an accidental import-time crash.

## `torch/util/cluster_and_log_utils.py`

File: [torch/util/cluster_and_log_utils.py](/root/autodl-tmp/422/AptGCD-master/torch/util/cluster_and_log_utils.py:7)

### Problem

Distributed logging helpers used direct `.cuda()` allocations.

### Fix

I changed them to infer the proper runtime device through a helper:

```python
def _dist_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

This keeps evaluation utilities from failing on different visible GPU setups.

## `torch/scripts/run_cub.sh`

File: [torch/scripts/run_cub.sh](/root/autodl-tmp/422/AptGCD-master/torch/scripts/run_cub.sh:1)

I made two functional changes:

- the script now first `cd` into the `torch/` directory relative to itself, so it can be launched from any current working directory
- it now explicitly passes `--warmup_model_dir '../pretrained/dino_vitbase16_pretrain.pth'`

This makes the CUB launch command much less fragile.

Important note:

- if the current `epochs` value in this script differs from the original repo value, that may reflect later local edits and is not necessarily part of the fix set documented here

## Validation Performed

I verified the modified code in the current environment:

### Environment

- conda env: `aptgcd`
- torch: `2.0.0+cu117`
- torchvision: `0.15.1+cu117`
- visible GPU count: `1`

### Dataset checks

The local CUB dataset loaded successfully with SSB splits:

- labelled train: `1498`
- unlabelled train: `4496`
- test: `5794`
- train classes: `100`
- unlabelled classes: `100`

### Runtime smoke test

After the fixes above, the CUB run:

- loaded the DINO warmup weights
- built the model successfully
- entered the actual training loop
- advanced through many training batches before being manually cut off by `timeout`

Example log: [log.txt](</root/autodl-tmp/422/AptGCD-master/dev_outputs/legogcd/log/cub_smoke_(22.04.2026_|_51.181)/log.txt>)

## Scope

These changes were intended as runnability and reproducibility fixes. They do not claim to be the final or only correct research setting. In particular:

- I did not intentionally change the core training objective
- I did not rewrite the prompt-transformer architecture
- the most algorithm-relevant code fix in this session was the `respmvit.py` prompt-attention `permute` correction
