# LIR

Official repository for **LIR**, a learning-based method for heterogeneous UAV–UGV cooperative routing and task allocation.

## Release Status

This repository currently provides a partial release of the pretrained model checkpoints used in our experiments. These checkpoints are made available to support verification of the reported results and demonstrate the reproducibility of the proposed method.

At the current stage, only selected model weights and evaluation scripts are publicly available. The complete source code, training pipeline, experimental configurations, and additional pretrained checkpoints will be released after the associated paper is publicly available.

## Available Resources

The current release includes:

* Selected pretrained model checkpoints
* Greedy decoding evaluation
* Sampling-based decoding evaluation
* Team-size generalization evaluation
* Decoding-parameter sweep scripts

## Evaluation

Run all commands from the root directory of this repository.

### Sampling-Based Evaluation

The following command evaluates the pretrained model on 100 problem instances using sampling-based decoding with 10,240 samples per instance:

```bash
python scripts/evaluate.py \
    --checkpoint outputs/u1g1_LIR/best.pt \
    --n-instances 100 \
    --strategy sampling \
    --n-samples 10240 \
    --sample-batch-size 256
```

For Windows PowerShell, the command can also be written on one line:

```powershell
python scripts/evaluate.py --checkpoint outputs/u1g1_LIR/best.pt --n-instances 100 --strategy sampling --n-samples 10240 --sample-batch-size 256
```

### Greedy Evaluation

The following command evaluates the same checkpoint using greedy decoding:

```bash
python scripts/evaluate.py \
    --checkpoint outputs/u1g1_LIR/best.pt \
    --n-instances 100 \
    --strategy greedy
```

Windows PowerShell:

```powershell
python scripts/evaluate.py --checkpoint outputs/u1g1_LIR/best.pt --n-instances 100 --strategy greedy
```

### Team-Size Generalization Evaluation

The following command evaluates whether a checkpoint trained under one team configuration can generalize to larger heterogeneous teams.

In this example, the model is evaluated on the following team configurations:

* 5 UAVs and 3 UGVs
* 6 UAVs and 4 UGVs

```bash
python scripts/eval_team_generalization_decoding_sweep.py \
    --checkpoint outputs/u4g2_LIR/best.pt \
    --team-configs 5,3 6,4 \
    --problem-uav-graph-size 75 \
    --problem-ugv-graph-size 25 \
    --n-instances 100 \
    --batch-size 16 \
    --sample-batch-size 128
```

Windows PowerShell:

```powershell
python scripts/eval_team_generalization_decoding_sweep.py --checkpoint "outputs\u4g2_LIR\best.pt" --team-configs 5,3 6,4 --problem-uav-graph-size 75 --problem-ugv-graph-size 25 --n-instances 100 --batch-size 16 --sample-batch-size 128
```

Please replace the checkpoint path when the model file is stored in a different directory.

For example, an absolute Windows path can be used as follows:

```powershell
python scripts/eval_team_generalization_decoding_sweep.py --checkpoint "D:\muavugv_project\outputs\u4g2_LIR\best.pt" --team-configs 5,3 6,4 --problem-uav-graph-size 75 --problem-ugv-graph-size 25 --n-instances 100 --batch-size 16 --sample-batch-size 128
```

## Main Arguments

| Argument                   | Description                                                    |
| -------------------------- | -------------------------------------------------------------- |
| `--checkpoint`             | Path to the pretrained model checkpoint                        |
| `--n-instances`            | Number of problem instances used for evaluation                |
| `--strategy greedy`        | Uses deterministic greedy decoding                             |
| `--strategy sampling`      | Uses sampling-based decoding                                   |
| `--n-samples`              | Number of sampled solutions generated for each instance        |
| `--sample-batch-size`      | Number of sampled solutions processed in each batch            |
| `--team-configs`           | UAV–UGV team configurations used for generalization evaluation |
| `--problem-uav-graph-size` | Number of UAV-associated task nodes                            |
| `--problem-ugv-graph-size` | Number of UGV-associated task nodes                            |
| `--batch-size`             | Number of problem instances processed simultaneously           |

## Checkpoint Notice

The released checkpoint files are intended for academic evaluation and result verification. They may depend on the model architecture and configuration included in this repository.

A checkpoint should be evaluated using the corresponding model settings. Loading a checkpoint with an incompatible architecture, embedding dimension, team configuration, or decoder may result in parameter mismatch errors.

## Full Code Release

The current repository is a partial research release. The following materials will be made publicly available after the paper is published:

* Complete model implementation
* Full training pipeline
* Complete configuration files
* Data generation procedures
* Ablation-study implementations
* Additional pretrained checkpoints
* Instructions for reproducing the main experimental results

## Citation

The citation information will be added after the paper becomes publicly available.

```bibtex
@article{LIR,
  title   = {To be updated},
  author  = {To be updated},
  journal = {To be updated},
  year    = {To be updated}
}
```

## License

The released materials are provided for academic research and evaluation purposes. License information will be updated together with the complete public release.

## Contact

For questions regarding the released checkpoints or evaluation procedure, please open an issue in this repository.
