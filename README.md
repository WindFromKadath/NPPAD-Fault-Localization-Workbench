# NPPAD Fault Localization Workbench

[中文说明](README.zh-CN.md)

This repository plans a reproducible evaluation of fault-source localization on public NPPAD pressurized-water-reactor simulations. Stage 1 asks whether ordinary measurements can identify the affected side after a known simulated steam-generator tube rupture, and whether graph topology improves that decision under matched conditions.

| Current scope | Entry point |
| --- | --- |
| Stage 1 task definition, controls and acceptance criteria | [Stage 1 design](docs/stage1/README.md) |
| Stage 2 completed five-step region-level ablation (`E1–E5.1`, 18 regions) | [Stage 2 design (Chinese)](docs/stage2/README.md) |
| Stage 3 completed variable-level & data-driven alignment (`S3.0–S3.5`, 70 vars) | [Stage 3 overview (Chinese)](docs/stage3/README.md) · [Final Summary](docs/stage3/stage3_final_summary.md) |
| Stage 4 completed minimal-prior graph learning (`S4.0–S4.4`, full 86-var online pool) | [Stage 4 overview (Chinese)](docs/stage4/README.md) · [Final Summary](docs/stage4/stage4_final_summary.md) · [External Alignment](docs/stage4/sichuan-alignment.md) |
| Stage 5 variable-power transfer and FLB counterexample | [Protocol](docs/stage5/README.md) · [12-class closeout](docs/stage5/closeout.md) |
| Stage 1–4 reproducible execution pipelines | [Stage 1](src/stage1/run_stage1.py) · [Stage 2 (`E5.1`)](src/stage2/run_e5_1.py) · [Stage 3 (`S3.5`)](src/stage3/build_s3_5_final_overview.py) · [Stage 4 (`S4.4`)](src/stage4/run_s4_4_error_and_alignment_audit.py) |
| 18-region & 96-variable physical graph builders & explorer | [Graph builders](src/graph/build_full_plant_graph.py) |
| Dataset provenance, source alignment and local paths | [Data guide](data/README.md) |
| Three papers needed for the design | [References](docs/stage1/references.md) |
| Repository history | [Changelog](CHANGELOG.md) |

## Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync --locked
uv run --locked python --version
```

The project pins Python 3.12.14. The base environment is dependency-free (`dependencies = []`) and the repository includes the Stage 1 execution pipeline (`src/stage1/`) alongside the 18-region / 96-variable physical graph builders and interactive explorer (`src/graph/`).

## License and data

The original materials in this repository are available under the [MIT License](LICENSE). NPPAD is maintained by its authors and retains its [upstream license](https://github.com/thu-inet/NuclearPowerPlantAccidentData/blob/a8d54ed0ed2c037bd39938d51f46c8f0df94b002/LICENSE). Obtain data from that source and keep raw data, local results, credentials and private materials in ignored paths.
