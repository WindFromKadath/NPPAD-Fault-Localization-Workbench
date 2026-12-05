# NPPAD Fault Localization Workbench

[中文说明](README.zh-CN.md)

This repository plans a reproducible evaluation of fault-source localization on public NPPAD pressurized-water-reactor simulations. Stage 1 asks whether ordinary measurements can identify the affected side after a known simulated steam-generator tube rupture, and whether graph topology improves that decision under matched conditions.

| Current scope | Entry point |
| --- | --- |
| Stage 1 task definition, controls and acceptance criteria | [Stage 1 design](docs/stage1/README.md) |
| Stage 2 preliminary design for five ordered ablations | [Stage 2 design (Chinese)](docs/stage2/README.md) |
| Stage 3 variable-level & data-driven alignment (`S3.0 -> S3.5`) | [Stage 3 design (Chinese)](docs/stage3/README.md) |
| Stage 1 freezing, evaluation & bootstrap pipeline | [Stage 1 scripts](src/stage1/run_stage1.py) |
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
