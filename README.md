# NPPAD Fault Localization Workbench

[中文说明](README.zh-CN.md)

This repository plans a reproducible evaluation of fault-source localization on public NPPAD pressurized-water-reactor simulations. Stage 1 asks whether ordinary measurements can identify the affected side after a known simulated steam-generator tube rupture, and whether graph topology improves that decision under matched conditions.

| Current scope | Entry point |
| --- | --- |
| Stage 1 task definition, controls and acceptance criteria | [Stage 1 design](docs/stage1/README.md) |
| Dataset provenance, source alignment and local paths | [Data guide](data/README.md) |
| Three papers needed for the design | [References](docs/stage1/references.md) |
| Repository history | [Changelog](CHANGELOG.md) |

## Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync --locked
uv run --locked python --version
```

The project pins Python 3.12.14. The Stage 1 environment is dependency-free and the repository currently contains the design and acceptance criteria.

## License and data

The original materials in this repository are available under the [MIT License](LICENSE). NPPAD is maintained by its authors and retains its [upstream license](https://github.com/thu-inet/NuclearPowerPlantAccidentData/blob/a8d54ed0ed2c037bd39938d51f46c8f0df94b002/LICENSE). Obtain data from that source and keep raw data, local results, credentials and private materials in ignored paths.
