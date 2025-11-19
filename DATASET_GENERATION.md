# BabyAI Dataset Generation Guide

This guide explains how to generate BabyAI datasets using the `make_dataset.py` script.

## Overview

The `make_dataset.py` script generates demonstration datasets for BabyAI environments using the built-in heuristic expert (bot). These datasets can be used for training imitation learning agents.

## Quick Start

Generate a dataset with default settings (1000 training episodes, 512 validation episodes):

```bash
python make_dataset.py --env BabyAI-GoToRedBallGrey-v0
```

## Common Usage Examples

### Generate a small dataset for testing
```bash
python make_dataset.py --env BabyAI-GoToRedBallGrey-v0 --episodes 100 --valid-episodes 50
```

### Generate a large dataset for training
```bash
python make_dataset.py --env BabyAI-GoToLocal-v0 --episodes 10000 --valid-episodes 1000
```

### Generate dataset with custom name
```bash
python make_dataset.py --env BabyAI-GoToObj-v0 --episodes 1000 --demos my_custom_dataset
```

### Generate dataset with specific seed for reproducibility
```bash
python make_dataset.py --env BabyAI-GoToRedBallGrey-v0 --episodes 1000 --seed 42
```

## Available Environments

Common BabyAI environments include:
- `BabyAI-GoToRedBallGrey-v0` - Simple navigation task (default)
- `BabyAI-GoToLocal-v0` - Local navigation
- `BabyAI-GoToObj-v0` - Object navigation
- `BabyAI-PickupLoc-v0` - Pickup task
- `BabyAI-PutNextLocal-v0` - Placement task

For a complete list, see the [BabyAI levels documentation](docs/iclr19_levels.md).

## Dataset Format

Each demonstration in the dataset is a tuple containing:
1. **mission**: String instruction (e.g., "go to the red ball")
2. **images**: Compressed numpy array of observations (using blosc)
3. **directions**: List of agent directions at each step
4. **actions**: List of actions taken by the agent

## Output Location

Datasets are saved in the `demos/` directory. The default naming convention is:
- Training: `demos/BabyAI-<ENV_NAME>_agent.pkl`
- Validation: `demos/BabyAI-<ENV_NAME>_agent_valid.pkl`

If you specify `--demos <name>`, the files will be:
- Training: `demos/<name>.pkl`
- Validation: `demos/<name>_valid.pkl`

## Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--env` | `BabyAI-GoToRedBallGrey-v0` | BabyAI environment name |
| `--episodes` | `1000` | Number of training episodes |
| `--valid-episodes` | `512` | Number of validation episodes |
| `--demos` | `None` | Custom dataset name |
| `--seed` | `0` | Random seed for reproducibility |
| `--log-interval` | `100` | Progress report interval |
| `--save-interval` | `10000` | Intermediate save interval (0 to disable) |
| `--filter-steps` | `0` | Filter demos with more steps than this (0 to disable) |

## Algorithm Details

The script uses the **BotAgent** (heuristic expert) to generate demonstrations:

1. **Environment Setup**: Creates the specified BabyAI environment
2. **Agent Initialization**: Loads the built-in bot agent that uses heuristic rules
3. **Episode Generation**: 
   - For each episode, the agent follows the mission instruction
   - Only successful episodes (reward > 0) are saved
   - Failed episodes are skipped and the environment is reset
4. **Data Collection**: Captures observations, directions, and actions at each step
5. **Compression**: Images are compressed using blosc for efficient storage
6. **Saving**: Demonstrations are saved as pickle files

## Notes

- The bot agent is deterministic and follows optimal policies for BabyAI tasks
- Only successful episodes are included in the dataset
- The script automatically handles failed missions by retrying
- Intermediate saves occur periodically to prevent data loss
- Validation demos use a different seed (1e9) to ensure separation from training data

## Troubleshooting

If you encounter issues:

1. **Import errors**: Make sure BabyAI is installed (`pip install -e .`)
2. **Environment not found**: Check that the environment name is correct (format: `BabyAI-<LEVEL>-v0`)
3. **Storage path**: Set `BABYAI_STORAGE` environment variable if you want demos saved elsewhere
4. **Memory issues**: Reduce `--save-interval` or `--episodes` for large datasets

## Using the Generated Dataset

After generation, you can use the dataset for imitation learning:

```bash
python scripts/train_il.py --env BabyAI-GoToRedBallGrey-v0 --demos BabyAI-GoToRedBallGrey-v0_agent
```

See `scripts/README.md` for more details on training with the generated datasets.

