# Reinforcement Learning Robot

An interactive inverse reinforcement learning simulation in a small grid-world maze. The agent learns state values from user feedback about its actions and the states it reaches.

## Project files

- `reinforcement_learning_robot.py` — simulation and interactive command-line entry point.
- `requirements.txt` — Python dependencies.

## Setup

Use Python 3 and install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Run

```bash
python3 reinforcement_learning_robot.py
```

During each episode, enter `g` or `b` when prompted to give feedback. The simulation prints the maze and learned state values, then displays plots for episode steps and rewards. A graphical environment is needed to display the plots.
