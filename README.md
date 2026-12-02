# Emergency Vehicle Priority using DQN and GenAI

## Overview
SUMO-based single-intersection simulation comparing fixed-time, rule-based,
and DQN traffic-signal control for ambulance priority, with an LLM assistant
that generates validated scenarios and result summaries.

## Requirements
- Linux, Python 3.10+
- SUMO installed on the system (provides `sumo` and `sumo-gui`)
- `pip install -r requirements.txt`

## Setup
1. python3 -m venv .venv && source .venv/bin/activate
2. pip install -r requirements.txt
3. cp .env.example .env and add your OpenRouter API key

## Run
- Fixed vs rule-based analysis: python experiments/analyze_phase4.py
- Train DQN: python -m experiments.train_dqn
- Evaluate DQN: python -m experiments.evaluate_dqn
- Interactive DQN demo: python -m experiments.demo_dqn_gui
- GenAI-assisted demo: python -m experiments.demo_genai_dqn

## Results
Mean ambulance travel time: fixed-time 57.17 s, rule-based 40.50 s, DQN 33.33 s.
Mean ambulance waiting time: 18.17 s, 2.00 s, 0.00 s.

## Limitations
Single intersection, one ambulance, six training/evaluation departure times.
