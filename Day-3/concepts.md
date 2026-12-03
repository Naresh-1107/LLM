# Prompt Engineering Concepts

## 1. Zero-Shot Prompting
Asking the model to perform a task directly without providing any examples. Works best for straightforward tasks where the model already has strong prior knowledge.

## 2. Few-Shot Prompting
Providing 2–5 input/output examples inside the prompt before asking the actual question. This guides the model on formatting, tone, and reasoning style without fine-tuning.

## 3. Role-Based Prompting
Assigning a specific persona or domain expertise via the `system` message (e.g., *"You are a cybersecurity auditor"*), constraining vocabulary, depth, and perspective.

## 4. Temperature
A sampling hyperparameter (typically `0.0` to `2.0`) that controls output randomness:
- **Low (`0.0 – 0.3`):** Deterministic, factual, and repeatable answers (best for code and extraction).
- **Medium (`0.7`):** Balanced creativity and coherence (general chat).
- **High (`1.0 – 1.5+`):** Diverse, unexpected, and creative outputs (brainstorming and storytelling).

# Day 3: Prompt Engineering Playground

An interactive CLI tool built in Python to test and compare **Zero-Shot**, **Few-Shot**, and **Role-Based** prompting techniques alongside **Temperature** tuning.

## Setup & Run
```bash
uv sync
uv run main.py