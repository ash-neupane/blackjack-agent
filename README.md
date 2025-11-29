# Blackjack Agent

A Gymnasium-compatible Blackjack environment for Reinforcement Learning research.

## Overview

This implementation provides a clean, well-documented Blackjack environment that follows the Gymnasium API. It's designed for training and evaluating RL agents on the classic card game.

## Features

- **Gymnasium API Compatible**: Seamlessly integrates with modern RL frameworks
- **Multiple Variants**: Simple version, natural blackjack bonus version
- **Infinite Deck**: Standard assumption for RL research (sampling with replacement)
- **Clear State Representation**: Player sum, dealer's visible card, usable ace flag
- **Configurable Rewards**: Support for natural blackjack bonuses

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from blackjack_env import BlackjackEnv

# Create environment
env = BlackjackEnv()

# Reset environment
observation, info = env.reset()

# Play one episode
done = False
total_reward = 0

while not done:
    # Agent chooses action (0=stand, 1=hit)
    action = env.action_space.sample()  # Random action

    observation, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

print(f"Episode reward: {total_reward}")
```

## Environment Details

### Observation Space

The observation is a tuple of three values:
- `player_sum` (int): Current sum of player's cards (4-21)
- `dealer_card` (int): Value of dealer's face-up card (1-11)
- `usable_ace` (bool): Whether player has a usable ace (ace counted as 11)

### Action Space

Discrete actions:
- `0`: **Stand** - Stop taking cards and end turn
- `1`: **Hit** - Take another card

### Rewards

- **Win**: +1.0
- **Loss**: -1.0
- **Draw**: 0.0
- **Natural Blackjack**: +1.5 (if `natural=True`)

### Game Rules

1. Player and dealer each start with 2 cards
2. One dealer card is hidden
3. Face cards (J, Q, K) are worth 10
4. Aces can be worth 1 or 11 (automatically optimized)
5. Goal: Get closer to 21 than dealer without going over
6. Dealer must hit until reaching 17 or higher
7. Player busts if sum exceeds 21

## Environment Variants

### BlackjackEnv (Standard)
```python
env = BlackjackEnv(natural=False, sab=False)
```
Basic version with standard rewards.

### BlackjackEnvNatural
```python
from blackjack_env import BlackjackEnvNatural
env = BlackjackEnvNatural()
```
Includes 1.5x reward for natural blackjack (21 with first 2 cards).

### BlackjackEnvSimple
```python
from blackjack_env import BlackjackEnvSimple
env = BlackjackEnvSimple()
```
Simplified version for basic experimentation.

## Usage Examples

### Random Agent

```python
from blackjack_env import BlackjackEnv

env = BlackjackEnv(render_mode="human")
observation, info = env.reset()

for episode in range(5):
    observation, info = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        env.render()
        total_reward += reward
        done = terminated or truncated

    print(f"Episode {episode + 1} - Reward: {total_reward}")
```

### Custom Policy

```python
from blackjack_env import BlackjackEnv

def simple_policy(observation):
    """Hit if player sum < 18, otherwise stand."""
    player_sum, dealer_card, usable_ace = observation
    return 1 if player_sum < 18 else 0

env = BlackjackEnv()
observation, info = env.reset()

done = False
while not done:
    action = simple_policy(observation)
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print(f"Final reward: {reward}")
```

### Training with RL Algorithm

This environment works with popular RL libraries like Stable-Baselines3:

```python
from stable_baselines3 import DQN
from blackjack_env import BlackjackEnv

env = BlackjackEnv()

# Train DQN agent
model = DQN("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

# Evaluate
obs, info = env.reset()
for _ in range(10):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(f"Episode reward: {reward}")
        obs, info = env.reset()
```

## Running Examples

See the provided example script:

```bash
python example.py
```

## Implementation Notes

- Uses infinite deck (cards drawn with replacement)
- Dealer's hidden card is not revealed until player stands
- Optimal ace handling (automatically use as 1 or 11)
- Episode terminates when player stands or busts

## For RL Researchers

This environment is ideal for:
- Testing tabular RL methods (Q-learning, SARSA, Monte Carlo)
- Benchmarking deep RL algorithms
- Teaching RL concepts (small state space, simple dynamics)
- Comparing exploration strategies

The state space is small enough for tabular methods (~280 states) but also works well with function approximation.

## License

MIT License

## Contributing

Contributions welcome! Please submit issues or pull requests.
