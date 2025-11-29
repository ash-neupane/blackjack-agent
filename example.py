"""
Example usage of the Blackjack environment for RL research.

This script demonstrates:
1. Basic environment usage
2. Random agent
3. Simple policy agent
4. Statistics collection
"""

from blackjack_env import BlackjackEnv, BlackjackEnvNatural
import numpy as np


def random_agent_demo(num_episodes=10):
    """Demonstrate a random agent playing blackjack."""
    print("\n" + "="*60)
    print("RANDOM AGENT DEMO")
    print("="*60)

    env = BlackjackEnv(render_mode="human")
    rewards = []

    for episode in range(num_episodes):
        observation, info = env.reset()
        done = False
        total_reward = 0

        print(f"\n--- Episode {episode + 1} ---")
        env.render()

        while not done:
            # Random action
            action = env.action_space.sample()
            action_name = "HIT" if action == 1 else "STAND"
            print(f"Action: {action_name}")

            observation, reward, terminated, truncated, info = env.step(action)
            env.render()

            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        print(f"Episode {episode + 1} final reward: {total_reward}")

    print(f"\nRandom Agent Stats (n={num_episodes}):")
    print(f"  Average Reward: {np.mean(rewards):.3f}")
    print(f"  Win Rate: {(np.array(rewards) > 0).sum() / num_episodes:.1%}")


def simple_policy_agent_demo(num_episodes=1000):
    """Demonstrate a simple policy: hit if sum < 18, otherwise stand."""
    print("\n" + "="*60)
    print("SIMPLE POLICY AGENT DEMO")
    print("="*60)
    print("Policy: Hit if player_sum < 18, otherwise Stand\n")

    env = BlackjackEnv()
    rewards = []

    for episode in range(num_episodes):
        observation, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            player_sum, dealer_card, usable_ace = observation

            # Simple policy: hit if sum < 18
            action = 1 if player_sum < 18 else 0

            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)

    # Calculate statistics
    rewards = np.array(rewards)
    wins = (rewards > 0).sum()
    losses = (rewards < 0).sum()
    draws = (rewards == 0).sum()

    print(f"Simple Policy Agent Stats (n={num_episodes}):")
    print(f"  Average Reward: {np.mean(rewards):.3f}")
    print(f"  Win Rate: {wins / num_episodes:.1%}")
    print(f"  Loss Rate: {losses / num_episodes:.1%}")
    print(f"  Draw Rate: {draws / num_episodes:.1%}")


def optimal_strategy_demo(num_episodes=10000):
    """
    Demonstrate a near-optimal strategy based on basic blackjack strategy.

    This uses simplified basic strategy rules:
    - Hit on hard totals < 17
    - Hit on soft totals < 18
    - Stand otherwise
    """
    print("\n" + "="*60)
    print("BASIC STRATEGY AGENT DEMO")
    print("="*60)
    print("Using simplified basic blackjack strategy\n")

    env = BlackjackEnv()
    rewards = []

    for episode in range(num_episodes):
        observation, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            player_sum, dealer_card, usable_ace = observation

            # Basic strategy (simplified)
            if usable_ace:
                # Soft hand (have usable ace)
                action = 1 if player_sum < 18 else 0
            else:
                # Hard hand (no usable ace)
                action = 1 if player_sum < 17 else 0

            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)

    # Calculate statistics
    rewards = np.array(rewards)
    wins = (rewards > 0).sum()
    losses = (rewards < 0).sum()
    draws = (rewards == 0).sum()

    print(f"Basic Strategy Agent Stats (n={num_episodes}):")
    print(f"  Average Reward: {np.mean(rewards):.4f}")
    print(f"  Win Rate: {wins / num_episodes:.2%}")
    print(f"  Loss Rate: {losses / num_episodes:.2%}")
    print(f"  Draw Rate: {draws / num_episodes:.2%}")
    print(f"  95% CI: [{np.mean(rewards) - 1.96*np.std(rewards)/np.sqrt(num_episodes):.4f}, "
          f"{np.mean(rewards) + 1.96*np.std(rewards)/np.sqrt(num_episodes):.4f}]")


def compare_environments():
    """Compare standard vs natural blackjack environments."""
    print("\n" + "="*60)
    print("ENVIRONMENT COMPARISON")
    print("="*60)

    num_episodes = 5000

    # Standard environment
    env_standard = BlackjackEnv(natural=False)
    rewards_standard = []

    for _ in range(num_episodes):
        obs, info = env_standard.reset()
        done = False
        total_reward = 0

        while not done:
            player_sum, dealer_card, usable_ace = obs
            action = 1 if (usable_ace and player_sum < 18) or (not usable_ace and player_sum < 17) else 0
            obs, reward, terminated, truncated, info = env_standard.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards_standard.append(total_reward)

    # Natural environment (with blackjack bonus)
    env_natural = BlackjackEnvNatural()
    rewards_natural = []

    for _ in range(num_episodes):
        obs, info = env_natural.reset()
        done = False
        total_reward = 0

        while not done:
            player_sum, dealer_card, usable_ace = obs
            action = 1 if (usable_ace and player_sum < 18) or (not usable_ace and player_sum < 17) else 0
            obs, reward, terminated, truncated, info = env_natural.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards_natural.append(total_reward)

    print(f"\nStandard Blackjack (n={num_episodes}):")
    print(f"  Average Reward: {np.mean(rewards_standard):.4f}")

    print(f"\nBlackjack with Natural Bonus (n={num_episodes}):")
    print(f"  Average Reward: {np.mean(rewards_natural):.4f}")

    print(f"\nDifference: {np.mean(rewards_natural) - np.mean(rewards_standard):.4f}")


def main():
    """Run all demonstrations."""
    print("\n" + "="*60)
    print("BLACKJACK ENVIRONMENT DEMONSTRATION")
    print("="*60)

    # Run demos
    random_agent_demo(num_episodes=5)
    simple_policy_agent_demo(num_episodes=1000)
    optimal_strategy_demo(num_episodes=10000)
    compare_environments()

    print("\n" + "="*60)
    print("DEMONSTRATION COMPLETE")
    print("="*60)
    print("\nThis environment is ready for RL training!")
    print("Try training with Q-learning, SARSA, DQN, or other RL algorithms.")


if __name__ == "__main__":
    main()
