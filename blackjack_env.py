"""
Blackjack Environment for Reinforcement Learning Research

A Gymnasium-compatible implementation of the classic Blackjack card game.
Suitable for training and evaluating RL agents.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, Optional


class BlackjackEnv(gym.Env):
    """
    Blackjack Environment following Gymnasium API.

    Description:
        The agent plays Blackjack against a dealer. The goal is to get a hand
        value as close to 21 as possible without exceeding it (busting).

    Observation Space:
        Tuple: (player_sum, dealer_card, usable_ace)
        - player_sum: Current sum of player's cards (4-21)
        - dealer_card: Value of dealer's face-up card (1-11)
        - usable_ace: Whether player has a usable ace (0 or 1)

    Action Space:
        Discrete(2):
        - 0: Stand (stop taking cards)
        - 1: Hit (take another card)

    Rewards:
        - Win: +1
        - Loss: -1
        - Draw: 0
        - Blackjack (natural 21): +1.5

    Starting State:
        Player and dealer each receive 2 cards. One dealer card is hidden.

    Episode Termination:
        - Player stands
        - Player busts (sum > 21)
        - Player gets blackjack
    """

    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(self, natural: bool = False, sab: bool = False, render_mode: Optional[str] = None):
        """
        Initialize the Blackjack environment.

        Args:
            natural: Whether to give a 1.5x reward for blackjack (natural 21)
            sab: Whether to use Sutton and Barto's version (dealer shows ace, peek for blackjack)
            render_mode: Mode for rendering ("human" or None)
        """
        super().__init__()

        self.natural = natural
        self.sab = sab
        self.render_mode = render_mode

        # Define action and observation spaces
        self.action_space = spaces.Discrete(2)

        # Observation: (player_sum, dealer_card, usable_ace)
        self.observation_space = spaces.Tuple((
            spaces.Discrete(32),  # player sum: 0-31 (effectively 4-21)
            spaces.Discrete(11),  # dealer card: 1-11
            spaces.Discrete(2),   # usable ace: 0 or 1
        ))

        self.reset()

    def _draw_card(self) -> int:
        """Draw a card from an infinite deck."""
        card = np.random.randint(1, 14)
        return min(card, 10)  # Face cards (J, Q, K) are worth 10

    def _draw_hand(self) -> list:
        """Draw a starting hand of 2 cards."""
        return [self._draw_card(), self._draw_card()]

    def _usable_ace(self, hand: list) -> bool:
        """Check if the hand has a usable ace (ace counted as 11 without busting)."""
        return 1 in hand and sum(hand) + 10 <= 21

    def _sum_hand(self, hand: list) -> int:
        """Calculate the value of a hand, accounting for aces."""
        total = sum(hand)
        # If there's an ace and using it as 11 doesn't bust, use it
        if self._usable_ace(hand):
            total += 10
        return total

    def _is_bust(self, hand: list) -> bool:
        """Check if hand value exceeds 21."""
        return self._sum_hand(hand) > 21

    def _is_natural(self, hand: list) -> bool:
        """Check if hand is a natural blackjack (21 with 2 cards)."""
        return sorted(hand) == [1, 10] and len(hand) == 2

    def _get_obs(self) -> Tuple[int, int, int]:
        """Get the current observation."""
        return (
            self._sum_hand(self.player),
            self.dealer[0],
            int(self._usable_ace(self.player))
        )

    def _get_info(self) -> Dict[str, Any]:
        """Get additional info about the current state."""
        return {
            "player_hand": self.player.copy(),
            "dealer_hand": self.dealer.copy() if self.done else [self.dealer[0]],
            "player_sum": self._sum_hand(self.player),
            "dealer_sum": self._sum_hand(self.dealer) if self.done else None,
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[Tuple[int, int, int], Dict[str, Any]]:
        """
        Reset the environment to a new game.

        Returns:
            observation: Initial observation
            info: Additional information
        """
        super().reset(seed=seed)

        self.player = self._draw_hand()
        self.dealer = self._draw_hand()
        self.done = False

        # In Sutton & Barto version, if dealer shows ace and has blackjack, game ends
        if self.sab and self._is_natural(self.dealer):
            self.done = True

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> Tuple[Tuple[int, int, int], float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.

        Args:
            action: 0 for stand, 1 for hit

        Returns:
            observation: Current observation
            reward: Reward for this step
            terminated: Whether episode ended
            truncated: Whether episode was truncated (always False)
            info: Additional information
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        if self.done:
            # Game already over, return current state with 0 reward
            return self._get_obs(), 0.0, True, False, self._get_info()

        reward = 0.0
        terminated = False

        if action == 1:  # Hit
            self.player.append(self._draw_card())

            if self._is_bust(self.player):
                # Player busts, loses
                reward = -1.0
                terminated = True
                self.done = True
            # If not bust, continue playing (reward=0, not terminated)

        else:  # Stand (action == 0)
            terminated = True
            self.done = True

            # Dealer's turn
            while self._sum_hand(self.dealer) < 17:
                self.dealer.append(self._draw_card())

            player_sum = self._sum_hand(self.player)
            dealer_sum = self._sum_hand(self.dealer)
            player_natural = self._is_natural(self.player)
            dealer_natural = self._is_natural(self.dealer)

            # Determine winner
            if self._is_bust(self.dealer):
                # Dealer busts, player wins
                reward = 1.0
            elif player_sum > dealer_sum:
                # Player has higher value
                reward = 1.0
            elif player_sum < dealer_sum:
                # Dealer has higher value
                reward = -1.0
            else:
                # Tie
                reward = 0.0

            # Apply natural blackjack bonus if enabled
            if self.natural and player_natural and not dealer_natural:
                reward = 1.5
            elif dealer_natural and not player_natural:
                reward = -1.0

        return self._get_obs(), reward, terminated, False, self._get_info()

    def render(self):
        """Render the current game state."""
        if self.render_mode == "human":
            player_sum = self._sum_hand(self.player)
            dealer_sum = self._sum_hand(self.dealer)
            usable_ace = self._usable_ace(self.player)

            print(f"\n{'='*40}")
            print(f"Player hand: {self.player} (sum: {player_sum}, usable ace: {usable_ace})")

            if self.done:
                print(f"Dealer hand: {self.dealer} (sum: {dealer_sum})")
            else:
                print(f"Dealer showing: [{self.dealer[0]}, ?]")
            print(f"{'='*40}\n")


class BlackjackEnvSimple(BlackjackEnv):
    """
    Simplified version of Blackjack for basic RL experimentation.
    Uses simpler reward structure and no natural blackjack bonuses.
    """

    def __init__(self, render_mode: Optional[str] = None):
        super().__init__(natural=False, sab=False, render_mode=render_mode)


class BlackjackEnvNatural(BlackjackEnv):
    """
    Blackjack environment with natural blackjack bonuses (1.5x reward).
    """

    def __init__(self, render_mode: Optional[str] = None):
        super().__init__(natural=True, sab=False, render_mode=render_mode)


# Register environments with Gymnasium
try:
    gym.register(
        id='Blackjack-v1',
        entry_point='blackjack_env:BlackjackEnv',
    )
    gym.register(
        id='BlackjackSimple-v1',
        entry_point='blackjack_env:BlackjackEnvSimple',
    )
    gym.register(
        id='BlackjackNatural-v1',
        entry_point='blackjack_env:BlackjackEnvNatural',
    )
except gym.error.Error:
    # Already registered
    pass
