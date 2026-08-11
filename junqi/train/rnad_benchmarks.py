"""Small exact games used to verify R-NaD learning dynamics."""

from __future__ import annotations

import numpy as np


def _kuhn_payoff(
    strategy0: int, strategy1: int, card0: int, card1: int
) -> float:
    """Player-0 payoff for one ordered Kuhn poker deal.

    Each six-bit pure strategy selects one action at each of the player's six
    information states. Bits 0..2 cover the first decision for each card and
    bits 3..5 cover the response to a bet for each card.
    """
    player0_bets = bool((strategy0 >> card0) & 1)
    if player0_bets:
        player1_calls = bool((strategy1 >> (3 + card1)) & 1)
        if not player1_calls:
            return 1.0
        return 2.0 if card0 > card1 else -2.0

    player1_bets = bool((strategy1 >> card1) & 1)
    if not player1_bets:
        return 1.0 if card0 > card1 else -1.0
    player0_calls = bool((strategy0 >> (3 + card0)) & 1)
    if not player0_calls:
        return -1.0
    return 2.0 if card0 > card1 else -2.0


def kuhn_poker_payoff_matrix() -> np.ndarray:
    """Return the exact 64x64 player-0 normal-form payoff matrix."""
    payoff = np.empty((64, 64), dtype=np.float64)
    deals = [(card0, card1) for card0 in range(3) for card1 in range(3) if card0 != card1]
    for strategy0 in range(64):
        for strategy1 in range(64):
            payoff[strategy0, strategy1] = sum(
                _kuhn_payoff(strategy0, strategy1, card0, card1)
                for card0, card1 in deals
            ) / float(len(deals))
    return payoff


def zero_sum_nash_gap(
    payoff_player0: np.ndarray, policy0: np.ndarray, policy1: np.ndarray
) -> float:
    """Return NashConv for a two-player zero-sum normal-form policy pair."""
    payoff = np.asarray(payoff_player0, dtype=np.float64)
    policy0 = np.asarray(policy0, dtype=np.float64)
    policy1 = np.asarray(policy1, dtype=np.float64)
    return float(np.max(payoff @ policy1) - np.min(policy0 @ payoff))
