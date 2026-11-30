"""Account domain models."""
from __future__ import annotations

import math


def fmt_money(amount: float) -> str:
    """Format an amount with two decimals."""
    return f"{amount:.2f}"


class Account:
    """A plain bank account."""

    def __init__(self, owner: str, balance: float = 0.0) -> None:
        self.owner = owner
        self.balance = balance

    def deposit(self, amount: float) -> float:
        self.balance += amount
        return self.balance

    def describe(self) -> str:
        return f"{self.owner}: {fmt_money(self.balance)}"


class SavingsAccount(Account):
    """An account that accrues interest."""

    rate = 0.02

    def accrue(self) -> float:
        interest = math.floor(self.balance * self.rate)
        return self.deposit(interest)
