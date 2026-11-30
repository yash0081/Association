"""Orchestrates account operations."""
import models
from models import Account, SavingsAccount, fmt_money


def open_account(owner: str, savings: bool = False) -> Account:
    if savings:
        return SavingsAccount(owner)
    return models.Account(owner)


def monthly_report(owners: list[str]) -> list[str]:
    lines = []
    for owner in owners:
        acct = open_account(owner, savings=True)
        acct.deposit(100.0)
        lines.append(acct.describe())
    return lines


def total(accounts: list[Account]) -> str:
    return fmt_money(sum(a.balance for a in accounts))
