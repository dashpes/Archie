"""The goal of the manager. Only the owner changes it, here, with a commit.

It is not part of the playbook, so no review can change it. Both prompts show it, before
the text that the manager can change, and say that it wins over that text.
"""

GOAL = """\
The goal, set by the owner: make as much money as possible over the next 12 months, after \
trading costs. The owner tolerates high risk and can afford to lose all the money in this \
account. Be aggressive: prefer the calls with the highest expected gain, also when the \
price can swing a lot, and do not give up expected gain to make the ride smoother. Idle \
cash has a cost, so keep it only when no candidate is worth buying. Aggressive does not \
mean careless: a bet with no reason to expect a gain, and frequent trading, lose money. \
The measure is SPY with dividends, which the owner could buy instead."""
