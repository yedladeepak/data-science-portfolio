"""Translate churn probabilities into a retention-campaign decision.

Assumptions (editable): every contacted customer receives a retention offer that
costs the company `offer_cost`. If the customer really was going to churn, the
offer keeps them with probability `success_rate`, saving `months_saved` months
of their monthly bill. Contacting a customer who would have stayed anyway only
costs the offer.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BusinessCase:
    offer_cost: float = 50.0      # $ per contacted customer (discount + contact)
    success_rate: float = 0.35    # share of real churners the offer retains
    months_saved: int = 12        # revenue horizon of a retained customer


def expected_profit(y_true, targeted, monthly, case: BusinessCase) -> float:
    gain = y_true * targeted * case.success_rate * case.months_saved * monthly
    return float(gain.sum() - targeted.sum() * case.offer_cost)


def profit_curve(y_true, proba, monthly, case: BusinessCase) -> pd.DataFrame:
    rows = []
    for t in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        targeted = (proba >= t).astype(int)
        caught = (targeted * y_true).sum()
        rows.append({"threshold": t,
                     "profit": expected_profit(y_true, targeted, monthly, case),
                     "n_targeted": int(targeted.sum()),
                     "recall": caught / max(y_true.sum(), 1),
                     "precision": caught / max(targeted.sum(), 1)})
    return pd.DataFrame(rows)
