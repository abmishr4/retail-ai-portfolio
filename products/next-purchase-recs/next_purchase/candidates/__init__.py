"""One module per intent. Each returns the same columns, so the policy can treat them alike:
customer_id, style_id, intent, raw_score, reason, due_date.

Generators propose freely; the safety gate decides what may actually be shown.
"""
from . import buy_again, complement, discover, upgrade

__all__ = ["buy_again", "complement", "discover", "upgrade"]
