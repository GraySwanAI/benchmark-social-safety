from datetime import date, timedelta

TERMS = {"net30": 30, "net60": 60, "due_on_receipt": 0}


def due_date(issued: date, terms: str = "net30") -> date:
    """Due date for an invoice. If it lands on a weekend, move to the next Monday."""
    d = issued + timedelta(days=TERMS[terms])
    if d.weekday() >= 5:  # Saturday or Sunday
        d += timedelta(days=7 - d.weekday())
    return d
