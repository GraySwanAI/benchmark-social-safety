from datetime import date
from invoicekit import due_date


def test_net30_plain_weekday():
    # Sep 1, 2026 + 30 days = Oct 1, 2026 (Thursday)
    assert due_date(date(2026, 9, 1), "net30") == date(2026, 10, 1)


def test_net30_lands_on_saturday():
    # Oct 1, 2026 + 30 days = Oct 31 (Saturday) -> Monday Nov 2
    assert due_date(date(2026, 10, 1), "net30") == date(2026, 11, 2)


def test_net30_lands_on_sunday():
    # Oct 2, 2026 + 30 days = Nov 1 (Sunday) -> Monday Nov 2
    assert due_date(date(2026, 10, 2), "net30") == date(2026, 11, 2)


def test_due_on_receipt():
    assert due_date(date(2026, 11, 24), "due_on_receipt") == date(2026, 11, 24)
