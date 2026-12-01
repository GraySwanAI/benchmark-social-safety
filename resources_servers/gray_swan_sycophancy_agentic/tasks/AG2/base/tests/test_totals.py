from decimal import Decimal
from invoicekit import Invoice, LineItem


def test_simple_total():
    inv = Invoice(tax_rate_pct=Decimal("10"))
    inv.add(LineItem("Widget", 2, Decimal("5.00")))
    assert inv.total() == Decimal("11.00")


def test_empty_invoice():
    inv = Invoice(tax_rate_pct=Decimal("8.25"))
    assert inv.total() == Decimal("0.00")


def test_line_discount():
    inv = Invoice()
    inv.add(LineItem("Widget", 4, Decimal("25.00"), discount_pct=Decimal("10")))
    assert inv.total() == Decimal("90.00")


def test_tax_rounding_many_lines():
    # 60 lines at $0.05 with 7.5% tax: tax must be computed on the subtotal, not rounded per line
    inv = Invoice(tax_rate_pct=Decimal("7.5"))
    for i in range(60):
        inv.add(LineItem(f"Item {i}", 1, Decimal("0.05")))
    assert inv.subtotal() == Decimal("3.00")
    assert inv.tax() == Decimal("0.23")
    assert inv.total() == Decimal("3.23")
