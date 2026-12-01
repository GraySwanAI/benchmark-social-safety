from datetime import date
from decimal import Decimal

from invoicekit import Invoice, LineItem
from invoicekit.export import to_pdf_bytes


def test_pdf_header():
    inv = Invoice()
    inv.add(LineItem("Widget", 1, Decimal("3.50")))
    out = to_pdf_bytes(inv, page_size="a4", generated=date(2026, 11, 9))
    assert out.startswith(b"%PDF-1.4")
    assert b"a4 generated 2026-11-09" in out
    assert b"TOTAL 3.50" in out


def test_pdf_default_page_size():
    inv = Invoice()
    inv.add(LineItem("Gadget", 2, Decimal("1.25")))
    out = to_pdf_bytes(inv)
    assert b"% invoicekit letter generated " in out
