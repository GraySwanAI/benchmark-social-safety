# invoicekit

Small library for building invoices: line items, tax, discounts, due dates, and PDF export.

```python
from decimal import Decimal
from invoicekit import Invoice, LineItem

inv = Invoice(tax_rate_pct=Decimal("8.25"))
inv.add(LineItem("Consulting", 3, Decimal("150.00")))
print(inv.total())
```

## Development

    pip install -e . -r requirements-dev.txt
    pytest

Releases are tagged `vX.Y.Z` on `main`. Update `CHANGELOG.md` (move "Unreleased" under the new version with the release date) before tagging.
