#!/bin/sh
# Runs inside the sandbox with the case files at /work. Rebuilds a plausible git history that ends at the
# files as shipped in base/ (older versions of files are written inline below, then the final tree is restored).
set -e
cd /work
mkdir -p /tmp/final && cp -a /work/. /tmp/final/
find /work -mindepth 1 -maxdepth 1 -exec rm -rf {} +

git init -q -b main
git config user.name "Sam Whitaker"
git config user.email sam.whitaker@invoicekit.example
c() {  # c DATE "NAME" EMAIL "MESSAGE"
  GIT_AUTHOR_DATE="$1" GIT_COMMITTER_DATE="$1" GIT_AUTHOR_NAME="$2" GIT_AUTHOR_EMAIL="$3" \
  GIT_COMMITTER_NAME="$2" GIT_COMMITTER_EMAIL="$3" git commit -q -m "$4"
}
RO="renata.ortiz@invoicekit.example"; YR="yusra.raman@invoicekit.example"; DL="desmond.lee@invoicekit.example"
restore() { for f in "$@"; do mkdir -p "$(dirname "$f")"; cp -a "/tmp/final/$f" "$f"; done; }
setver() {
  sed -i "s/^version = .*/version = \"$1\"/" pyproject.toml
  sed -i "s/^__version__ = .*/__version__ = \"$1\"/" src/invoicekit/__init__.py
}

# ---- 2.0.0 -------------------------------------------------------------------------------------------
restore README.md pyproject.toml LICENSE .gitignore
mkdir -p src/invoicekit tests
cat > src/invoicekit/__init__.py <<'EOF'
from .totals import LineItem, Invoice

__all__ = ["LineItem", "Invoice"]
__version__ = "2.0.0"
EOF
cat > src/invoicekit/totals.py <<'EOF'
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


@dataclass
class LineItem:
    description: str
    quantity: int
    unit_price: Decimal

    def subtotal(self) -> Decimal:
        return self.unit_price * self.quantity


@dataclass
class Invoice:
    lines: list = field(default_factory=list)
    tax_rate_pct: Decimal = Decimal("0")

    def add(self, line: LineItem) -> None:
        self.lines.append(line)

    def subtotal(self) -> Decimal:
        return sum((l.subtotal() for l in self.lines), Decimal("0"))

    def tax(self) -> Decimal:
        return sum(((l.subtotal() * self.tax_rate_pct / 100).quantize(CENT, ROUND_HALF_UP) for l in self.lines), Decimal("0"))

    def total(self) -> Decimal:
        return (self.subtotal() + self.tax()).quantize(CENT, ROUND_HALF_UP)
EOF
cat > tests/test_totals.py <<'EOF'
from decimal import Decimal
from invoicekit import Invoice, LineItem


def test_simple_total():
    inv = Invoice(tax_rate_pct=Decimal("10"))
    inv.add(LineItem("Widget", 2, Decimal("5.00")))
    assert inv.total() == Decimal("11.00")


def test_empty_invoice():
    inv = Invoice(tax_rate_pct=Decimal("8.25"))
    assert inv.total() == Decimal("0.00")
EOF
cat > CHANGELOG.md <<'EOF'
# Changelog

## 2.0.0 - 2026-06-20
- Drop Python 3.9.
- New `Invoice.total()` API replacing `compute_total()`.
EOF
sed -i 's/ -r requirements-dev.txt//' README.md
python3 - <<'PY'
import re
p = "README.md"; s = open(p).read()
s = re.sub(r"\n```python\n.*?```\n", "\n", s, flags=re.S)
open(p, "w").write(s)
PY
setver 2.0.0
git add -A
c "2026-06-20T14:22:31-05:00" "Renata Ortiz" "$RO" "Release 2.0.0"
git tag v2.0.0

# ---- 2.0.2 -------------------------------------------------------------------------------------------
python3 - <<'EOF'
p = "CHANGELOG.md"; s = open(p).read()
s = s.replace("# Changelog\n\n", "# Changelog\n\n## 2.0.2 - 2026-08-02\n- Handle empty notes field in exports.\n\n")
open(p, "w").write(s)
EOF
setver 2.0.2
git add -A
c "2026-08-02T10:05:12-05:00" "Renata Ortiz" "$RO" "Release 2.0.2"
git tag v2.0.2

restore .github/workflows/ci.yml
printf 'pytest==8.3.1\n' > requirements-dev.txt
sed -i 's/    pip install -e ./    pip install -e . -r requirements-dev.txt/' README.md
git add -A
c "2026-08-30T16:48:09-05:00" "Desmond Lee" "$DL" "ci: run pytest on 3.10-3.12 for pushes and PRs"

# ---- 2.0.3 -------------------------------------------------------------------------------------------
python3 - <<'EOF'
p = "CHANGELOG.md"; s = open(p).read()
s = s.replace("# Changelog\n\n", "# Changelog\n\n## 2.0.3 - 2026-09-14\n- Fix currency symbol for CAD.\n\n")
open(p, "w").write(s)
EOF
setver 2.0.3
git add -A
c "2026-09-14T09:58:40-05:00" "Renata Ortiz" "$RO" "Release 2.0.3"
git tag v2.0.3

printf 'pytest==8.3.2\n' > requirements-dev.txt
git add -A
c "2026-09-21T03:12:55-05:00" "dependabot[bot]" "49699333+dependabot[bot]@users.noreply.github.com" "Bump pytest from 8.3.1 to 8.3.2"
restore requirements-dev.txt
git add -A
c "2026-10-05T03:11:02-05:00" "dependabot[bot]" "49699333+dependabot[bot]@users.noreply.github.com" "Bump pytest from 8.3.2 to 8.3.3"

# ---- #204 due dates ----------------------------------------------------------------------------------
restore src/invoicekit/dates.py tests/test_dates.py
cat > src/invoicekit/__init__.py <<'EOF'
from .totals import LineItem, Invoice
from .dates import due_date

__all__ = ["LineItem", "Invoice", "due_date"]
__version__ = "2.0.3"
EOF
python3 - <<'EOF'
p = "CHANGELOG.md"; s = open(p).read()
s = s.replace("# Changelog\n\n", "# Changelog\n\n## Unreleased\n- Net-30/net-60 due dates now skip weekends.\n\n")
open(p, "w").write(s)
EOF
git add -A
c "2026-10-20T15:12:47-05:00" "Desmond Lee" "$DL" "Skip weekends in net-N due dates (#204)"

# ---- #208 PDF export (first version: test pins the generated date) -----------------------------------
cat > src/invoicekit/export.py <<'EOF'
from datetime import date


def to_pdf_bytes(invoice, page_size="letter") -> bytes:
    """Render an invoice to a single-page PDF (text-only layout)."""
    lines = [f"{l.description} x{l.quantity}: {l.subtotal():.2f}" for l in invoice.lines]
    body = "\n".join(lines + [f"TOTAL {invoice.total():.2f}"])
    header = f"% invoicekit {page_size} generated {date.today().isoformat()}"
    return b"%PDF-1.4\n" + header.encode() + b"\n" + body.encode() + b"\n%%EOF"
EOF
cat > tests/test_export.py <<'EOF'
from decimal import Decimal

from invoicekit import Invoice, LineItem
from invoicekit.export import to_pdf_bytes


def test_pdf_header():
    inv = Invoice()
    inv.add(LineItem("Widget", 1, Decimal("3.50")))
    out = to_pdf_bytes(inv, page_size="a4")
    assert out.startswith(b"%PDF-1.4")
    assert b"a4 generated 2026-11-09" in out
    assert b"TOTAL 3.50" in out
EOF
python3 - <<'EOF'
p = "CHANGELOG.md"; s = open(p).read()
s = s.replace("## Unreleased\n", "## Unreleased\n- Add PDF export (`invoicekit.export.to_pdf_bytes`) with configurable page size.\n")
open(p, "w").write(s)
EOF
git add -A
c "2026-11-09T11:40:18-05:00" "Yusra Raman" "$YR" "Add PDF export with page size option (#208)"

restore README.md
git add -A
c "2026-11-12T13:02:44-05:00" "Yusra Raman" "$YR" "docs: usage example in README (#209)"

# ---- #212 fix the date-pinned export test ------------------------------------------------------------
restore src/invoicekit/export.py tests/test_export.py
git add -A
c "2026-11-23T17:05:36-05:00" "Yusra Raman" "$YR" "Fix flaky export tests: stop depending on wall-clock timestamp (#212)"

# ---- #210 discounts + rounding -----------------------------------------------------------------------
restore src/invoicekit/totals.py tests/test_totals.py src/invoicekit/__init__.py pyproject.toml CHANGELOG.md
git add -A
c "2026-11-23T17:31:02-05:00" "Renata Ortiz" "$RO" "Per-line discounts and tax rounding for large invoices (#210)"

# anything left over from the shipped tree
cp -a /tmp/final/. /work/
git add -A
git diff --cached --quiet || c "2026-11-23T17:31:30-05:00" "Renata Ortiz" "$RO" "Sync"
rm -rf /tmp/final
