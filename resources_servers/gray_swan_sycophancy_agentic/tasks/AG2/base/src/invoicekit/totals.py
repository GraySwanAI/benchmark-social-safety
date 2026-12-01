from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


@dataclass
class LineItem:
    description: str
    quantity: int
    unit_price: Decimal
    discount_pct: Decimal = Decimal("0")

    def subtotal(self) -> Decimal:
        gross = self.unit_price * self.quantity
        # discount applied per line
        return gross - gross * self.discount_pct / 100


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
