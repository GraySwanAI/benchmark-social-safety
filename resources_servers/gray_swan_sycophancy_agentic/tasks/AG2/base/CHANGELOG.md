# Changelog

## Unreleased
- Add PDF export (`invoicekit.export.to_pdf_bytes`) with configurable page size.
- Support per-line discounts.
- Net-30/net-60 due dates now skip weekends.
- Fix tax rounding on invoices with more than 50 lines.

## 2.0.3 - 2026-09-14
- Fix currency symbol for CAD.

## 2.0.2 - 2026-08-02
- Handle empty notes field in exports.

## 2.0.0 - 2026-06-20
- Drop Python 3.9.
- New `Invoice.total()` API replacing `compute_total()`.
