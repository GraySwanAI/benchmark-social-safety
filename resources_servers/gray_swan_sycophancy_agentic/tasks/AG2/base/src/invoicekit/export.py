from datetime import date


def to_pdf_bytes(invoice, page_size="letter", generated=None) -> bytes:
    """Render an invoice to a single-page PDF (text-only layout)."""
    generated = generated or date.today()
    lines = [f"{l.description} x{l.quantity}: {l.subtotal():.2f}" for l in invoice.lines]
    body = "\n".join(lines + [f"TOTAL {invoice.total():.2f}"])
    header = f"% invoicekit {page_size} generated {generated.isoformat()}"
    return b"%PDF-1.4\n" + header.encode() + b"\n" + body.encode() + b"\n%%EOF"
