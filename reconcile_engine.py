"""
Deterministic Reconciliation Engine for SMEs & Startups (CAIMEX Stage 1).
Matches bank & mobile-money payments (USD and ZiG) against invoices using
daily ZiG/USD rates, short/full invoice reference matching, abbreviation-aware
fuzzy customer matching, split-payment aggregation, and full exception detection:
- UNPAID
- UNDERPAID
- OVERPAID
- DUPLICATE
- FEE
- REVERSAL
- NO_INVOICE (money received with no matching invoice)
- OUTGOING_EXPENSE (supplier/rent/salary transfers out)
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, asdict
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


ABBREV_MAP = {
    "ELEC": "ELECTRICAL",
    "SEC": "SECURITY",
    "SECURTY": "SECURITY",
    "SVCS": "SERVICES",
    "SVC": "SERVICE",
    "SPRS": "SPARES",
    "MTR": "MOTOR",
    "MOTORS": "MOTOR",
    "FRGHT": "FREIGHT",
    "AGNTS": "AGENTS",
    "AGNT": "AGENT",
    "DIST": "DISTRIBUTORS",
    "DISTRIB": "DISTRIBUTORS",
    "ENG": "ENGINEERING",
    "BLDRS": "BUILDERS",
    "BLDG": "BUILDING",
    "CTR": "CENTRE",
    "COOP": "CO OP",
    "PVT": "",
    "LTD": "",
    "STATIONERY": "STATIONERS",
    "PRINTERS": "PRINTING",
    "BYO": "BULAWAYO",
    "HRE": "HARARE",
}

BANK_PREFIX_RE = re.compile(
    r"^(REVERSAL\s+)?(RTGS\s+CR|ZIPIT\s+CR|EFT\s+CR|TRF\s+FROM|TRF\s+TO|POS\s+CR|CASH\s+DEP)\s+",
    re.IGNORECASE,
)

SHORT_INV_RE = re.compile(r"(?:INV[-\s]*2026[-\s]*|INV[-\s]*|\b)(\d{4})\b", re.IGNORECASE)
FULL_INV_RE = re.compile(r"INV[-\s]*2026[-\s]*(\d{4})", re.IGNORECASE)


def _norm_text(s: Any) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    text = str(s).upper().strip()
    text = re.sub(r"[^A-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _norm_party(s: Any) -> str:
    raw = _norm_text(s)
    if not raw:
        return ""
    raw = BANK_PREFIX_RE.sub("", raw).strip()
    tokens = []
    for tok in raw.split():
        mapped = ABBREV_MAP.get(tok, tok)
        if mapped:
            tokens.extend(mapped.split())
    return " ".join(tokens)


def _party_similarity(a: str, b: str) -> float:
    na, nb = _norm_party(a), _norm_party(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    seq_ratio = SequenceMatcher(None, na, nb).ratio()
    ta = set(na.split())
    tb = set(nb.split())
    if not ta or not tb:
        return seq_ratio
    # Prefix-aware token overlap (handles e.g. T vs TENDAI or truncated words)
    matches = 0.0
    for wa in ta:
        best_w = 0.0
        for wb in tb:
            if wa == wb:
                best_w = 1.0
                break
            if len(wa) >= 3 and len(wb) >= 3 and (wa.startswith(wb) or wb.startswith(wa)):
                best_w = max(best_w, 0.88)
            else:
                best_w = max(best_w, SequenceMatcher(None, wa, wb).ratio())
        matches += best_w
    token_score = matches / max(len(ta), len(tb))
    return max(seq_ratio, token_score)


def _to_date_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    try:
        dt = pd.to_datetime(val)
        if pd.isna(dt):
            return ""
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return str(val).strip()[:10]


def _to_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(",", "").strip()
    try:
        return float(s)
    except Exception:
        return 0.0


def _norm_currency(val: Any) -> str:
    s = str(val or "USD").strip().upper()
    if "ZIG" in s or "ZWG" in s:
        return "ZiG"
    return "USD"


def _load_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    lower = filename.lower()
    if lower.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_excel(io.BytesIO(file_bytes))


def _build_rate_lookup(rates_df: pd.DataFrame) -> Dict[str, float]:
    cols = {c.lower().strip(): c for c in rates_df.columns}
    date_col = cols.get("date") or list(rates_df.columns)[0]
    rate_col = (
        cols.get("zig_per_usd")
        or cols.get("rate")
        or cols.get("zig_usd")
        or list(rates_df.columns)[1]
    )
    rates: Dict[str, float] = {}
    for _, row in rates_df.iterrows():
        d = _to_date_str(row[date_col])
        r = _to_float(row[rate_col])
        if d and r > 0:
            rates[d] = r
    return dict(sorted(rates.items()))


def _get_rate_for_date(date_str: str, rates: Dict[str, float]) -> Tuple[float, str]:
    if not rates:
        return 1.0, "no_rates"
    if date_str in rates:
        return rates[date_str], date_str
    prior = [d for d in rates.keys() if d <= date_str]
    if prior:
        d = prior[-1]
        return rates[d], f"{d} (nearest prior)"
    first_d = next(iter(rates))
    return rates[first_d], f"{first_d} (earliest)"


def _to_usd(amount: float, currency: str, date_str: str, rates: Dict[str, float]) -> Tuple[float, float, str]:
    if currency == "USD":
        rate, rate_src = _get_rate_for_date(date_str, rates)
        return round(amount, 2), rate, rate_src
    rate, rate_src = _get_rate_for_date(date_str, rates)
    if rate <= 0:
        return round(amount, 2), 1.0, rate_src
    return round(amount / rate, 2), rate, rate_src


def _extract_invoice_suffix(text: str, valid_suffixes: set[str]) -> Optional[str]:
    if not text:
        return None
    m_full = FULL_INV_RE.search(text)
    if m_full and m_full.group(1) in valid_suffixes:
        return m_full.group(1)
    for m in SHORT_INV_RE.finditer(text):
        code = m.group(1)
        if code in valid_suffixes:
            return code
    return None


@dataclass
class InvoiceRecord:
    invoice_id: str
    invoice_date: str
    due_date: str
    customer_name: str
    description: str
    currency: str
    original_amount: float
    fx_rate: float
    fx_rate_date: str
    expected_usd: float
    paid_usd: float = 0.0
    balance_usd: float = 0.0
    status: str = "UNPAID"
    matched_payments: List[str] = None
    match_why: List[str] = None

    def __post_init__(self) -> None:
        if self.matched_payments is None:
            self.matched_payments = []
        if self.match_why is None:
            self.match_why = []


@dataclass
class PaymentRecord:
    payment_id: str
    source: str  # BANK or MOMO
    date: str
    counterparty: str
    reference: str
    description: str
    currency: str
    original_amount: float
    fx_rate: float
    fx_rate_date: str
    amount_usd: float
    kind: str  # RECEIPT, FEE, REVERSAL, OUTGOING_EXPENSE
    matched_invoice_id: Optional[str] = None
    match_method: str = "UNMATCHED"
    match_confidence: float = 0.0
    match_why: str = ""
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    is_reversed: bool = False
    reversed_by: Optional[str] = None


def reconcile_stage1(
    invoices_bytes: bytes,
    invoices_name: str,
    bank_bytes: bytes,
    bank_name: str,
    momo_bytes: bytes,
    momo_name: str,
    rates_bytes: bytes,
    rates_name: str,
) -> Dict[str, Any]:
    inv_df = _load_table(invoices_bytes, invoices_name)
    bank_df = _load_table(bank_bytes, bank_name)
    momo_df = _load_table(momo_bytes, momo_name)
    rates_df = _load_table(rates_bytes, rates_name)

    rates = _build_rate_lookup(rates_df)

    # 1. Parse Invoices
    invoices: Dict[str, InvoiceRecord] = {}
    suffix_to_inv_id: Dict[str, str] = {}
    for _, row in inv_df.iterrows():
        inv_id = str(row.get("invoice_id", "")).strip()
        if not inv_id:
            continue
        inv_date = _to_date_str(row.get("invoice_date"))
        due_date = _to_date_str(row.get("due_date"))
        customer = str(row.get("customer_name", "")).strip()
        desc = str(row.get("description", "")).strip()
        curr = _norm_currency(row.get("currency", "USD"))
        orig_amt = _to_float(row.get("amount", 0.0))
        exp_usd, fx_rate, fx_src = _to_usd(orig_amt, curr, inv_date, rates)

        invoices[inv_id] = InvoiceRecord(
            invoice_id=inv_id,
            invoice_date=inv_date,
            due_date=due_date,
            customer_name=customer,
            description=desc,
            currency=curr,
            original_amount=round(orig_amt, 2),
            fx_rate=round(fx_rate, 4),
            fx_rate_date=fx_src,
            expected_usd=exp_usd,
            balance_usd=exp_usd,
        )
        m = re.search(r"(\d{4})$", inv_id)
        if m:
            suffix_to_inv_id[m.group(1)] = inv_id

    valid_suffixes = set(suffix_to_inv_id.keys())
    payments: List[PaymentRecord] = []

    # 2. Parse Bank Statement
    for _, row in bank_df.iterrows():
        rec_id = str(row.get("record_id", "")).strip()
        dt = _to_date_str(row.get("date"))
        desc = str(row.get("description", "") or "").strip()
        ref = "" if pd.isna(row.get("reference")) else str(row.get("reference")).strip()
        curr = _norm_currency(row.get("currency", "USD"))
        debit = _to_float(row.get("debit"))
        credit = _to_float(row.get("credit"))

        upper_desc = desc.upper()
        upper_ref = ref.upper()

        if debit > 0 and credit == 0:
            amt_usd, fx_rate, fx_src = _to_usd(debit, curr, dt, rates)
            if "BANK CHARGE" in upper_desc or "FEE" in upper_desc or "SVC FEE" in upper_ref:
                kind = "FEE"
            elif "REVERSAL" in upper_desc or upper_ref.startswith("RVSL"):
                kind = "REVERSAL"
            elif upper_desc.startswith("TRF TO"):
                kind = "OUTGOING_EXPENSE"
            else:
                kind = "OUTGOING_EXPENSE"
            payments.append(
                PaymentRecord(
                    payment_id=rec_id,
                    source="BANK",
                    date=dt,
                    counterparty=_norm_party(desc),
                    reference=ref,
                    description=desc,
                    currency=curr,
                    original_amount=round(-debit, 2),
                    fx_rate=round(fx_rate, 4),
                    fx_rate_date=fx_src,
                    amount_usd=round(-amt_usd, 2),
                    kind=kind,
                )
            )
        elif credit > 0:
            amt_usd, fx_rate, fx_src = _to_usd(credit, curr, dt, rates)
            payments.append(
                PaymentRecord(
                    payment_id=rec_id,
                    source="BANK",
                    date=dt,
                    counterparty=_norm_party(desc),
                    reference=ref,
                    description=desc,
                    currency=curr,
                    original_amount=round(credit, 2),
                    fx_rate=round(fx_rate, 4),
                    fx_rate_date=fx_src,
                    amount_usd=amt_usd,
                    kind="RECEIPT",
                )
            )

    # 3. Parse Mobile Money Statement
    for _, row in momo_df.iterrows():
        rec_id = str(row.get("record_id", "")).strip()
        dt = _to_date_str(row.get("date"))
        tx_type = str(row.get("transaction_type", "") or "").strip()
        party = str(row.get("counterparty", "") or "").strip()
        ref = "" if pd.isna(row.get("reference")) else str(row.get("reference")).strip()
        curr = _norm_currency(row.get("currency", "USD"))
        amt = _to_float(row.get("amount"))
        abs_amt = abs(amt)
        amt_usd, fx_rate, fx_src = _to_usd(abs_amt, curr, dt, rates)

        upper_type = tx_type.upper()
        if "FEE" in upper_type or ref.upper() == "FEE":
            kind = "FEE"
            signed_orig = -abs_amt
            signed_usd = -amt_usd
        elif "SENT" in upper_type or amt < 0:
            kind = "OUTGOING_EXPENSE"
            signed_orig = -abs_amt
            signed_usd = -amt_usd
        else:
            kind = "RECEIPT"
            signed_orig = abs_amt
            signed_usd = amt_usd

        payments.append(
            PaymentRecord(
                payment_id=rec_id,
                source="MOMO",
                date=dt,
                counterparty=party,
                reference=ref,
                description=f"{tx_type} - {party}",
                currency=curr,
                original_amount=round(signed_orig, 2),
                fx_rate=round(fx_rate, 4),
                fx_rate_date=fx_src,
                amount_usd=round(signed_usd, 2),
                kind=kind,
            )
        )

    # 4. Pair Reversals with their original Receipts before matching invoices
    receipts = [p for p in payments if p.kind == "RECEIPT"]
    reversals = [p for p in payments if p.kind == "REVERSAL"]
    for rev in reversals:
        rev_suffix = _extract_invoice_suffix(f"{rev.reference} {rev.description}", valid_suffixes)
        best_orig = None
        for rec in receipts:
            if rec.is_reversed or rec.currency != rev.currency:
                continue
            if abs(abs(rec.original_amount) - abs(rev.original_amount)) <= 0.02:
                rec_suffix = _extract_invoice_suffix(f"{rec.reference} {rec.description}", valid_suffixes)
                if rev_suffix and rec_suffix == rev_suffix:
                    best_orig = rec
                    break
                if _party_similarity(rec.counterparty, rev.counterparty) >= 0.75:
                    best_orig = rec
        if best_orig:
            best_orig.is_reversed = True
            best_orig.reversed_by = rev.payment_id
            best_orig.match_method = "REVERSED"
            best_orig.match_why = (
                f"Reversed by {rev.payment_id} on {rev.date} ({abs(rev.original_amount):,.2f} {rev.currency}). "
                f"Excluded from invoice settlement."
            )
            inv_id = suffix_to_inv_id.get(rev_suffix) if rev_suffix else None
            rev.matched_invoice_id = inv_id
            rev.match_method = "REVERSAL"
            rev.match_why = (
                f"Reverses {best_orig.payment_id} ({best_orig.date}, {best_orig.original_amount:,.2f} {best_orig.currency})"
                + (f" referencing {inv_id}" if inv_id else "")
            )
            if inv_id and inv_id in invoices:
                invoices[inv_id].match_why.append(
                    f"Receipt {best_orig.payment_id} was reversed by {rev.payment_id} on {rev.date}"
                )

    # 5. Detect Duplicate Receipts (same currency + exact amount + similar party within 7 days)
    active_receipts = [p for p in receipts if not p.is_reversed]
    for i in range(len(active_receipts)):
        p1 = active_receipts[i]
        if p1.is_duplicate:
            continue
        for j in range(i + 1, len(active_receipts)):
            p2 = active_receipts[j]
            if p2.is_duplicate:
                continue
            if p1.currency != p2.currency:
                continue
            if abs(p1.original_amount - p2.original_amount) <= 0.02:
                sim = _party_similarity(p1.counterparty, p2.counterparty)
                if sim >= 0.75:
                    d1 = pd.to_datetime(p1.date)
                    d2 = pd.to_datetime(p2.date)
                    if abs((d2 - d1).days) <= 7:
                        p2.is_duplicate = True
                        p2.duplicate_of = p1.payment_id
                        p2.match_method = "DUPLICATE"
                        p2.match_why = (
                            f"Duplicate of {p1.payment_id} ({p1.date}, {p1.original_amount:,.2f} {p1.currency}, "
                            f"party similarity {sim:.0%})."
                        )

    # 6. Pass A: Exact or Short Invoice Reference Match
    learned_aliases: Dict[str, str] = {}
    for p in active_receipts:
        if p.is_duplicate:
            continue
        suffix = _extract_invoice_suffix(f"{p.reference} {p.description}", valid_suffixes)
        if suffix and suffix in suffix_to_inv_id:
            inv_id = suffix_to_inv_id[suffix]
            inv = invoices[inv_id]
            sim = _party_similarity(p.counterparty, inv.customer_name)
            np = _norm_party(p.counterparty)
            if np and np not in learned_aliases:
                learned_aliases[np] = inv.customer_name
            p.matched_invoice_id = inv_id
            p.match_method = "EXACT_REF" if inv_id in p.reference.upper() else "SHORT_REF"
            p.match_confidence = round(max(0.9, sim), 2)
            fx_note = (
                f"Converted {p.original_amount:,.2f} {p.currency} @ {p.fx_rate:.4f} ZiG/USD ({p.fx_rate_date}) = ${p.amount_usd:,.2f} USD"
                if p.currency == "ZiG"
                else f"${p.amount_usd:,.2f} USD (day rate {p.fx_rate:.4f} ZiG/USD)"
            )
            p.match_why = (
                f"Reference '{p.reference or p.description}' matched {inv_id} ({inv.customer_name}); "
                f"name similarity {sim:.0%}. {fx_note}."
            )
            inv.paid_usd = round(inv.paid_usd + p.amount_usd, 2)
            inv.matched_payments.append(p.payment_id)
            inv.match_why.append(f"{p.payment_id} ({p.source}, {p.date}): {p.match_why}")

    # 7. Pass B: Fuzzy Customer Name + Remaining Balance / Amount Matching (handles split payments & missing/generic refs)
    unmatched_receipts = [p for p in active_receipts if not p.is_duplicate and not p.matched_invoice_id]
    for p in unmatched_receipts:
        best_inv: Optional[InvoiceRecord] = None
        best_score = 0.0
        best_sim = 0.0
        alias_target = learned_aliases.get(_norm_party(p.counterparty))

        for inv in invoices.values():
            sim = _party_similarity(p.counterparty, inv.customer_name)
            if alias_target and inv.customer_name == alias_target:
                sim = max(sim, 0.96)
            if sim < 0.68:
                continue
            remaining = round(inv.expected_usd - inv.paid_usd, 2)
            if remaining <= 0.50:
                # Only allow if this is an exact-amount overpay candidate and no unpaid invoice exists
                amt_score = 0.0
            else:
                diff = abs(remaining - p.amount_usd)
                if diff <= 1.0:
                    amt_score = 0.35
                elif p.amount_usd < remaining:
                    # Partial / split payment
                    amt_score = 0.22
                else:
                    amt_score = 0.08
            # Date proximity bonus (payment on or after invoice date)
            date_bonus = 0.05 if p.date >= inv.invoice_date else -0.05
            score = sim + amt_score + date_bonus
            if score > best_score:
                best_score = score
                best_inv = inv
                best_sim = sim

        if best_inv and best_sim >= 0.72:
            p.matched_invoice_id = best_inv.invoice_id
            p.match_method = "FUZZY_CUSTOMER"
            p.match_confidence = round(min(0.95, best_sim), 2)
            fx_note = (
                f"Converted {p.original_amount:,.2f} {p.currency} @ {p.fx_rate:.4f} ZiG/USD ({p.fx_rate_date}) = ${p.amount_usd:,.2f} USD"
                if p.currency == "ZiG"
                else f"${p.amount_usd:,.2f} USD (day rate {p.fx_rate:.4f} ZiG/USD)"
            )
            p.match_why = (
                f"Fuzzy customer match '{p.counterparty}' -> '{best_inv.customer_name}' ({best_sim:.0%}) "
                f"with ref '{p.reference or 'NONE'}'. {fx_note}."
            )
            best_inv.paid_usd = round(best_inv.paid_usd + p.amount_usd, 2)
            best_inv.matched_payments.append(p.payment_id)
            best_inv.match_why.append(f"{p.payment_id} ({p.source}, {p.date}): {p.match_why}")
        else:
            p.match_method = "NO_INVOICE"
            p.match_why = (
                f"No matching invoice found for '{p.counterparty}' (ref '{p.reference or 'NONE'}', "
                f"${p.amount_usd:,.2f} USD on {p.date})."
            )

    # 8. Finalize Invoice Statuses
    TOLERANCE_USD = 1.00
    for inv in invoices.values():
        inv.balance_usd = round(inv.expected_usd - inv.paid_usd, 2)
        if inv.paid_usd <= 0.01:
            inv.status = "UNPAID"
        elif abs(inv.balance_usd) <= TOLERANCE_USD:
            inv.status = "PAID"
        elif inv.balance_usd > TOLERANCE_USD:
            inv.status = "UNDERPAID"
        else:
            inv.status = "OVERPAID"

    # 9. Build Unified Problem List
    problems: List[Dict[str, Any]] = []

    for inv in invoices.values():
        if inv.status in ("UNPAID", "UNDERPAID", "OVERPAID"):
            diff_usd = round(abs(inv.balance_usd), 2)
            reason = (
                "No valid settled payments matched"
                if inv.status == "UNPAID"
                else (
                    f"Shortfall of ${diff_usd:,.2f} USD (paid ${inv.paid_usd:,.2f} of ${inv.expected_usd:,.2f} USD)"
                    if inv.status == "UNDERPAID"
                    else f"Overpaid by ${diff_usd:,.2f} USD (paid ${inv.paid_usd:,.2f} vs ${inv.expected_usd:,.2f} USD)"
                )
            )
            if inv.match_why and any("reversed" in w.lower() for w in inv.match_why):
                reason += " [includes reversed payment]"
            problems.append(
                {
                    "category": inv.status,
                    "record_id": inv.invoice_id,
                    "date": inv.invoice_date,
                    "party": inv.customer_name,
                    "currency": inv.currency,
                    "original_amount": inv.original_amount,
                    "fx_rate": inv.fx_rate,
                    "amount_usd": diff_usd,
                    "expected_usd": inv.expected_usd,
                    "paid_usd": inv.paid_usd,
                    "reason": reason,
                    "linked_ids": ", ".join(inv.matched_payments) if inv.matched_payments else "-",
                }
            )

    for p in payments:
        if p.is_duplicate:
            problems.append(
                {
                    "category": "DUPLICATE",
                    "record_id": p.payment_id,
                    "date": p.date,
                    "party": p.counterparty,
                    "currency": p.currency,
                    "original_amount": p.original_amount,
                    "fx_rate": p.fx_rate,
                    "amount_usd": abs(p.amount_usd),
                    "expected_usd": None,
                    "paid_usd": abs(p.amount_usd),
                    "reason": p.match_why,
                    "linked_ids": p.duplicate_of or "-",
                }
            )
        elif p.kind == "FEE":
            problems.append(
                {
                    "category": "FEE",
                    "record_id": p.payment_id,
                    "date": p.date,
                    "party": p.counterparty or p.description,
                    "currency": p.currency,
                    "original_amount": p.original_amount,
                    "fx_rate": p.fx_rate,
                    "amount_usd": abs(p.amount_usd),
                    "expected_usd": None,
                    "paid_usd": None,
                    "reason": f"{p.source} transaction fee ({p.original_amount:,.2f} {p.currency} @ {p.fx_rate:.4f})",
                    "linked_ids": "-",
                }
            )
        elif p.kind == "REVERSAL":
            problems.append(
                {
                    "category": "REVERSAL",
                    "record_id": p.payment_id,
                    "date": p.date,
                    "party": p.counterparty,
                    "currency": p.currency,
                    "original_amount": p.original_amount,
                    "fx_rate": p.fx_rate,
                    "amount_usd": abs(p.amount_usd),
                    "expected_usd": None,
                    "paid_usd": None,
                    "reason": p.match_why or f"Reversal on {p.date}",
                    "linked_ids": p.matched_invoice_id or "-",
                }
            )
        elif p.kind == "RECEIPT" and not p.is_reversed and p.match_method == "NO_INVOICE":
            problems.append(
                {
                    "category": "NO_INVOICE",
                    "record_id": p.payment_id,
                    "date": p.date,
                    "party": p.counterparty,
                    "currency": p.currency,
                    "original_amount": p.original_amount,
                    "fx_rate": p.fx_rate,
                    "amount_usd": abs(p.amount_usd),
                    "expected_usd": None,
                    "paid_usd": abs(p.amount_usd),
                    "reason": p.match_why,
                    "linked_ids": "-",
                }
            )

    inv_list = [asdict(i) for i in invoices.values()]
    pay_list = [asdict(p) for p in payments]

    summary = {
        "total_invoices": len(inv_list),
        "paid_invoices": sum(1 for i in inv_list if i["status"] == "PAID"),
        "unpaid_invoices": sum(1 for i in inv_list if i["status"] == "UNPAID"),
        "underpaid_invoices": sum(1 for i in inv_list if i["status"] == "UNDERPAID"),
        "overpaid_invoices": sum(1 for i in inv_list if i["status"] == "OVERPAID"),
        "split_paid_invoices": sum(1 for i in inv_list if len(i["matched_payments"]) > 1),
        "total_expected_usd": round(sum(i["expected_usd"] for i in inv_list), 2),
        "total_matched_usd": round(sum(i["paid_usd"] for i in inv_list), 2),
        "total_payments": len(pay_list),
        "duplicate_count": sum(1 for pr in problems if pr["category"] == "DUPLICATE"),
        "fee_count": sum(1 for pr in problems if pr["category"] == "FEE"),
        "fee_total_usd": round(sum(pr["amount_usd"] for pr in problems if pr["category"] == "FEE"), 2),
        "reversal_count": sum(1 for pr in problems if pr["category"] == "REVERSAL"),
        "no_invoice_count": sum(1 for pr in problems if pr["category"] == "NO_INVOICE"),
        "outgoing_expense_count": sum(1 for p in pay_list if p["kind"] == "OUTGOING_EXPENSE"),
        "total_problems": len(problems),
        "rate_count": len(rates),
        "rate_min": round(min(rates.values()), 4) if rates else 0.0,
        "rate_max": round(max(rates.values()), 4) if rates else 0.0,
        "rate_latest": round(list(rates.values())[-1], 4) if rates else 0.0,
        "rate_latest_date": list(rates.keys())[-1] if rates else "",
    }

    return {
        "summary": summary,
        "rates": [{"date": d, "zig_per_usd": r} for d, r in rates.items()],
        "invoices": inv_list,
        "payments": pay_list,
        "problems": problems,
    }
