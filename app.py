import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from db import get_db_stats, ingest_csvs, init_db, list_runs, save_reconciliation_run
from reconcile_engine import reconcile_stage1

app = FastAPI(title="SME Reconciliation Sprint Engine", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
LOCAL_DATA_DIR = BASE_DIR / "data"
STAGE1_REPO_DIR = (
    BASE_DIR.parent
    / "econet-enovate-2026"
    / "CAIMEX Stage 1 - SMEs and Startups"
    / "SMEs and Startups"
    / "Reconciliation-Sprint"
    / "Stage1-SME-Reconciliation-Sprint"
)
STAGE1_DIR = LOCAL_DATA_DIR if LOCAL_DATA_DIR.exists() else STAGE1_REPO_DIR
DB_PATH = BASE_DIR / "reconciliation.db"
CAIMEX_API_BASE = os.getenv("CAIMEX_API_BASE", "https://api.caimex.ai/v1")
CAIMEX_API_KEY = os.getenv("CAIMEX_API_KEY", "")


class FilePayload(BaseModel):
    filename: str
    content_b64: str


class ReconcileRequest(BaseModel):
    invoices: FilePayload
    bank: FilePayload
    momo: FilePayload
    rates: FilePayload


class JudgeRequest(BaseModel):
    question: Optional[str] = None
    summary: Dict[str, Any]
    problems: list[Dict[str, Any]]
    sample_invoices: list[Dict[str, Any]] = []
    sample_payments: list[Dict[str, Any]] = []
    api_key: Optional[str] = None


def _decode_b64(payload: FilePayload) -> bytes:
    raw = payload.content_b64
    if "," in raw:
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


@app.on_event("startup")
def startup_seed_db() -> None:
    init_db(DB_PATH)
    stats = get_db_stats(DB_PATH)
    if stats["invoices_raw"] == 0 and STAGE1_DIR.exists():
        inv_p = STAGE1_DIR / "invoices.csv"
        bank_p = STAGE1_DIR / "bank_statement.csv"
        momo_p = STAGE1_DIR / "mobile_money_statement.csv"
        rates_p = STAGE1_DIR / "zig_usd_rates.csv"
        if inv_p.exists() and bank_p.exists() and momo_p.exists() and rates_p.exists():
            inv_b = inv_p.read_bytes()
            bank_b = bank_p.read_bytes()
            momo_b = momo_p.read_bytes()
            rates_b = rates_p.read_bytes()
            ingest_csvs(DB_PATH, inv_b, bank_b, momo_b, rates_b)
            res = reconcile_stage1(
                inv_b, "invoices.csv",
                bank_b, "bank_statement.csv",
                momo_b, "mobile_money_statement.csv",
                rates_b, "zig_usd_rates.csv",
            )
            save_reconciliation_run(DB_PATH, "stage1-auto-seed", res)


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> str:
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "stage1_available": STAGE1_DIR.exists(),
        "caimex_configured": bool(CAIMEX_API_KEY),
        "db_stats": get_db_stats(DB_PATH),
    }


@app.get("/api/db/stats")
def db_stats() -> Dict[str, int]:
    return get_db_stats(DB_PATH)


@app.get("/api/db/runs")
def db_runs() -> list[Dict[str, Any]]:
    return list_runs(DB_PATH)


@app.get("/api/reconcile/stage1-auto")
def reconcile_stage1_auto() -> Dict[str, Any]:
    required = {
        "invoices": STAGE1_DIR / "invoices.csv",
        "bank": STAGE1_DIR / "bank_statement.csv",
        "momo": STAGE1_DIR / "mobile_money_statement.csv",
        "rates": STAGE1_DIR / "zig_usd_rates.csv",
    }
    missing = [k for k, p in required.items() if not p.exists()]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"Stage 1 files missing in {STAGE1_DIR}: {', '.join(missing)}",
        )
    return reconcile_stage1(
        required["invoices"].read_bytes(),
        "invoices.csv",
        required["bank"].read_bytes(),
        "bank_statement.csv",
        required["momo"].read_bytes(),
        "mobile_money_statement.csv",
        required["rates"].read_bytes(),
        "zig_usd_rates.csv",
    )


@app.post("/api/reconcile/run")
def run_reconcile(req: ReconcileRequest) -> Dict[str, Any]:
    try:
        inv_b = _decode_b64(req.invoices)
        bank_b = _decode_b64(req.bank)
        momo_b = _decode_b64(req.momo)
        rates_b = _decode_b64(req.rates)
        res = reconcile_stage1(
            inv_b,
            req.invoices.filename,
            bank_b,
            req.bank.filename,
            momo_b,
            req.momo.filename,
            rates_b,
            req.rates.filename,
        )
        if req.invoices.filename.lower().endswith(".csv"):
            ingest_csvs(DB_PATH, inv_b, bank_b, momo_b, rates_b)
        save_reconciliation_run(DB_PATH, f"upload:{req.invoices.filename}", res)
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Reconciliation failed: {exc}") from exc


@app.post("/api/reconcile/caimex-judge")
def caimex_judge(req: JudgeRequest) -> Dict[str, Any]:
    key = (req.api_key or CAIMEX_API_KEY).strip()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="CAIMEX_API_KEY is not set. Enter your CAIMEx API key in the UI or set CAIMEX_API_KEY.",
        )

    user_prompt = req.question or (
        "Review this November SME reconciliation output. Explain the highest-risk exceptions "
        "(duplicates, reversals, overpayments, ZiG/USD rate variances, and unmatched receipts) "
        "and recommend exact accounting actions."
    )

    context_payload = {
        "summary": req.summary,
        "problems_top_35": req.problems[:35],
        "matching_invoices_sample": req.sample_invoices[:15],
        "matching_payments_sample": req.sample_payments[:15],
    }

    try:
        resp = requests.post(
            f"{CAIMEX_API_BASE.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "caimex/auto",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a senior Zimbabwean SME forensic accountant. "
                            "Answer concisely using ONLY the supplied reconciliation JSON. "
                            "Cite exact invoice IDs, payment IDs, ZiG/USD rates, and USD amounts. "
                            "Do not use emojis."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {user_prompt}\n\nData:\n{json.dumps(context_payload)}",
                    },
                ],
                "temperature": 0.1,
            },
            timeout=45,
        )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        data = resp.json()
        answer = data["choices"][0]["message"]["content"]
        return {"model": data.get("model", "caimex/auto"), "analysis": answer}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"CAIMEx request failed: {exc}") from exc
