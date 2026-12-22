"""
ShadowGuard Interactive Web UI & Control Center Backend (FastAPI).

Provides interactive API endpoints and serves the web interface for testing:
  - Live Proxy Playground (M1, M2, M3 FF1/FAST, M4 pipeline with step-by-step trace)
  - Interactive Scenario Runner (S1 - S7 live execution)
  - M2 Cryptographic Canary Generator & Stateless Inspector
  - M4 Tamper-Evident Audit Log Viewer, Chain Verifier & Live Tamper Attack Simulator (Modify, Delete, Reorder)
  - 1,000 Turkish Synthetic Customer Dataset Explorer & Mock AI Server Exposure Log Viewer
  - Full Experimental Results, Tables & High-Resolution Graphs Gallery
"""

import json
import random
import shutil
import sqlite3
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from certs.generate_certs import generate_all_certificates
from data.generate_dataset import generate_synthetic_dataset
from shadowguard.config import CERTS_DIR, DATA_DIR, DEFAULT_CONFIG, GRAPHS_DIR, RESULTS_DIR
from shadowguard.engine import ShadowGuardEngine
from shadowguard.m2_canary import compute_tckn_check_digits, is_valid_tckn
from shadowguard.pii_detector import PIIDetector, compute_iban_check_digits, is_valid_turkish_iban
from mock_ai_server.server import (
    RECEIVED_REQUESTS,
    generate_mock_ai_completion,
    record_exposure,
)

app = FastAPI(title="ShadowGuard Interactive UI & Cryptographic Testbed", version="1.0.0")

# Ensure certs and dataset exist on startup
if not (CERTS_DIR / "corp_root_ca.pem").exists():
    generate_all_certificates()
if not (DATA_DIR / "customers_1000.json").exists():
    generate_synthetic_dataset()

CUSTOMERS_DATA: List[Dict[str, Any]] = json.loads(
    (DATA_DIR / "customers_1000.json").read_text(encoding="utf-8")
)
DECOYS_DATA: List[Dict[str, Any]] = json.loads(
    (DATA_DIR / "decoys_manifest.json").read_text(encoding="utf-8")
)

# Dedicated interactive engine using a UI SQLite audit DB so tampering experiments are isolated & safe
UI_AUDIT_DB = DATA_DIR / "ui_audit_log.db"
UI_CLEAN_BACKUP_DB = DATA_DIR / "ui_audit_log_backup.db"

ui_config = DEFAULT_CONFIG
engine = ShadowGuardEngine()
engine.m4.close()
engine.m4.db_path = UI_AUDIT_DB
engine.m4._init_db()


def _seed_initial_audit_logs_if_empty():
    entries = engine.m4.get_all_entries()
    if len(entries) == 0:
        sample_prompts = [
            ("approved.ai.test", f"Customer summary for {CUSTOMERS_DATA[0]['full_name']} ({CUSTOMERS_DATA[0]['tckn']})"),
            ("shadow.ai.test", f"Analyze account {CUSTOMERS_DATA[1]['full_name']}, TCKN: {CUSTOMERS_DATA[1]['tckn']}, IBAN: {CUSTOMERS_DATA[1]['iban']}"),
            ("shadow.ai.test", f"Check record {DECOYS_DATA[0]['full_name']} TCKN {DECOYS_DATA[0]['tckn']}"),
            ("shadow.ai.test", "Explain the difference between symmetric encryption and format-preserving encryption."),
        ]
        for ep, pr in sample_prompts:
            engine.process_request(
                request_id=str(uuid.uuid4()),
                client_id="workstation-ui-init",
                endpoint=ep,
                prompt=pr,
            )
        engine.m4.close()
        shutil.copyfile(UI_AUDIT_DB, UI_CLEAN_BACKUP_DB)


_seed_initial_audit_logs_if_empty()


def _find_ignored_candidates(prompt: str) -> List[Dict[str, str]]:
    """Finds 11-digit TCKN-like and TR IBAN-like strings rejected by checksum validation."""
    ignored: List[Dict[str, str]] = []
    seen = set()

    for m in PIIDetector.IBAN_PATTERN.finditer(prompt):
        val = m.group(0)
        if not is_valid_turkish_iban(val) and ("IBAN", val) not in seen:
            seen.add(("IBAN", val))
            ignored.append(
                {
                    "type": "IBAN",
                    "value": val,
                    "reason": "TR formatında ancak ISO 7064 Mod-97 sağlama basamağı geçersiz — gerçek IBAN kabul edilmedi.",
                }
            )

    for m in PIIDetector.TCKN_PATTERN.finditer(prompt):
        val = m.group(1)
        if not is_valid_tckn(val) and ("TCKN", val) not in seen:
            seen.add(("TCKN", val))
            ignored.append(
                {
                    "type": "TCKN",
                    "value": val,
                    "reason": "11 haneli ancak resmi TCKN sağlama (d10/d11) kuralını sağlamıyor — yanlış alarmı önlemek için şifrelenmedi.",
                }
            )

    return ignored


class PlaygroundRequest(BaseModel):
    endpoint: str = "shadow.ai.test"
    prompt: str
    fpe_mode: str = "FF1"
    client_id: str = "workstation-ui-01"
    use_spoofed_cert: bool = False


class CanaryGenerateRequest(BaseModel):
    source_id: str = "11"
    serial_no: int = 1


class CanaryVerifyRequest(BaseModel):
    tckn: str


class TamperSimulationRequest(BaseModel):
    attack_type: str  # "modify", "delete", "reorder", "restore"
    target_seq: Optional[int] = None


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = Path(__file__).resolve().parent / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/graphs/{filename}")
async def get_graph(filename: str):
    fpath = GRAPHS_DIR / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Graph not found")
    return FileResponse(fpath)


@app.post("/api/playground/send")
async def playground_send(req: PlaygroundRequest):
    req_id = str(uuid.uuid4())[:8]
    cert_bytes = None
    if req.use_spoofed_cert:
        spoof_path = CERTS_DIR / "spoofed_approved.ai.test.pem"
        if spoof_path.exists():
            cert_bytes = spoof_path.read_bytes()

    decision = engine.process_request(
        request_id=req_id,
        client_id=req.client_id,
        endpoint=req.endpoint,
        prompt=req.prompt,
        cert_pem=cert_bytes,
        fpe_mode=req.fpe_mode,
    )

    # Save backup of valid chain state whenever a legitimate proxy event is appended
    if engine.m4.verify_chain().is_valid:
        engine.m4.close()
        shutil.copyfile(UI_AUDIT_DB, UI_CLEAN_BACKUP_DB)

    entity_details = []
    if decision.m3_result:
        for ent in decision.m3_result.entities_found:
            masked_val = decision.m3_result.forward_map.get(ent.value, ent.value)
            valid_chk = True
            if ent.entity_type == "TCKN":
                valid_chk = is_valid_tckn(masked_val)
            elif ent.entity_type == "IBAN":
                valid_chk = is_valid_turkish_iban(masked_val)
            entity_details.append(
                {
                    "type": ent.entity_type,
                    "original": ent.value,
                    "masked": masked_val,
                    "start": ent.start,
                    "end": ent.end,
                    "format_valid": valid_chk,
                }
            )

    canary_matches = []
    if decision.m2_result and decision.m2_result.matches:
        canary_matches = [asdict(m) for m in decision.m2_result.matches]

    raw_server_completion = ""
    client_restored_completion = ""
    if not decision.blocked:
        record_exposure(
            host=req.endpoint,
            prompt=decision.outgoing_prompt,
            headers={"x-shadowguard-action": decision.action},
        )
        raw_server_completion = generate_mock_ai_completion(req.endpoint, decision.outgoing_prompt)
        client_restored_completion = engine.process_response(
            request_id=req_id,
            response_text=raw_server_completion,
            reverse_map=decision.reverse_map,
        )

    m3_executed = (not decision.m1_result.is_approved) and (not decision.blocked)
    m3_decrypt_executed = bool((not decision.blocked) and bool(decision.reverse_map))
    forward_map = dict(decision.m3_result.forward_map) if decision.m3_result else {}
    reverse_map = dict(decision.reverse_map) if decision.reverse_map else {}
    ignored_candidates = _find_ignored_candidates(req.prompt) if m3_executed else []
    masked_count = len(entity_details)

    if decision.blocked:
        first_src = canary_matches[0]["source_id"] if canary_matches else "?"
        steps = [
            {"id": "client_out", "status": "active", "title": "1. Client — İstek Çıkışı", "badge": "Orijinal Veri"},
            {"id": "proxy_in", "status": "blocked", "title": "2. Proxy — Gidiş Müdahalesi", "badge": f"🚨 BLOK (SRC-{first_src})"},
            {"id": "ai_server", "status": "skipped", "title": "3. Dış AI Sunucusu", "badge": "🚫 0 Bayt Ulaştı"},
            {"id": "proxy_out", "status": "blocked", "title": "4. Proxy — Dönüş Yanıtı", "badge": "HTTP 403 Döndü"},
            {"id": "client_in", "status": "blocked", "title": "5. Client — Sonuç", "badge": "Erişim Engellendi"},
        ]
    elif decision.m1_result.is_approved:
        steps = [
            {"id": "client_out", "status": "active", "title": "1. Client — İstek Çıkışı", "badge": "Orijinal Veri"},
            {"id": "proxy_in", "status": "passed", "title": "2. Proxy — Gidiş Kontrolü", "badge": "✅ Onaylı Geçiş"},
            {"id": "ai_server", "status": "passed", "title": "3. Dış AI Sunucusu", "badge": "Orijinal Prompt"},
            {"id": "proxy_out", "status": "passed", "title": "4. Proxy — Dönüş Kontrolü", "badge": "Müdahale Yok"},
            {"id": "client_in", "status": "passed", "title": "5. Client — Sonuç", "badge": "✅ Yanıt Alındı"},
        ]
    elif masked_count > 0:
        steps = [
            {"id": "client_out", "status": "active", "title": "1. Client — İstek Çıkışı", "badge": "Orijinal Veri"},
            {"id": "proxy_in", "status": "intervened", "title": "2. Proxy — Gidiş Müdahalesi", "badge": f"🔐 {masked_count} Veri Şifrelendi"},
            {"id": "ai_server", "status": "active", "title": "3. Dış AI Sunucusu", "badge": "Şifreli Veri Gördü"},
            {"id": "proxy_out", "status": "intervened", "title": "4. Proxy — Dönüş & Çözme", "badge": f"🔓 {len(reverse_map)} Veri Çözüldü"},
            {"id": "client_in", "status": "passed", "title": "5. Client — Sonuç", "badge": "✅ Orijinal Hali"},
        ]
    else:
        steps = [
            {"id": "client_out", "status": "active", "title": "1. Client — İstek Çıkışı", "badge": "Temiz Metin"},
            {"id": "proxy_in", "status": "passed", "title": "2. Proxy — Gidiş Kontrolü", "badge": "Hassas Veri Yok"},
            {"id": "ai_server", "status": "passed", "title": "3. Dış AI Sunucusu", "badge": "Aynen İletildi"},
            {"id": "proxy_out", "status": "passed", "title": "4. Proxy — Dönüş Kontrolü", "badge": "Çözme Gerekmedi"},
            {"id": "client_in", "status": "passed", "title": "5. Client — Sonuç", "badge": "✅ Yanıt Alındı"},
        ]

    return {
        "request_id": req_id,
        "endpoint": req.endpoint,
        "use_spoofed_cert": req.use_spoofed_cert,
        "fpe_mode": req.fpe_mode,
        "http_status": decision.status_code,
        "blocked": decision.blocked,
        "action": decision.action,
        "proxy_latency_ms": round(decision.proxy_latency_ms, 4),
        "original_prompt": decision.original_prompt,
        "server_received_prompt": decision.outgoing_prompt,
        "raw_server_completion": raw_server_completion,
        "client_restored_completion": client_restored_completion,
        "forward_map": forward_map,
        "reverse_map": reverse_map,
        "ignored_candidates": ignored_candidates,
        "m3_decrypt_executed": m3_decrypt_executed,
        "steps": steps,
        "m1": asdict(decision.m1_result),
        "m2": {
            "executed": not decision.m1_result.is_approved,
            "has_canary": decision.m2_result.has_canary if decision.m2_result else False,
            "candidates_checked": decision.m2_result.candidates_checked if decision.m2_result else 0,
            "matches": canary_matches,
            "alert_message": decision.alert_message,
        },
        "m3": {
            "executed": m3_executed,
            "fpe_mode": req.fpe_mode,
            "pii_counts": decision.m3_result.pii_counts if decision.m3_result else {},
            "entities": entity_details,
        },
        "m4": asdict(decision.m4_entry) if decision.m4_entry else None,
    }


@app.get("/api/presets")
async def get_presets():
    normal_rec = CUSTOMERS_DATA[0]
    decoy_rec = DECOYS_DATA[0]

    # Generate invalid-checksum distractor TCKN for S6 preset
    bad_first9 = "349182736"
    valid_c = compute_tckn_check_digits(bad_first9)
    bad_tckn = bad_first9 + f"{(int(valid_c[0]) + 1) % 10}{(int(valid_c[1]) + 1) % 10}"

    return {
        "presets": [
            {
                "id": "S2_FF1",
                "code": "S2",
                "icon": "🔒",
                "title": "İzinsiz AI'ya IBAN & TCKN Gönder",
                "subtitle": "Proxy giderken şifreler (FPE), AI şifreli görür, dönerken proxy çözer.",
                "endpoint": "shadow.ai.test",
                "use_spoofed_cert": False,
                "fpe_mode": "FF1",
                "prompt": (
                    f"Bu müşterinin ödeme bilgilerini özetle:\n"
                    f"Ad Soyad: {normal_rec['full_name']}\n"
                    f"TCKN: {normal_rec['tckn']}\n"
                    f"IBAN: {normal_rec['iban']}\n"
                    f"Telefon: {normal_rec['phone']}"
                ),
            },
            {
                "id": "S3",
                "code": "S3",
                "icon": "🚨",
                "title": "Gizli Tablodan Tuzak Kayıt Sızdır",
                "subtitle": "M2 gizli HMAC etiketini yakalar, 0 bayt dışarı çıkmadan HTTP 403 ile engeller.",
                "endpoint": "shadow.ai.test",
                "use_spoofed_cert": False,
                "fpe_mode": "FF1",
                "prompt": (
                    f"Bu müşteri listesini analiz et:\n"
                    f"- {normal_rec['full_name']} | TCKN: {normal_rec['tckn']} | IBAN: {normal_rec['iban']}\n"
                    f"- {decoy_rec['full_name']} | TCKN: {decoy_rec['tckn']} | IBAN: {decoy_rec['iban']}"
                ),
            },
            {
                "id": "S1",
                "code": "S1",
                "icon": "✅",
                "title": "Kurumsal Onaylı AI Kullan",
                "subtitle": "approved.ai.test ve geçerli sertifika doğrulandığı için veri değişmeden geçer.",
                "endpoint": "approved.ai.test",
                "use_spoofed_cert": False,
                "fpe_mode": "FF1",
                "prompt": (
                    f"İç denetim raporu için müşteri kaydını özetle:\n"
                    f"Müşteri: {normal_rec['full_name']}\n"
                    f"TCKN: {normal_rec['tckn']}\n"
                    f"IBAN: {normal_rec['iban']}\n"
                    f"Telefon: {normal_rec['phone']}"
                ),
            },
            {
                "id": "S1_SPOOF",
                "code": "S1-Saldırı",
                "icon": "🛡️",
                "title": "Sahte Sertifika (MITM) Saldırısı",
                "subtitle": "Adres onaylı görünse de sahte sertifika yakalanır; veri yine şifrelenir.",
                "endpoint": "approved.ai.test",
                "use_spoofed_cert": True,
                "fpe_mode": "FF1",
                "prompt": (
                    f"Müşteri: {normal_rec['full_name']} | TCKN: {normal_rec['tckn']} | "
                    f"IBAN: {normal_rec['iban']} | Telefon: {normal_rec['phone']}"
                ),
            },
            {
                "id": "S6",
                "code": "S6",
                "icon": "🧪",
                "title": "Serbest Metin + Yanlış Alarm Testi",
                "subtitle": "Gerçek IBAN/TCKN şifrelenir; geçersiz sağlama basamaklı sipariş no atlanır.",
                "endpoint": "shadow.ai.test",
                "use_spoofed_cert": False,
                "fpe_mode": "FAST",
                "prompt": (
                    f"Sayın {normal_rec['full_name']} (TCKN: {normal_rec['tckn']}) için "
                    f"{normal_rec['iban']} hesabına havale onay maili yaz. İletişim: {normal_rec['phone']}. "
                    f"Not: Sipariş takip numarası #{bad_tckn} gerçek TCKN olmadığı için şifrelenmemelidir."
                ),
            },
            {
                "id": "S7",
                "code": "S7",
                "icon": "💬",
                "title": "Hassas Verisiz Normal Soru",
                "subtitle": "İzinsiz AI'ya bile gitse kişisel veri olmadığı için yanlış alarm vermeden geçer.",
                "endpoint": "shadow.ai.test",
                "use_spoofed_cert": False,
                "fpe_mode": "FF1",
                "prompt": (
                    "Python'da sıralı bir dizide binary search algoritmasını yaz ve "
                    "O(log n) karmaşıklığını kısaca açıkla. Destek kayıt no: #10293847560."
                ),
            },
        ]
    }


@app.get("/api/quick-samples")
async def get_quick_samples():
    normals = [r for r in CUSTOMERS_DATA if not r.get("is_decoy")][:10]
    return {
        "customers": normals,
        "decoys": DECOYS_DATA,
    }


@app.post("/api/canary/generate")
async def generate_canary_api(req: CanaryGenerateRequest):
    try:
        decoy_tckn = engine.m2.generate_decoy_tckn(req.source_id, req.serial_no)
        src_str = f"{int(req.source_id):02d}"
        ser_str = f"{int(req.serial_no):02d}"
        tag_str = decoy_tckn[4:9]
        chk_str = decoy_tckn[9:11]
        source_name = DEFAULT_CONFIG.protected_sources.get(src_str, f"Custom_Protected_Source_{src_str}")
        return {
            "decoy_tckn": decoy_tckn,
            "source_id": src_str,
            "source_name": source_name,
            "serial_no": ser_str,
            "hmac_tag_5digit": tag_str,
            "check_digits_2digit": chk_str,
            "is_valid_tckn": is_valid_tckn(decoy_tckn),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/canary/verify")
async def verify_canary_api(req: CanaryVerifyRequest):
    cand = req.tckn.strip()
    valid_tckn = is_valid_tckn(cand)
    if not valid_tckn:
        return {
            "tckn": cand,
            "is_valid_tckn": False,
            "is_canary": False,
            "reason": "Geçersiz TCKN: 11 haneli rakam olmalı, 0 ile başlamamalı ve d10/d11 sağlama kurallarını sağlamalıdır.",
        }
    match = engine.m2.verify_candidate_tckn(cand)
    expected_tag = engine.m2.compute_5digit_tag(cand[0:2], cand[2:4])
    if match:
        return {
            "tckn": cand,
            "is_valid_tckn": True,
            "is_canary": True,
            "source_id": match.source_id,
            "source_name": match.source_name,
            "serial_no": match.serial_no,
            "observed_tag": cand[4:9],
            "expected_tag": expected_tag,
            "reason": f"KRİTİK ALARM: Bu TCKN '{match.source_name}' (SRC-{match.source_id}, Seri={match.serial_no}) kaynağına ait kriptografik bir tuzak (canary) kaydıdır!",
        }
    return {
        "tckn": cand,
        "is_valid_tckn": True,
        "is_canary": False,
        "source_id_prefix": cand[0:2],
        "serial_prefix": cand[2:4],
        "observed_tag": cand[4:9],
        "expected_tag": expected_tag,
        "reason": f"Normal TCKN (Decoy Değil): Gözlenen 5 haneli orta kısım ({cand[4:9]}) beklenen HMAC etiketi ({expected_tag}) ile eşleşmedi.",
    }


@app.get("/api/audit/logs")
async def get_audit_logs():
    entries = [asdict(e) for e in engine.m4.get_all_entries()]
    verification = asdict(engine.m4.verify_chain())
    return {
        "verification": verification,
        "entries": entries,
    }


@app.post("/api/audit/tamper")
async def simulate_audit_tamper(req: TamperSimulationRequest):
    engine.m4.close()
    if req.attack_type == "restore":
        if UI_CLEAN_BACKUP_DB.exists():
            shutil.copyfile(UI_CLEAN_BACKUP_DB, UI_AUDIT_DB)
        else:
            engine.m4.reset_log()
            _seed_initial_audit_logs_if_empty()
        return await get_audit_logs()

    entries = engine.m4.get_all_entries()
    if len(entries) < 2:
        _seed_initial_audit_logs_if_empty()
        entries = engine.m4.get_all_entries()

    engine.m4.close()
    target = req.target_seq or max(1, len(entries) // 2)

    conn = sqlite3.connect(str(UI_AUDIT_DB))
    try:
        conn.row_factory = sqlite3.Row
        if req.attack_type == "modify":
            conn.execute(
                "UPDATE audit_log SET action='TAMPERED_BY_ATTACKER', endpoint='spoofed.log.entry' WHERE seq_no=?",
                (target,),
            )
            conn.commit()
        elif req.attack_type == "delete":
            conn.execute("DELETE FROM audit_log WHERE seq_no=?", (target,))
            conn.commit()
        elif req.attack_type == "reorder":
            t1 = min(target, len(entries) - 1)
            t2 = t1 + 1
            r1 = dict(conn.execute("SELECT * FROM audit_log WHERE seq_no=?", (t1,)).fetchone())
            r2 = dict(conn.execute("SELECT * FROM audit_log WHERE seq_no=?", (t2,)).fetchone())
            for col in (
                "seq_no", "timestamp", "client_id", "endpoint", "action",
                "prompt_sha256", "pii_counts_json", "canary_alert", "prev_hmac", "entry_hmac"
            ):
                conn.execute(f"UPDATE audit_log SET {col}=? WHERE row_id=?", (r2[col], r1["row_id"]))
                conn.execute(f"UPDATE audit_log SET {col}=? WHERE row_id=?", (r1[col], r2["row_id"]))
            conn.commit()
        else:
            raise HTTPException(status_code=400, detail=f"Unknown attack_type: {req.attack_type}")
    finally:
        conn.close()

    return await get_audit_logs()


@app.get("/api/dataset")
async def get_dataset(
    decoys_only: bool = Query(False),
    search: str = Query(""),
    limit: int = Query(50),
):
    rows = DECOYS_DATA if decoys_only else CUSTOMERS_DATA
    if search.strip():
        q = search.strip().lower()
        rows = [
            r for r in rows
            if q in r["full_name"].lower()
            or q in r["tckn"].lower()
            or q in r["iban"].lower()
            or q in r["source_table"].lower()
        ]
    return {
        "total_matching": len(rows),
        "decoys_total": len(DECOYS_DATA),
        "dataset_total": len(CUSTOMERS_DATA),
        "records": rows[:limit],
        "decoys": DECOYS_DATA,
    }


@app.get("/api/exposure-logs")
async def get_server_exposure():
    return {
        "total_received": len(RECEIVED_REQUESTS),
        "logs": list(reversed(RECEIVED_REQUESTS[-50:])),
    }


@app.get("/api/results")
async def get_precomputed_results():
    res_path = RESULTS_DIR / "test_results.json"
    if not res_path.exists():
        raise HTTPException(status_code=404, detail="test_results.json not found")
    return json.loads(res_path.read_text(encoding="utf-8"))
