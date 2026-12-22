# ShadowGuard: A Cryptographic Approach to Detecting and Mitigating Shadow AI Risks

**Author:** Yusuf ALTUNBAŞ (2022510091)  
**Department:** Department of Computer Engineering, Dokuz Eylül University, İzmir, Türkiye

---

## 1. Overview

**ShadowGuard** is a cryptographic forward proxy layer designed to prevent sensitive corporate and personal data (PII) leakage to unsanctioned external AI services (*Shadow AI*) while preserving employee productivity and regulatory compliance (GDPR / KVKK).

Outgoing employee prompts are intercepted at the proxy and processed through four cryptographic modules (**M1–M4**):

1. **Module M1 (`shadowguard/m1_allowlist.py`) — Certificate-Based Endpoint Authentication & Allowlisting:**  
   Verifies whether the destination AI service hostname is on the corporate allowlist (`approved.ai.test`) and cryptographically validates its upstream X.509 certificate against the Corporate Trusted Root CA (`certs/corp_root_ca.pem`). Sanctioned traffic is forwarded unchanged.
2. **Module M2 (`shadowguard/m2_canary.py`) — Stateless Cryptographic Canary / Decoy Verification:**  
   Screens unapproved AI traffic for planted decoy records to detect bulk table or document exfiltration. A decoy Turkish Identity Number (TCKN, 11 digits) embeds a 2-digit `source_id` ($11\dots99$), a 2-digit `serial_no` ($00\dots99$), a 5-digit truncated $\text{HMAC-SHA256}(K_c, \text{source-id} \parallel \text{serial-no}) \bmod 10^5$ tag, and 2 official TCKN check digits ($d_{10}, d_{11}$). Because the proxy recomputes the HMAC tag statelessly using secret key $K_c$, no decoy database is required at the proxy, an attacker who observes one decoy cannot forge a decoy for another source without $K_c$, and random valid TCKNs match with probability $10^{-5}$.
3. **Module M3 (`shadowguard/pii_detector.py`, `shadowguard/m3_fpe.py`) — PII Detection, Format-Preserving Encryption (FF1 & FAST), and Response Detokenization:**  
   Combines regular expressions + official checksum validators (TCKN mod-10 rules and Turkish IBAN ISO 7064 Mod 97-10) with a Turkish Named-Entity Recognizer (NER) to detect **Names**, **TCKNs**, **IBANs**, and **Phone Numbers**. Each detected entity is encrypted under a session key using either **NIST SP 800-38G FF1** (10-round AES Feistel network baseline) or **FAST** (high-speed S-Box + word-diffusion SPN alternative by Durak et al.), preserving exact field formats and valid checksums. The proxy maintains a bidirectional per-request mapping and detokenizes the AI response so the employee sees the original values.
4. **Module M4 (`shadowguard/m4_audit.py`) — Tamper-Evident HMAC-Chained SQLite Audit Log:**  
   Records every request event in SQLite (`data/audit_log.db`) without storing plaintext prompts (storing only `SHA-256(outgoing_payload)`), chained via:

   $$h_i = \text{HMAC-SHA256}(K_{\text{log}}, h_{i-1} \parallel \text{event}_i), \quad h_0 = 0^{64}$$

   Any modification, deletion, or reordering of log entries breaks the cryptographic chain at the first altered entry.

---

## 2. Project Structure

```text
shadow-ai-guardrail/
├── shadowguard/
│   ├── __init__.py
│   ├── config.py             # Cryptographic keys (Kc, Kfpe, Klog), allowlist, protected sources
│   ├── m1_allowlist.py       # M1: Endpoint allowlist & X.509 certificate signature verification
│   ├── m2_canary.py          # M2: Stateless HMAC canary TCKN generator & detector
│   ├── pii_detector.py       # M3a: Turkish PII detector (TCKN, IBAN, Phone, Name NER)
│   ├── m3_fpe.py             # M3b: Format-Preserving Encryption (FF1 & FAST) + Detokenizer
│   ├── m4_audit.py           # M4: Tamper-evident HMAC-chained SQLite audit log & verifier
│   ├── engine.py             # Unified M1 -> M2 -> M3 -> M4 pipeline
│   ├── mitm_addon.py         # mitmproxy Python add-on
│   └── proxy_server.py       # Standalone FastAPI/ASGI Forward Proxy Gateway
├── ui/
│   ├── app.py                        # FastAPI backend for the interactive simulator UI
│   ├── index.html                    # Animated 5-station flow simulator (server-backed)
│   └── shadowguard_standalone.html   # Offline single-file flow simulator (zero server)
├── certs/
│   └── generate_certs.py     # Generates local X.509 CA & endpoint certs (*.key/*.pem gitignored)
├── data/
│   ├── generate_dataset.py   # Turkish locale synthetic dataset generator (1,000 rows + 5 decoys)
│   ├── customers_1000.csv    # Generated 1,000 synthetic Turkish customer records
│   ├── customers_1000.json   # JSON dataset
│   └── decoys_manifest.json  # Manifest of the 5 planted decoy records (SRC-11..SRC-15)
│                             # (data/audit_log.db is auto-generated at runtime & gitignored)
├── mock_ai_server/
│   └── server.py             # Mock AI server serving approved.ai.test & shadow.ai.test
├── client/
│   └── client_runner.py      # Employee workstation prompt sender (Proxy & Direct modes)
├── tests/
│   └── run_all_tests.py      # Full experimental suite (Scenarios S1-S7) & chart generator
├── results/
│   ├── test_results.json     # Complete quantitative results for S1-S7
│   └── graphs/               # High-resolution evaluation figures (Figures 1-6)
├── docker-compose.yml        # Multi-container test environment
├── Dockerfile.proxy          # ShadowGuard mitmproxy container
├── Dockerfile.mock_ai        # Mock AI Server container
└── Dockerfile.client         # Client test runner container
```

---

## 3. Running the System and Evaluation Suite

### Install Dependencies
```bash
pip install fastapi uvicorn httpx cryptography faker matplotlib numpy
```

### Interactive Web UI Simulator (`uvicorn`)
Start the interactive 5-station flow simulator (`Client → Proxy Encrypt/Block → AI → Proxy Decrypt → Client`) with the live Python cryptographic backend:
```bash
uvicorn ui.app:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.  
*(No server? Open `ui/shadowguard_standalone.html` directly in any browser.)*

### Experimental Evaluation Suite (S1–S7 & Graphs)
```bash
python tests/run_all_tests.py
```

### Docker Compose Test Environment
Generate the local `.test` CA and endpoint certificates once before starting Docker Compose (`ui/app.py` and `tests/run_all_tests.py` generate them automatically):
```bash
python certs/generate_certs.py
docker compose up --build
```
