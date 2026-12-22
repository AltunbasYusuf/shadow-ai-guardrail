"""
Generates X.509 Certificates for ShadowGuard Module M1 (Endpoint Allowlist + TLS Certificate Verification):
1. Corporate Trusted Root CA (corp_root_ca.pem)
2. Approved AI Service Certificate signed by Corporate Root CA (approved.ai.test.pem)
3. Shadow AI Service Certificate signed by an external untrusted issuer (shadow.ai.test.pem)
4. Spoofed Approved AI Certificate (self-signed, not signed by Corporate Root CA) for security testing
"""

import datetime
from pathlib import Path
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa

CERTS_DIR = Path(__file__).resolve().parent


def _generate_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _save_cert_and_key(cert: x509.Certificate, key, prefix: str):
    cert_path = CERTS_DIR / f"{prefix}.pem"
    key_path = CERTS_DIR / f"{prefix}.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def generate_all_certificates() -> dict:
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)

    # 1. Corporate Trusted Root CA
    ca_key = _generate_key()
    ca_subject = ca_issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "TR"),
            x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "Izmir"),
            x509.NameAttribute(NameOID.LOCALITY_NAME, "Buca"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Dokuz Eylul Corporate Security CA"),
            x509.NameAttribute(NameOID.COMMON_NAME, "ShadowGuard Corporate Root CA"),
        ]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_subject)
        .issuer_name(ca_issuer)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    ca_cert_path, _ = _save_cert_and_key(ca_cert, ca_key, "corp_root_ca")

    # 2. Approved AI Service Certificate (signed by Corporate Root CA)
    app_key = _generate_key()
    app_subject = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "TR"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Sanctioned Enterprise AI Service"),
            x509.NameAttribute(NameOID.COMMON_NAME, "approved.ai.test"),
        ]
    )
    app_cert = (
        x509.CertificateBuilder()
        .subject_name(app_subject)
        .issuer_name(ca_subject)
        .public_key(app_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("approved.ai.test")]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    app_cert_path, _ = _save_cert_and_key(app_cert, app_key, "approved.ai.test")

    # 3. Shadow AI Service Certificate (External / Untrusted Issuer)
    shadow_key = _generate_key()
    shadow_subject = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Unsanctioned External Shadow AI Inc."),
            x509.NameAttribute(NameOID.COMMON_NAME, "shadow.ai.test"),
        ]
    )
    shadow_cert = (
        x509.CertificateBuilder()
        .subject_name(shadow_subject)
        .issuer_name(shadow_subject)
        .public_key(shadow_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("shadow.ai.test")]),
            critical=False,
        )
        .sign(shadow_key, hashes.SHA256())
    )
    shadow_cert_path, _ = _save_cert_and_key(shadow_cert, shadow_key, "shadow.ai.test")

    # 4. Spoofed Approved AI Certificate (Claims CN=approved.ai.test but NOT signed by Corporate CA)
    spoof_key = _generate_key()
    spoof_cert = (
        x509.CertificateBuilder()
        .subject_name(app_subject)
        .issuer_name(shadow_subject)
        .public_key(spoof_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("approved.ai.test")]),
            critical=False,
        )
        .sign(spoof_key, hashes.SHA256())
    )
    spoof_cert_path, _ = _save_cert_and_key(spoof_cert, spoof_key, "spoofed_approved.ai.test")

    return {
        "ca_cert": ca_cert_path,
        "approved_cert": app_cert_path,
        "shadow_cert": shadow_cert_path,
        "spoofed_cert": spoof_cert_path,
    }


if __name__ == "__main__":
    paths = generate_all_certificates()
    for k, v in paths.items():
        print(f"Generated {k}: {v}")
