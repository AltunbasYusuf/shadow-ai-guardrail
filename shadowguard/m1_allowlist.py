"""
Module M1: Certificate-Based Endpoint Authentication and Allowlisting.

Verifies two conditions before classifying an AI service as Approved:
1. The destination hostname is in the organization's approved allowlist.
2. The upstream X.509 certificate is cryptographically signed by the trusted Corporate Root CA,
   is within its validity window, and matches the target hostname in its SAN / CommonName.
"""

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Set
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives.asymmetric import padding

from shadowguard.config import DEFAULT_CONFIG, CERTS_DIR


@dataclass
class EndpointAuthResult:
    hostname: str
    is_approved: bool
    in_allowlist: bool
    cert_verified: bool
    reason: str


class EndpointAllowlistVerifier:
    """Implements M1: Endpoint Allowlist + X.509 Certificate Verification."""

    def __init__(
        self,
        approved_endpoints: Optional[Set[str]] = None,
        ca_cert_path: Optional[Path] = None,
    ):
        self.approved_endpoints = approved_endpoints or set(DEFAULT_CONFIG.approved_endpoints)
        self.ca_cert_path = ca_cert_path or DEFAULT_CONFIG.ca_cert_path
        self._ca_cert: Optional[x509.Certificate] = None
        if self.ca_cert_path and self.ca_cert_path.exists():
            self._ca_cert = x509.load_pem_x509_certificate(self.ca_cert_path.read_bytes())

    def reload_ca(self):
        if self.ca_cert_path and self.ca_cert_path.exists():
            self._ca_cert = x509.load_pem_x509_certificate(self.ca_cert_path.read_bytes())

    def verify_endpoint(
        self,
        hostname: str,
        cert_pem: Optional[bytes] = None,
    ) -> EndpointAuthResult:
        """
        Evaluates whether `hostname` is an approved AI endpoint with a valid CA-signed certificate.
        If `cert_pem` is not explicitly provided, loads the corresponding endpoint certificate from `certs/`.
        """
        clean_host = hostname.split(":")[0].strip().lower()
        in_allowlist = clean_host in self.approved_endpoints

        if not in_allowlist:
            return EndpointAuthResult(
                hostname=clean_host,
                is_approved=False,
                in_allowlist=False,
                cert_verified=False,
                reason=f"Hostname '{clean_host}' is not in the corporate AI allowlist.",
            )

        if self._ca_cert is None:
            self.reload_ca()
        if self._ca_cert is None:
            return EndpointAuthResult(
                hostname=clean_host,
                is_approved=False,
                in_allowlist=True,
                cert_verified=False,
                reason="Corporate Root CA certificate is missing; cannot verify upstream TLS.",
            )

        if cert_pem is None:
            candidate_path = CERTS_DIR / f"{clean_host}.pem"
            if candidate_path.exists():
                cert_pem = candidate_path.read_bytes()
            else:
                return EndpointAuthResult(
                    hostname=clean_host,
                    is_approved=False,
                    in_allowlist=True,
                    cert_verified=False,
                    reason=f"No upstream X.509 certificate presented for '{clean_host}'.",
                )

        try:
            cert = x509.load_pem_x509_certificate(cert_pem)

            # 1. Check validity period
            now = datetime.datetime.now(datetime.timezone.utc)
            if now < cert.not_valid_before_utc or now > cert.not_valid_after_utc:
                return EndpointAuthResult(
                    hostname=clean_host,
                    is_approved=False,
                    in_allowlist=True,
                    cert_verified=False,
                    reason="Upstream certificate is expired or not yet valid.",
                )

            # 2. Check issuer matches Corporate Root CA subject
            if cert.issuer != self._ca_cert.subject:
                return EndpointAuthResult(
                    hostname=clean_host,
                    is_approved=False,
                    in_allowlist=True,
                    cert_verified=False,
                    reason=f"Certificate issuer '{cert.issuer.rfc4514_string()}' is not Corporate Root CA.",
                )

            # 3. Verify cryptographic signature using Corporate Root CA public key
            ca_pub_key = self._ca_cert.public_key()
            ca_pub_key.verify(
                cert.signature,
                cert.tbs_certificate_bytes,
                padding.PKCS1v15(),
                cert.signature_hash_algorithm,
            )

            # 4. Verify hostname matches SAN or Common Name
            san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
            dns_names = [d.lower() for d in san_ext.value.get_values_for_type(x509.DNSName)]
            cn_attrs = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
            cn_names = [a.value.lower() for a in cn_attrs]

            if clean_host not in dns_names and clean_host not in cn_names:
                return EndpointAuthResult(
                    hostname=clean_host,
                    is_approved=False,
                    in_allowlist=True,
                    cert_verified=False,
                    reason=f"Certificate SAN/CN {dns_names} does not match '{clean_host}'.",
                )

            return EndpointAuthResult(
                hostname=clean_host,
                is_approved=True,
                in_allowlist=True,
                cert_verified=True,
                reason="Endpoint is in allowlist and X.509 certificate is verified by Corporate Root CA.",
            )

        except Exception as exc:
            return EndpointAuthResult(
                hostname=clean_host,
                is_approved=False,
                in_allowlist=True,
                cert_verified=False,
                reason=f"X.509 cryptographic verification failed: {exc}",
            )
