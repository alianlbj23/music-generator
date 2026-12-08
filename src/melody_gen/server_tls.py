"""伺服器模式的自簽 HTTPS 憑證：產生、重複使用、指紋。

憑證和私鑰放在不進 git 的 data/tls/。自簽憑證不會被瀏覽器信任，第一次連線會跳出警告；
使用者可以比對選單顯示的指紋，確認連到的是自己的主機。
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import os
from pathlib import Path

from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from melody_gen.server_security import classify_bind_address, ensure_private_dir, restrict_to_owner

log = logging.getLogger(__name__)

CERT_NAME = "server-cert.pem"
KEY_NAME = "server-key.pem"
VALID_DAYS = 365
RENEW_BEFORE_DAYS = 14


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _is_usable(
    cert_path: Path, key_path: Path, ip: ipaddress.IPv4Address, now: dt.datetime
) -> bool:
    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except (OSError, ValueError, TypeError, UnsupportedAlgorithm, x509.ExtensionNotFound):
        return False
    same_key = key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    ) == cert.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return (
        same_key
        and ip in san.get_values_for_type(x509.IPAddress)
        and cert.not_valid_before_utc <= now
        and now + dt.timedelta(days=RENEW_BEFORE_DAYS) < cert.not_valid_after_utc
    )


def _write_private(path: Path, data: bytes) -> None:
    """寫入私鑰；POSIX 上建立時就限制為只有擁有者可讀寫。"""
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    restrict_to_owner(path)  # Windows 上 0o600 沒有作用，另外用 ACL 限制


def ensure_certificate(
    address: str, tls_dir: Path, now: dt.datetime | None = None
) -> tuple[Path, Path]:
    """確保 tls_dir 裡有可用於 address 的自簽憑證，回傳 (憑證路徑, 私鑰路徑)。

    已有的憑證若位址相符、尚未接近到期就沿用；否則重新產生（指紋會改變）。
    """
    if classify_bind_address(address) == "loopback":
        ip = ipaddress.IPv4Address("127.0.0.1")
    else:
        ip = ipaddress.IPv4Address(address.strip())
    now = now or _now()
    cert_path, key_path = tls_dir / CERT_NAME, tls_dir / KEY_NAME
    if _is_usable(cert_path, key_path, ip, now):
        return cert_path, key_path

    ensure_private_dir(tls_dir)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"melody-gen {ip}")])
    sans = [x509.IPAddress(ip), x509.DNSName("localhost")]
    if ip != ipaddress.IPv4Address("127.0.0.1"):
        sans.append(x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")))
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=VALID_DAYS))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    _write_private(
        key_path,
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    log.info("已產生自簽 HTTPS 憑證（位址 %s，有效 %d 天）", ip, VALID_DAYS)
    return cert_path, key_path


def fingerprint_sha256(cert_path: Path) -> str:
    """憑證的 SHA-256 指紋（AA:BB:… 格式），和瀏覽器「檢視憑證」顯示的相同。"""
    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    digest = cert.fingerprint(hashes.SHA256())
    return ":".join(f"{b:02X}" for b in digest)
