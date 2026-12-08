import datetime as dt
import ipaddress
import re

import pytest
from cryptography import x509

from melody_gen import server_tls as tls
from melody_gen.errors import InvalidInputError


def _load(path):
    return x509.load_pem_x509_certificate(path.read_bytes())


def _san_ips(cert):
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return san.get_values_for_type(x509.IPAddress)


def test_creates_cert_and_key_for_address(tmp_path):
    cert_path, key_path = tls.ensure_certificate("192.168.1.20", tmp_path)
    assert cert_path.is_file() and key_path.is_file()
    cert = _load(cert_path)
    assert ipaddress.ip_address("192.168.1.20") in _san_ips(cert)
    assert ipaddress.ip_address("127.0.0.1") in _san_ips(cert)
    assert b"PRIVATE KEY" in key_path.read_bytes()
    assert b"PRIVATE KEY" not in cert_path.read_bytes()


def test_private_key_is_owner_only_on_posix(tmp_path):
    import os
    import stat

    _, key_path = tls.ensure_certificate("192.168.1.20", tmp_path)
    if os.name == "posix":
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600


def test_reuses_existing_valid_cert(tmp_path):
    cert_path, _ = tls.ensure_certificate("192.168.1.20", tmp_path)
    before = cert_path.read_bytes()
    tls.ensure_certificate("192.168.1.20", tmp_path)
    assert cert_path.read_bytes() == before


def test_regenerates_when_address_changes(tmp_path):
    cert_path, _ = tls.ensure_certificate("192.168.1.20", tmp_path)
    before = cert_path.read_bytes()
    tls.ensure_certificate("100.70.1.2", tmp_path)
    assert cert_path.read_bytes() != before
    assert ipaddress.ip_address("100.70.1.2") in _san_ips(_load(cert_path))


def test_regenerates_when_about_to_expire(tmp_path):
    cert_path, _ = tls.ensure_certificate("192.168.1.20", tmp_path)
    before = cert_path.read_bytes()
    not_after = _load(cert_path).not_valid_after_utc
    later = not_after - dt.timedelta(days=3)
    tls.ensure_certificate("192.168.1.20", tmp_path, now=later)
    assert cert_path.read_bytes() != before


def test_regenerates_when_files_are_corrupt(tmp_path):
    cert_path, key_path = tls.ensure_certificate("192.168.1.20", tmp_path)
    cert_path.write_text("garbage", encoding="utf-8")
    tls.ensure_certificate("192.168.1.20", tmp_path)
    assert ipaddress.ip_address("192.168.1.20") in _san_ips(_load(cert_path))


def test_validity_is_about_one_year(tmp_path):
    cert_path, _ = tls.ensure_certificate("192.168.1.20", tmp_path)
    cert = _load(cert_path)
    days = (cert.not_valid_after_utc - cert.not_valid_before_utc).days
    assert 360 <= days <= 400


def test_fingerprint_format(tmp_path):
    cert_path, _ = tls.ensure_certificate("192.168.1.20", tmp_path)
    fp = tls.fingerprint_sha256(cert_path)
    assert re.fullmatch(r"([0-9A-F]{2}:){31}[0-9A-F]{2}", fp)


def test_rejects_public_address(tmp_path):
    with pytest.raises(InvalidInputError):
        tls.ensure_certificate("8.8.8.8", tmp_path)


def test_regenerates_when_key_is_unusable(tmp_path):
    cert_path, key_path = tls.ensure_certificate("192.168.1.20", tmp_path)
    before = cert_path.read_bytes()
    key_path.write_bytes(b"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n")
    tls.ensure_certificate("192.168.1.20", tmp_path)
    assert cert_path.read_bytes() != before
