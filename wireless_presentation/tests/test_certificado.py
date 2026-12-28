import datetime

from cryptography import x509

import certificado


def _cargar(ruta):
    return x509.load_pem_x509_certificate(ruta.read_bytes())


def test_ip_en_san_y_ca(tmp_path):
    crt, key = certificado.asegurar_certificado(tmp_path, ["192.168.1.50"])
    cert = _cargar(crt)
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    ips = {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    assert {"192.168.1.50", "127.0.0.1"} <= ips
    assert "localhost" in san.get_values_for_type(x509.DNSName)
    assert cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is True
    ku = cert.extensions.get_extension_for_class(x509.KeyUsage).value
    assert ku.digital_signature and ku.key_cert_sign
    dias = (cert.not_valid_after_utc - cert.not_valid_before_utc).days
    assert 396 <= dias <= 398
    assert key.is_file()


def test_reutiliza_si_no_cambia(tmp_path):
    crt, _ = certificado.asegurar_certificado(tmp_path, ["192.168.1.50"])
    serie = _cargar(crt).serial_number
    crt, _ = certificado.asegurar_certificado(tmp_path, ["192.168.1.50"])
    assert _cargar(crt).serial_number == serie


def test_regenera_si_cambia_la_ip(tmp_path):
    crt, _ = certificado.asegurar_certificado(tmp_path, ["192.168.1.50"])
    serie = _cargar(crt).serial_number
    crt, _ = certificado.asegurar_certificado(tmp_path, ["10.0.0.7"])
    cert = _cargar(crt)
    assert cert.serial_number != serie
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "10.0.0.7" in {str(i) for i in san.get_values_for_type(x509.IPAddress)}


def test_regenera_si_esta_por_vencer(tmp_path, monkeypatch):
    crt, _ = certificado.asegurar_certificado(tmp_path, ["192.168.1.50"])
    serie = _cargar(crt).serial_number
    monkeypatch.setattr(certificado, "MARGEN_RENOVAR", datetime.timedelta(days=500))
    crt, _ = certificado.asegurar_certificado(tmp_path, ["192.168.1.50"])
    assert _cargar(crt).serial_number != serie


def test_detectar_ips_filtra():
    for ip in certificado.detectar_ips():
        assert not ip.startswith("169.254.") and not ip.startswith("127.")


def test_es_dudosa():
    assert certificado.es_dudosa("172.20.0.1")
    assert not certificado.es_dudosa("192.168.1.5")
