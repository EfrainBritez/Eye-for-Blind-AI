"""Certificado HTTPS autofirmado para la IP local (necesario para getUserMedia en el celular)."""
import datetime
import ipaddress
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

NOMBRE_CRT = "servidor.crt"
NOMBRE_KEY = "servidor.key"
DIAS_VALIDEZ = 397
MARGEN_RENOVAR = datetime.timedelta(days=7)


def ruta_ip_defecto():
    """IP de la interfaz que usa la ruta por defecto (no envía paquetes)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def es_dudosa(ip):
    """172.16-31.* suele ser vEthernet/WSL/Hyper-V/Docker, no la WiFi."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return True
    return a in ipaddress.ip_network("172.16.0.0/12")


def detectar_ips():
    """Lista de IPv4 locales: primero la de la ruta por defecto. Sin 169.254.* ni 127.*."""
    ips = []
    principal = ruta_ip_defecto()
    if principal:
        ips.append(principal)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.append(info[4][0])
    except OSError:
        pass
    vistas, salida = set(), []
    for ip in ips:
        if ip in vistas or ip.startswith("169.254.") or ip.startswith("127.") or ip == "0.0.0.0":
            continue
        vistas.add(ip)
        salida.append(ip)
    return salida


def _leer_san(crt_ruta):
    cert = x509.load_pem_x509_certificate(Path(crt_ruta).read_bytes())
    ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    ips = {str(i) for i in ext.get_values_for_type(x509.IPAddress)}
    return cert, ips


def _es_valido(crt, key, ips):
    if not (Path(crt).is_file() and Path(key).is_file()):
        return False
    try:
        cert, san = _leer_san(crt)
        ahora = datetime.datetime.now(datetime.timezone.utc)
        if cert.not_valid_after_utc - ahora < MARGEN_RENOVAR or cert.not_valid_before_utc > ahora:
            return False
        return all(ip in san for ip in ips)
    except Exception:  # noqa: BLE001
        return False


def asegurar_certificado(directorio, ips):
    """Devuelve (ruta_crt, ruta_key); genera o regenera si falta una IP en el SAN o vence."""
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    crt, key = directorio / NOMBRE_CRT, directorio / NOMBRE_KEY
    ips = list(dict.fromkeys(list(ips) + ["127.0.0.1"]))
    if _es_valido(crt, key, ips):
        return crt, key

    clave = ec.generate_private_key(ec.SECP256R1())
    host = socket.gethostname() or "localhost"
    nombre = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, f"YOLO26 blind_aid {host}"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "YOLO26 blind_aid wireless (autofirmado)"),
    ])
    san = [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
    san += [x509.DNSName("localhost")]
    if host.lower() != "localhost":
        san.append(x509.DNSName(host))
    ahora = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(nombre)
        .issuer_name(nombre)
        .public_key(clave.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(ahora - datetime.timedelta(minutes=5))
        .not_valid_after(ahora + datetime.timedelta(days=DIAS_VALIDEZ))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, key_cert_sign=True, content_commitment=False, key_encipherment=False,
            data_encipherment=False, key_agreement=False, crl_sign=False, encipher_only=False,
            decipher_only=False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(clave, hashes.SHA256())
    )
    key.write_bytes(clave.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return crt, key
