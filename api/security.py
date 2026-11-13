"""
Outbound-request safety and input validation for the API.

SSRF protection (image URLs and webhook callback URLs):
  - Only http/https, no embedded credentials.
  - The hostname is resolved once (without blocking the event loop) and EVERY
    resolved address must be globally routable (`ip.is_global`) — this blocks
    loopback, RFC1918, link-local/cloud metadata (169.254.169.254), CGNAT
    (100.64.0.0/10), reserved ranges and IPv4-mapped IPv6 variants.
  - The connection is then pinned to the validated IP (Host header + TLS SNI
    keep the original hostname), so a DNS rebinding answer between the check
    and the connect cannot redirect the request to an internal address.
  - Redirects are followed manually (relative Location headers resolved with
    urljoin) and every hop is re-validated.
  - Set ALLOW_PRIVATE_URLS=true for local development (e.g. a webhook receiver
    on localhost).

Size and content limits:
  - MAX_DOWNLOAD_MB caps both URL downloads (streamed) and base64 payloads.
  - MAX_IMAGE_PIXELS caps decoded image dimensions (decompression bombs).
  - Payloads must decode as a supported image format.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import ipaddress
import os
import socket
from urllib.parse import SplitResult, urljoin, urlsplit, urlunsplit

import httpx
from PIL import Image

ALLOW_PRIVATE_URLS = os.getenv("ALLOW_PRIVATE_URLS", "false").lower() == "true"
MAX_DOWNLOAD_BYTES = int(os.getenv("MAX_DOWNLOAD_MB", "25")) * 1024 * 1024
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "40000000"))
MAX_REDIRECTS = 3
FETCH_TIMEOUT_SECONDS = 30

FORMAT_TO_EXT: dict[str, str] = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tiff",
    "GIF": ".gif",
}


def _too_large(max_bytes: int) -> str:
    return f"Image exceeds the {max_bytes / (1024 * 1024):.3g} MB size limit."


class UnsafeURLError(ValueError):
    """URL scheme/host is not allowed or resolves to a non-public address."""


class InputTooLargeError(ValueError):
    """Payload exceeds a configured size limit."""


class InvalidImageError(ValueError):
    """Payload is not a decodable image in a supported format."""


# ── URL validation ────────────────────────────────────────────────────────────

def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def resolve_safe(url: str) -> tuple[SplitResult, str | None]:
    """
    Validate url and return (parsed_url, pinned_ip).
    pinned_ip is None when ALLOW_PRIVATE_URLS is set (no pinning).
    Raises UnsafeURLError.
    """
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in ("http", "https"):
        raise UnsafeURLError(f"URL scheme '{parts.scheme}' is not allowed (use http or https).")
    if not parts.hostname:
        raise UnsafeURLError("URL has no hostname.")
    if parts.username or parts.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")
    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    except ValueError:
        raise UnsafeURLError("URL has an invalid port.")

    if ALLOW_PRIVATE_URLS:
        return parts, None

    host = parts.hostname
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if not _is_public(literal):
            raise UnsafeURLError(f"URL points to a non-public address ({host}).")
        return parts, str(literal)

    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise UnsafeURLError(f"Could not resolve host '{host}'.")

    addresses = [info[4][0] for info in infos]
    if not addresses:
        raise UnsafeURLError(f"Could not resolve host '{host}'.")
    for addr in addresses:
        if not _is_public(ipaddress.ip_address(addr.split("%", 1)[0])):
            raise UnsafeURLError(f"Host '{host}' resolves to a non-public address.")
    return parts, addresses[0]


def _pinned_request_args(parts: SplitResult, ip: str | None) -> tuple[str, dict, dict]:
    """Return (request_url, headers, extensions) that connect to `ip` but present the original host."""
    if ip is None:
        return urlunsplit(parts), {}, {}

    host = parts.hostname
    port_suffix = f":{parts.port}" if parts.port else ""
    ip_netloc = (f"[{ip}]" if ":" in ip else ip) + port_suffix
    host_header = (f"[{host}]" if ":" in host else host) + port_suffix

    request_url = urlunsplit((parts.scheme, ip_netloc, parts.path or "/", parts.query, ""))
    extensions = {"sni_hostname": host} if parts.scheme.lower() == "https" else {}
    return request_url, {"Host": host_header}, extensions


# ── Outbound requests ─────────────────────────────────────────────────────────

async def fetch_image_bytes(url: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
    """
    GET url with SSRF protection, manual redirect validation and a streamed
    size cap. Raises UnsafeURLError, InputTooLargeError or httpx errors.
    """
    current = url
    # trust_env=False: an environment proxy would bypass IP pinning.
    async with httpx.AsyncClient(timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=False, trust_env=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            parts, ip = await resolve_safe(current)
            req_url, headers, extensions = _pinned_request_args(parts, ip)
            request = client.build_request("GET", req_url, headers=headers, extensions=extensions)
            response = await client.send(request, stream=True)
            try:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise UnsafeURLError("Redirect without a Location header.")
                    current = urljoin(current, location)
                    continue

                response.raise_for_status()

                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise InputTooLargeError(_too_large(max_bytes))

                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    buf += chunk
                    if len(buf) > max_bytes:
                        raise InputTooLargeError(_too_large(max_bytes))
                return bytes(buf)
            finally:
                await response.aclose()

    raise UnsafeURLError(f"Too many redirects (>{MAX_REDIRECTS}).")


async def post_json(url: str, payload: dict, timeout: float = 10) -> int:
    """POST JSON with SSRF protection; redirects are not followed. Returns the HTTP status."""
    parts, ip = await resolve_safe(url)
    req_url, headers, extensions = _pinned_request_args(parts, ip)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as client:
        request = client.build_request("POST", req_url, json=payload, headers=headers, extensions=extensions)
        response = await client.send(request)
        return response.status_code


# ── Payload validation ────────────────────────────────────────────────────────

def decode_data_uri(image: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
    """Decode 'data:<mime>;base64,<data>'. Raises InvalidImageError / InputTooLargeError."""
    try:
        header, data = image.split(",", 1)
    except ValueError:
        raise InvalidImageError("Malformed data URI (expected data:<mime>;base64,<data>).")
    if ";base64" not in header.lower():
        raise InvalidImageError("Data URI must be base64-encoded.")
    # base64 inflates by 4/3; reject before decoding to bound memory.
    if len(data) > (max_bytes * 4) // 3 + 4:
        raise InputTooLargeError(_too_large(max_bytes))
    try:
        return base64.b64decode(data)
    except (binascii.Error, ValueError):
        raise InvalidImageError("Invalid base64 data in image field.")


def validate_image_bytes(data: bytes) -> str:
    """
    Check that data is a supported image within MAX_IMAGE_PIXELS.
    Returns the file extension to save it with.
    """
    if not data:
        raise InvalidImageError("Image payload is empty.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            w, h = img.size
            if w * h > MAX_IMAGE_PIXELS:
                raise InputTooLargeError(
                    f"Image is {w}x{h} ({w * h:,} px); the limit is {MAX_IMAGE_PIXELS:,} px."
                )
            img.verify()
    except InputTooLargeError:
        raise
    except Image.DecompressionBombError:
        raise InputTooLargeError("Image dimensions exceed the decompression-bomb limit.")
    except Exception:
        raise InvalidImageError("Payload is not a valid image.")

    ext = FORMAT_TO_EXT.get(fmt or "")
    if not ext:
        raise InvalidImageError(
            f"Unsupported image format '{fmt}'. Supported: {', '.join(sorted(FORMAT_TO_EXT))}"
        )
    return ext
