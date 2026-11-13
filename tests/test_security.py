"""API input validation and SSRF guards (no network access needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asyncio
import base64
import io
import ipaddress
import unittest

from PIL import Image

import helpers  # noqa: F401  (puts the project root on sys.path)
from api import security


def _png_bytes(size=(4, 4)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, "PNG")
    return buf.getvalue()


class SecurityTests(unittest.TestCase):
    def test_private_and_metadata_addresses_are_not_public(self):
        for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "100.64.0.1", "::1",
                   "::ffff:127.0.0.1", "fd00::1"):
            self.assertFalse(security._is_public(ipaddress.ip_address(ip)), ip)
        self.assertTrue(security._is_public(ipaddress.ip_address("8.8.8.8")))

    def test_resolve_safe_rejects_bad_urls(self):
        for url in ("ftp://example.com/x.png", "http://127.0.0.1/x.png", "http://user:pw@example.com/x",
                    "http://169.254.169.254/latest/meta-data"):
            with self.assertRaises(security.UnsafeURLError, msg=url):
                asyncio.run(security.resolve_safe(url))

    def test_data_uri_and_format_detection(self):
        data = _png_bytes()
        uri = "data:image/jpeg;base64," + base64.b64encode(data).decode()   # wrong MIME on purpose
        decoded = security.decode_data_uri(uri)
        self.assertEqual(security.validate_image_bytes(decoded), ".png")

    def test_rejects_non_images_and_oversize(self):
        with self.assertRaises(security.InvalidImageError):
            security.validate_image_bytes(b"not an image")
        with self.assertRaises(security.InputTooLargeError):
            security.decode_data_uri("data:image/png;base64," + "A" * 100, max_bytes=10)


if __name__ == "__main__":
    unittest.main()
