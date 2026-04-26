#!/usr/bin/env python3
"""
Step 0 — Coinbase API verification.

Answers one question: can we list 15-minute BTC event contracts via Coinbase's API?

Two probes:
  1. Public products endpoint (no auth) — confirms reachability and shows the
     response schema for FUTURE-type products.
  2. Authenticated products endpoint — uses CDP_API_KEY_NAME + CDP_PRIVATE_KEY
     from .env to sign a JWT (ES256) and request the user-scoped products list.

Run:  python verify_api.py
Then share the printed output (NOT .env contents) so we can adjust the bot
to the actual response shape.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import time
from collections import Counter
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

load_dotenv()

API_HOST = "api.coinbase.com"
PUBLIC_PRODUCTS = f"https://{API_HOST}/api/v3/brokerage/market/products"
AUTH_PRODUCTS = f"https://{API_HOST}/api/v3/brokerage/products"


def is_btc_product(product: dict) -> bool:
    pid = (product.get("product_id") or product.get("id") or "").upper()
    display = (product.get("display_name") or "").upper()
    return "BTC" in pid or "BTC" in display


def normalize_pem(pem: str) -> str:
    """
    Make a pasted PEM robust to common formatting issues:
      - literal '\\n' sequences (when dotenv didn't expand escapes)
      - blank lines inside the body (which the parser interprets as a header section)
      - leading/trailing whitespace
    """
    s = pem.strip()
    if "\\n" in s:
        s = s.replace("\\n", "\n")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines) + "\n"


def make_cdp_jwt(method: str, url: str, key_name: str, private_key_pem: str) -> str:
    """Build a CDP JWT (ES256) for an authenticated Coinbase request."""
    import jwt  # PyJWT

    pem = normalize_pem(private_key_pem)
    p = urlparse(url)
    uri = f"{method.upper()} {p.netloc}{p.path}"
    now = int(time.time())
    claims = {
        "iss": "cdp",
        "nbf": now,
        "exp": now + 120,
        "sub": key_name,
        "uri": uri,
    }
    headers = {"kid": key_name, "nonce": secrets.token_hex(16)}
    return jwt.encode(claims, pem, algorithm="ES256", headers=headers)


def summarize_products(label: str, data: dict) -> None:
    products = data.get("products") or data.get("data") or []
    print(f"  total products: {len(products)}")

    type_counts = Counter(p.get("product_type", "?") for p in products)
    print(f"  by product_type: {dict(type_counts)}")

    btc = [p for p in products if is_btc_product(p)]
    print(f"  BTC products: {len(btc)}")

    short_btc = []
    for p in btc:
        fpd = p.get("future_product_details") or {}
        ttl_ms = fpd.get("time_to_expiry_ms")
        try:
            ttl_sec = int(ttl_ms) / 1000 if ttl_ms else None
        except (TypeError, ValueError):
            ttl_sec = None
        if ttl_sec is not None and ttl_sec < 3600:
            short_btc.append((p, ttl_sec))

    print(f"  BTC products expiring in <1h: {len(short_btc)}")
    for p, ttl in short_btc:
        pid = p.get("product_id", "?")
        display = p.get("display_name", "")
        print(f"    - {pid}  '{display}'  ttl={ttl:.0f}s")

    if btc:
        print("  --- all BTC product IDs (for reference) ---")
        for p in btc[:20]:
            pid = p.get("product_id", "?")
            ptype = p.get("product_type", "?")
            display = p.get("display_name", "")
            fpd = p.get("future_product_details") or {}
            expiry = fpd.get("contract_expiry", "")
            print(f"    - {pid:24s} type={ptype:8s} '{display}' expiry={expiry}")
        if len(btc) > 20:
            print(f"    ... and {len(btc) - 20} more")


def probe_public() -> None:
    print("\n--- Probe 1: PUBLIC products endpoint (no auth required) ---")
    url = PUBLIC_PRODUCTS
    print(f"GET {url}?product_type=FUTURE")
    try:
        r = httpx.get(url, params={"product_type": "FUTURE"}, timeout=15)
    except Exception as e:
        print(f"  ERROR: {e!r}")
        return
    print(f"  HTTP {r.status_code}")
    if r.status_code != 200:
        print(f"  body: {r.text[:500]}")
        return
    summarize_products("public", r.json())


def probe_auth() -> None:
    key_name = os.getenv("CDP_API_KEY_NAME", "")
    private_key = os.getenv("CDP_PRIVATE_KEY", "")
    placeholders = ("REPLACE_ME", "PASTE_PRIVATE_KEY_HERE")
    creds_unset = (
        not key_name
        or not private_key
        or any(p in key_name for p in placeholders)
        or any(p in private_key for p in placeholders)
    )
    if creds_unset:
        print("\n--- Probe 2: SKIPPED (CDP creds not set in .env) ---")
        print("  Fill CDP_API_KEY_NAME and CDP_PRIVATE_KEY in .env to enable.")
        return

    print("\n--- Probe 2: AUTHENTICATED products endpoint (no product_type filter) ---")
    url = AUTH_PRODUCTS
    print(f"GET {url}")
    try:
        token = make_cdp_jwt("GET", url, key_name, private_key)
    except Exception as e:
        print(f"  JWT signing FAILED: {e!r}")
        print("  Likely cause: CDP_PRIVATE_KEY is not a valid EC private key in PEM format.")
        return
    headers = {"Authorization": f"Bearer {token}"}
    try:
        r = httpx.get(url, headers=headers, timeout=15)
    except Exception as e:
        print(f"  ERROR: {e!r}")
        return
    print(f"  HTTP {r.status_code}")
    if r.status_code == 401:
        print("  401 Unauthorized — JWT was rejected. Check key name + private key match.")
        print(f"  body: {r.text[:500]}")
        return
    if r.status_code != 200:
        print(f"  body: {r.text[:500]}")
        return
    summarize_products("auth", r.json())


def main() -> int:
    print("Coinbase API verification — Step 0")
    print("=" * 60)
    probe_public()
    probe_auth()
    print("\n" + "=" * 60)
    print("Done. Share this output (NOT .env contents) to continue.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
