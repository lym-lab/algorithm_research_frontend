from __future__ import annotations

import hashlib
import hmac
import json
import os

from Crypto.Cipher import AES


def _hkdf_expand(prk: bytes, info: bytes, length: int) -> bytes:
    out, t = b"", b""
    for i in range(1, (length + 32) // 32 + 1):
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest()
        out += t
    return out[:length]


def _attr_secret(master: bytes, attr: str) -> bytes:
    prk = hmac.new(b"SpeechGuard-ABE-KDF", master, hashlib.sha256).digest()
    return _hkdf_expand(prk, attr.encode("utf-8"), 32)


def _derive(*secrets: bytes) -> bytes:
    acc = b"\0" * 32
    for s in secrets:
        acc = bytes(a ^ b for a, b in zip(acc, s))
    return _hkdf_expand(acc, b"speechguard-cpabe-kek", 32)


class CPABE:

    def __init__(self, master: bytes):
        self.master = master
        self.pub = hashlib.sha256(master).hexdigest()[:8]

    @classmethod
    def setup(cls, lam: int = 32) -> "CPABE":
        return cls(os.urandom(lam))

    def keygen(self, attributes: set[str]) -> dict[str, bytes]:
        return {a: _attr_secret(self.master, a) for a in attributes}

    def encrypt(self, policy: list[list[str]], message: bytes) -> str:
        if not policy or any(not t for t in policy):
            raise ValueError("policy must be DNF of non-empty attribute sets")
        k = os.urandom(32)
        nonce = os.urandom(12)
        c = AES.new(k, AES.MODE_GCM, nonce=nonce)
        ct, tag = c.encrypt_and_digest(message)
        wraps = []
        for term in sorted({tuple(sorted(t)) for t in policy}):
            kek = _derive(*(_attr_secret(self.master, a) for a in term))
            wnonce = os.urandom(12)
            wc = AES.new(kek, AES.MODE_GCM, nonce=wnonce)
            wc.update(str(term).encode())
            wct, wtag = wc.encrypt_and_digest(k)
            wraps.append({"term": list(term), "n": wnonce.hex(),
                          "ct": wct.hex(), "tag": wtag.hex()})
        return json.dumps({"v": 1, "dom": self.pub, "n": nonce.hex(),
                           "ct": ct.hex(), "tag": tag.hex(), "wraps": wraps})

    def decrypt(self, sk: dict[str, bytes], ciphertext: str) -> bytes:
        box = json.loads(ciphertext)
        if box["dom"] != self.pub:
            raise PermissionError("CPABE: ciphertext from another authority domain")
        for w in box["wraps"]:
            term = list(w["term"])
            if not all(a in sk for a in term):
                continue
            kek = _derive(*[sk[a] for a in term])
            try:
                wc = AES.new(kek, AES.MODE_GCM, nonce=bytes.fromhex(w["n"]))
                wc.update(str(tuple(term)).encode())
                k = wc.decrypt_and_verify(bytes.fromhex(w["ct"]),
                                          bytes.fromhex(w["tag"]))
            except ValueError:
                raise PermissionError("CPABE: wrapped key failed verification")
            c = AES.new(k, AES.MODE_GCM, nonce=bytes.fromhex(box["n"]))
            return c.decrypt_and_verify(bytes.fromhex(box["ct"]),
                                        bytes.fromhex(box["tag"]))
        raise PermissionError(
            f"CPABE: attributes {sorted(sk)} do not satisfy policy")
