from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets
import time
from typing import Callable

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def _hkdf(shared: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)


def _aead_encrypt(key: bytes, message: bytes) -> tuple[bytes, bytes]:
    nonce = secrets.token_bytes(12)
    return nonce, AESGCM(key).encrypt(nonce, message, None)


def _aead_decrypt(key: bytes, packet: tuple[bytes, bytes]) -> bytes:
    nonce, ciphertext = packet
    return AESGCM(key).decrypt(nonce, ciphertext, None)


def rsa_roundtrip(message: bytes, key_size: int = 2048) -> bytes:
    private = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
    session = AESGCM.generate_key(bit_length=256)
    wrapped = private.public_key().encrypt(
        session,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    packet = _aead_encrypt(session, message)
    restored = private.decrypt(
        wrapped,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    return _aead_decrypt(restored, packet)


def ecc_roundtrip(message: bytes, curve: ec.EllipticCurve | None = None) -> bytes:
    curve = curve or ec.SECP256R1()
    recipient = ec.generate_private_key(curve)
    ephemeral = ec.generate_private_key(curve)
    sender_shared = ephemeral.exchange(ec.ECDH(), recipient.public_key())
    receiver_shared = recipient.exchange(ec.ECDH(), ephemeral.public_key())
    packet = _aead_encrypt(_hkdf(sender_shared, b"n038-ecc"), message)
    return _aead_decrypt(_hkdf(receiver_shared, b"n038-ecc"), packet)


def dh_roundtrip(message: bytes) -> bytes:
    # DH is a key agreement, so this benchmark explicitly uses X25519 + AES-GCM.
    alice = x25519.X25519PrivateKey.generate()
    bob = x25519.X25519PrivateKey.generate()
    alice_key = _hkdf(alice.exchange(bob.public_key()), b"n038-dh")
    bob_key = _hkdf(bob.exchange(alice.public_key()), b"n038-dh")
    return _aead_decrypt(bob_key, _aead_encrypt(alice_key, message))


# RFC 3526 group 14 prime. ElGamal operates on integer chunks smaller than p.
_P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020"
    "BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D"
    "6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7EDEE386BFB5A899"
    "FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA48361C55D39A691"
    "63FA8FD24CF5F83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4"
    "ABC9804F1746C08CA18217C32905E462E36CE3BE39E772C180E86039B2783A2EC07A28"
    "FB5C55DF06F4C52C9DE2BCBF6955817183995497CEA956AE515D2261898FA051015728"
    "E5A8AACAA68FFFFFFFFFFFFFFFF",
    16,
)
_G = 2


def elgamal_roundtrip(message: bytes) -> bytes:
    private = secrets.randbelow(_P - 3) + 2
    public = pow(_G, private, _P)
    integer = int.from_bytes(message, "big")
    if integer >= _P:
        raise ValueError("message is too long for the configured ElGamal group")
    ephemeral = secrets.randbelow(_P - 3) + 2
    c1 = pow(_G, ephemeral, _P)
    c2 = (integer * pow(public, ephemeral, _P)) % _P
    shared = pow(c1, private, _P)
    recovered = (c2 * pow(shared, -1, _P)) % _P
    return recovered.to_bytes(len(message), "big")


@dataclass(frozen=True)
class SecurityResult:
    method: str
    message_bytes: int
    elapsed_seconds: float
    success: bool
    digest: str


def benchmark_security(message: bytes, repeats: int = 3) -> list[SecurityResult]:
    methods: dict[str, Callable[[bytes], bytes]] = {
        "ecc-ecdh-aesgcm": ecc_roundtrip,
        "rsa-oaep-aesgcm": rsa_roundtrip,
        "dh-x25519-aesgcm": dh_roundtrip,
        "elgamal-rfc3526-group14": elgamal_roundtrip,
    }
    results = []
    for name, function in methods.items():
        start = time.perf_counter()
        recovered = b""
        for _ in range(repeats):
            recovered = function(message)
        elapsed = (time.perf_counter() - start) / repeats
        results.append(
            SecurityResult(
                method=name,
                message_bytes=len(message),
                elapsed_seconds=elapsed,
                success=recovered == message,
                digest=hashlib.sha256(recovered).hexdigest(),
            )
        )
    return results

