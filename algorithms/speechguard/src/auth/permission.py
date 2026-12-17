from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

import numpy as np

from src.acoustic.warping import SegmentParams
from src.auth.cp_abe import CPABE


def _b64(v: bytes) -> str:
    return base64.b64encode(v).decode()


def _ub64(s: str) -> bytes:
    return base64.b64decode(s)


def seg_to_dict(seg: SegmentParams) -> dict:
    return {"frame_start": int(seg.frame_start), "frame_end": int(seg.frame_end),
            "alpha": _b64(seg.alpha.astype(np.float64).tobytes()),
            "beta": _b64(seg.beta.astype(np.float64).tobytes()),
            "n": int(seg.n), "dist": float(seg.dist)}


def seg_from_dict(d: dict) -> SegmentParams:
    n = d["n"]
    return SegmentParams(
        d["frame_start"], d["frame_end"],
        np.frombuffer(_ub64(d["alpha"]), dtype=np.float64).copy().reshape(n),
        np.frombuffer(_ub64(d["beta"]), dtype=np.float64).copy().reshape(n),
        d["dist"])


@dataclass
class AssetPackage:
    voice: bool = False
    archive: list[SegmentParams] = field(default_factory=list)
    content_keys: list[bytes] = field(default_factory=list)

    def to_bytes(self) -> bytes:
        return json.dumps({
            "voice": self.voice,
            "archive": [seg_to_dict(s) for s in self.archive],
            "keys": [_b64(k) for k in self.content_keys],
        }, ensure_ascii=False).encode()

    @classmethod
    def from_bytes(cls, b: bytes) -> "AssetPackage":
        d = json.loads(b)
        return cls(voice=d["voice"],
                   archive=[seg_from_dict(s) for s in d["archive"]],
                   content_keys=[_ub64(k) for k in d["keys"]])


@dataclass
class PermissionGroup:
    name: str
    attributes: set[str]
    policy_term: list[str]
    sees: tuple[bool, bool]


def typical_groups() -> list[PermissionGroup]:
    return [
        PermissionGroup("admin", {"role_admin"}, ["role_admin"], (True, True)),
        PermissionGroup("collab", {"role_collab"}, ["role_collab"], (True, False)),
        PermissionGroup("public", set(), [], (False, False)),
    ]


class PermissionVault:

    def __init__(self, abe: CPABE):
        self.abe = abe
        self.archive: list[SegmentParams] = []
        self.keys: list[bytes] = []
        self.ciphertexts: dict[str, str] = {}

    def register(self, archive: list[SegmentParams], keys: list[bytes]) -> None:
        self.archive, self.keys = archive, keys

    def grant(self, groups: list[PermissionGroup]) -> dict[str, dict[str, bytes]]:
        sks: dict[str, dict[str, bytes]] = {}
        for g in groups:
            voice = g.sees[0]
            if not (voice or g.sees[1]):
                continue
            pkg = AssetPackage(voice=voice,
                               archive=self.archive if voice else [],
                               content_keys=list(self.keys) if g.sees[1] else [])
            self.ciphertexts[g.name] = self.abe.encrypt([g.policy_term], pkg.to_bytes())
            sks[g.name] = self.abe.keygen(g.attributes)
        return sks

    def to_json(self) -> str:
        return json.dumps({"dom": self.abe.pub, "ct": self.ciphertexts})

    @classmethod
    def from_json(cls, s: str, abe: CPABE) -> "PermissionVault":
        d = json.loads(s)
        v = cls(abe)
        v.ciphertexts = d["ct"]
        return v

    def open(self, sk: dict[str, bytes], group: str) -> AssetPackage:
        return AssetPackage.from_bytes(self.abe.decrypt(sk, self.ciphertexts[group]))
