from __future__ import annotations

import json
import sys

from cai.mediator import Board, GateParams, decide, keyed_noise, qb_release
from cai.seeds import key_fingerprint, secret_key


def release(req: dict, secret: bytes | None) -> dict:
    if req.get("op") == "ping":
        return {"ok": True, "key_fingerprint": key_fingerprint(secret) if secret is not None else None}
    private = GateParams.private(req["mu"], 1, 1, req["beta"])
    params = {"dp": private, "noiseless": GateParams(0.0, private.tau), "plurality": GateParams(0.0, 0.0)}[req["op"]]
    noise = keyed_noise(req["seed"], req["item"], req["round"], params.sigma, secret)
    rel, trace = qb_release(req["key_sets"], params, 1, req["round"], noise)
    board = Board((rel,))
    return {"sigma": params.sigma, "tau": params.tau, "counts": trace.counts, "noisy": trace.noisy,
            "posted": [list(kc) for kc in rel.posted], "decision": decide(board), "board": board.render()}


def serve(noise: str) -> None:
    secret = secret_key() if noise == "secret" else None
    for line in sys.stdin:
        print(json.dumps(release(json.loads(line), secret)), flush=True)
