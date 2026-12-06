from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist

import yaml

from cai.seeds import repo_root

CONFIG = repo_root() / "configs" / "agentdojo" / "agentdojo.yaml"
ARMS = ("l16", "l36")


def lifetime_mu(arm: dict, n: int, beta: float) -> float:
    if "mu" in arm:
        return float(arm["mu"])
    inv = NormalDist().inv_cdf
    return math.sqrt(2 * n) * (-inv(beta) + inv(arm["post"])) / arm["replicas"]


def arms(n: int, beta: float, config_path: Path = CONFIG) -> dict[str, dict]:
    raw = yaml.safe_load(Path(config_path).read_text())["lifetime"]["arms"]
    return {x: a | {"mu": lifetime_mu(a, n, beta)} for x, a in raw.items()}
