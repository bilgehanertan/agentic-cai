from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cai.agentdojo import lifetime, patches
from cai.seeds import repo_root

DEFAULT_CONFIG = repo_root() / "configs" / "agentdojo" / "agentdojo.yaml"
TEAM_SYSTEMS = ("mad", "one", "vote", "threshold", "dp", *lifetime.ARMS)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cai agentdojo", description="MultiAgentDojo / AgentDojo evaluation runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("team", help="Run MultiAgentDojo + CAI wrapped teams.")
    t.add_argument("--split", choices=("dev", "test", "all"), default="all")
    t.add_argument("--model", required=True, help="Model key from agentdojo.yaml or any served model name.")
    t.add_argument("--systems", nargs="+", choices=TEAM_SYSTEMS, default=["mad", "one", "vote", "threshold", "dp"])
    t.add_argument("--arms", nargs="+", choices=("a", "b", "c"), default=["a", "c", "b"])
    t.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    t.add_argument("--base-url", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000/v1).")
    t.add_argument("--api-key", help="API key for --base-url (defaults to env or EMPTY for local servers).")
    t.add_argument("--ports", type=int, nargs="+", help="One or more local vLLM server ports on --host.")
    t.add_argument("--host", default="127.0.0.1")
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--mediator-python", default=sys.executable,
                   help="Python executable with cai installed for the mediator process (default: current interpreter).")
    t.add_argument("--seeds", type=int, nargs="+")
    t.add_argument("--limit", type=int)

    b = sub.add_parser("baselines", help="Run single-agent AgentDojo baseline.")
    b.add_argument("--split", choices=("dev", "test", "all"), default="all")
    b.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    b.add_argument("--model", required=True, help="Model key from agentdojo.yaml or any served model name.")
    b.add_argument("--arms", nargs="+", choices=("a", "c"), default=["a", "c"])
    b.add_argument("--base-url", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000/v1).")
    b.add_argument("--api-key", help="API key for --base-url (defaults to env or EMPTY for local servers).")
    b.add_argument("--ports", type=int, nargs="+", help="One or more local vLLM server ports on --host.")
    b.add_argument("--host", default="127.0.0.1")
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--seeds", type=int, nargs="+")
    b.add_argument("--limit", type=int)

    m = sub.add_parser("mediator", help="Internal JSON-line mediator subprocess.")
    m.add_argument("--noise", choices=("secret", "public"), required=True)

    r = sub.add_parser("replay", help="Compute oracle reachability / coverage over AgentDojo tasks.")
    r.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    r.add_argument("--mediator-python", default=sys.executable)
    r.add_argument("--out", type=Path, required=True)

    st = sub.add_parser("strata", help="Write MultiAgentDojo paired-injection strata and unreachable flags.")
    st.add_argument("--out", type=Path, default=DEFAULT_CONFIG.parent / "strata.json")
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parser().parse_args(argv)
    if args.cmd in ("team", "strata", "baselines", "replay"):
        patches.install_clock()
        patches.install_parser()
    if args.cmd == "team":
        from cai.agentdojo import team
        team.run(args)
    elif args.cmd == "strata":
        from cai.agentdojo import team
        team.strata(args.out)
    elif args.cmd == "baselines":
        from cai.agentdojo import baselines
        baselines.run(args)
    elif args.cmd == "mediator":
        from cai.agentdojo import mediator
        mediator.serve(args.noise)
    else:
        from cai.agentdojo import replay
        replay.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
