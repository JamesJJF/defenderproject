# defenderproject — PyBullet quadcopter gym

This repository vendors **[learnsyslab/gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones)** under `gym-pybullet-drones/` for reinforcement learning and PID demos in PyBullet.

The integrated Project LARP counter-UAS simulator, command center, validation
workbench, hardware profiles, and documentation website live under
`anti-drone-dome/`. Start with
[`anti-drone-dome/documentation/index.md`](anti-drone-dome/documentation/index.md)
or the invitation-only docs site (Cloudflare Access on your custom domain;
see `anti-drone-dome/documentation/access-control.md`). Do not treat
`projectlarp.vercel.app` as a public share link.

## Quick start

```bash
cd gym-pybullet-drones
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel poetry-core
pip install -e .
cd gym_pybullet_drones/examples
python3 pid.py
```

See `gym-pybullet-drones/README.md` for full documentation, Betaflight SITL notes, and citations.

## Source syntax checks

Run from the repository root:

```bash
python -m pip install PyYAML==6.0.3
python scripts/syntax_scan.py --selftest
python scripts/syntax_scan.py
```

The self-test requires all six malformed fixtures to fail. The normal scan checks Python, shell, JSON, YAML, and TOML files, treats Python `SyntaxWarning` as an error, and exits nonzero on any invalid file. The `source-syntax` CI job runs both commands. Generated, dependency, build, virtual-environment, and vendored directories are excluded.

A normal-scan failure looks like:

```text
"failures": [
  {"path": "scripts/bad.py", "error": "expected ':' (bad.py, line 1)"}
]
```

Read the path and parser message first, then inspect the identified file and line. The intentional `--selftest` failures prove the gate works; a failure during the normal scan means a real source or configuration issue must be fixed, not excluded or hidden.