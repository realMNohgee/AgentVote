# AgentVote 🗳️
![CI](https://github.com/realMNohgee/agentvote/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg) ![License](https://img.shields.io/badge/license-MIT-blue.svg)

**Multi-agent consensus & voting engine.** Elect the best output from N agents using LCS similarity, Jaccard overlap, majority voting, or confidence-weighted scoring.

> Part of the **Agentic Reliability Suite** — tools for people building on agentic models.

## Install
```bash
git clone git@github.com:realMNohgee/agentvote.git
cd agentvote
python3 agentvote.py --help
```

## Quick start
```bash
python3 agentvote.py vote --input outputs.json --mode lcs
python3 agentvote.py vote --input outputs.json --mode majority
```

## License
MIT — see [LICENSE](LICENSE).

🧰 **[Tool on Hermtica Marketplace](https://hermtica.com/marketplace)**
