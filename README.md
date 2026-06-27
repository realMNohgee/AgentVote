# AgentVote 🗳️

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
