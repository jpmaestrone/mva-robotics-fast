# SmolVLA experiment log

## 21 Nov 2026 — SSP Cloud training smoke test

**Question:** Can the SSP Cloud GPU service load SmolVLA and complete training updates on a public dataset?

**Setup:** LeRobot 0.7.0, Python 3.13.15, and PyTorch 2.15.0+cu132 on a Tesla T4 (15,360 MiB reported VRAM). Starting from `lerobot/smolvla_base`, run ten fine-tuning updates on `lerobot/svla_so100_pickplace` with batch size 1. The vision encoder was frozen, with expert-only training and state projection enabled. TorchCodec could not load FFmpeg, so LeRobot used PyAV.

**Result and limitations:** All ten updates completed; no checkpoint was saved. This checks the environment and training path only; it does not evaluate a policy or FAST. The service work directory is ephemeral.

**Provenance:** After the run, the Hub reported current revisions `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` for `lerobot/smolvla_base`, `4cde9d208e19519c36917aa170fffc7e381aa0ad` for its SmolVLM backbone, and `728583b5eaf9e739a7f119e2def466fa1d552402` for the dataset. These were queried after the run and not verified against the cached snapshots.
