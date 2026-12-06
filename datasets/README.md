# HCRL Car-Hacking Dataset Placement & Ingestion Guide

## Official Dataset Source
- **Dataset:** Car-Hacking Dataset (HCRL — Hacking and Countermeasure Research Lab, Korea University)
- **URL:** https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset
- **Reference:** Seo, E., Song, H. M., & Kim, H. K. (2018). *GIDS: GAN based Intrusion Detection System for In-Vehicle Network*, PST 2018.

## Expected Raw Files in `datasets/raw/`
Place the unmodified downloaded files into `datasets/raw/`:

1. `DoS_dataset.csv` — Denial of Service attack (injected `0x000` high-priority frames)
2. `Fuzzy_dataset.csv` — Fuzzy attack (randomized CAN IDs and payloads)
3. `gear_dataset.csv` — Gear spoofing attack (injected drive-gear CAN ID `0x43f`)
4. `RPM_dataset.csv` — RPM spoofing attack (injected RPM gauge CAN ID `0x316`)
5. `normal_run_data.txt` (or `Attack_free_dataset.csv`) — Normal attack-free driving traffic

## Known Format Characteristics
- **Attack CSVs** typically have **no header** and **variable column counts** when `DLC < 8`:
  `Timestamp, CAN_ID, DLC, DATA[0], ..., DATA[DLC-1], Flag` (`R` = regular, `T` = injected attack)
- **`normal_run_data.txt`** uses space-delimited key-value lines:
  `Timestamp: <float>  ID: <hex>  <flags>  DLC: <int>  <b0> <b1> ...`
- Original files in `datasets/raw/` are **never modified** by EV-CAN Sentinel.
- Run the Phase 1 dataset inspector before preprocessing:
  ```bash
  python3 -m src.data.inspector --raw-dir datasets/raw --output reports/phase1_dataset_inspection.json
  ```
