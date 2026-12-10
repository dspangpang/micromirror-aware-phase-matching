# §4.2.1 · Digital phase assignment, Figure 5

```bash
python experiments/section_4_2_1/figure5.py --output build/figure5
```

For five orientations and 35 native mirror addresses, generate four 8-bit digital phase steps for the two assignment rules. The script writes 175 rows to `samples.csv` and verifies them against the paper's digital sample table. This calculation runs on the CPU.
