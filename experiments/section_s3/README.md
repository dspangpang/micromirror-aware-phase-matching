# Supplementary §S3 · Within-cell localization, Figure S2

```bash
python experiments/section_s3/run.py --plan --output build/s3
python experiments/section_s3/run.py --output build/s3
```

The first command lists the 11 angles at a single 0.9072 mm period. The second generates the centre-assigned sequences, renders the plane at 128 samples per pixel, derives geometric truth, and compares four-neighbour and lookup coordinates on the shared valid camera pixels. Equal errors within 1e−9 native units are counted as ties. The output includes per-condition products, camera captures, win/tie counts and lookup-entry spans. Retaining full camera captures requires additional disk space. Use `--angle 22.5` for the condition used in [§4.2.2](../section_4_2_2/README.md).

To recalculate the tables from completed conditions, pass `--results build/s3/conditions` to `count.py`. The recount verifies the product hashes.

```bash
python experiments/section_s3/count.py --results build/s3/conditions --output build/s3-counts
```
