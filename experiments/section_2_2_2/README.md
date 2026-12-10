# §2.2.2 · Paired relief reconstructions underlying Figure 4

Run the [six-object reconstruction](../section_4_3_2/README.md) with the measured ZIP. For the ring (`ComplexObject`), face (`head`) and sunflower (`sun`), `build/measured/clouds/<scene>/` contains both camera-indexed XYZ point clouds in metres and their common validity mask.

`build/measured/relief-regions.csv` gives the jointly valid pixel count inside each [detail region](detail_regions.json). Bounds use the original camera coordinates, with exclusive right and bottom edges. To repeat the count from existing reconstructions, run the command below.

```bash
python experiments/section_2_2_2/regions.py --clouds build/measured/clouds --output build/region-counts.csv
```
