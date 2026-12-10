# §4.2.2 · Coordinate recovery, Figure 6

## Recover the published pixel from a new simulation

Generate the 22.5° condition, or reuse its condition directory from a completed supplementary §S3 sweep. The second command checks both estimates at the published camera pixel (3316, 1173) and independently repeats the automatic example selection.

```bash
python experiments/section_s3/run.py --angle 22.5 --output build/pixel-capture
python experiments/section_4_2_2/run.py --condition build/pixel-capture/conditions/angle_22p5_period_0p9072 --output build/figure6-fresh
```

Read `build/figure6-fresh/published_pixel_comparison.json` for the phases, ground truth, lookup estimate and four-neighbour estimate at camera pixel (3316, 1173). The file also reports the differences against the [published values](../../source-data/figure6_pixel.json). When automatic selection matches the published pixel, `imaged_pixel.json` contains the measured phase pair, cell vertices and interpolation data. [Phase grouping](../../code/decode/groups.py) · [Cell search](../../code/decode/search.py)
