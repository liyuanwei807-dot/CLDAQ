# draw.io sources (paper figures)

| File | PNG | Content |
|------|-----|---------|
| `fig1_framework.drawio` | `../fig_framework.png` | Fig. 1 framework |
| `fig2_bit_allocation.drawio` | `../fig_bit_allocation.png` | Fig. 2 stage-wise bits |
| `fig3_accuracy_bit.drawio` | `../fig_accuracy_bit.png` | Fig. 3 accuracy–bit trade-off |

Open with [diagrams.net](https://app.diagrams.net/) or draw.io Desktop.

## Export PNG (CLI example)

```bash
# Adjust DRAWIO to your local draw.io binary
DRAWIO="drawio"
FIG_DIR="outputs/figures"
$DRAWIO -x -f png -o "$FIG_DIR/fig_framework.png" --scale 2 --border 24 \
  "$FIG_DIR/drawio/fig1_framework.drawio"
$DRAWIO -x -f png -o "$FIG_DIR/fig_bit_allocation.png" --scale 2 --border 20 \
  "$FIG_DIR/drawio/fig2_bit_allocation.drawio"
$DRAWIO -x -f png -o "$FIG_DIR/fig_accuracy_bit.png" --scale 2 --border 20 \
  "$FIG_DIR/drawio/fig3_accuracy_bit.drawio"
```
