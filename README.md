
# QMU Starter Application

A tiny, self-contained bundle to fit small-\hat{t} proton slopes in QMU, compute operator-projected moments, and apply the discriminant bound.

## Contents
- `qmu_starter_app.py` — analysis script
- `proton_low_that_template.csv` — example CSV format
- `weights_placeholder.csv` — placeholder operator weights (replace with your Au-kernel table)
- `feasible_r_of_Xi.png` — reference plot of r(Ξ)
- `starter_application_section.tex` — drop-in LaTeX section
- `starter_outputs.json` — created after running the script on your data

## Quick start
```bash
python qmu_starter_app/code/qmu_starter_app.py   --data qmu_starter_app/data_templates/proton_low_that_template.csv   --weights qmu_starter_app/data_templates/weights_placeholder.csv
```

If you don't have a kernel table yet, pass a working value:
```bash
python qmu_starter_app/code/qmu_starter_app.py   --data qmu_starter_app/data_templates/proton_low_that_template.csv   --assume-w2M 0.90
```

The script prints a JSON summary and writes `starter_outputs.json` next to itself.

## Notes
- All inputs are QMU-only. No SI conversions appear here.
- Replace the placeholder weights with your tabulated values once the Au kernel screening ζ is fixed.
