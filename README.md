# SCRAP

**Steel Cost-optimal Recycling And Production pathways**

Model, input data and results for

> Otti, M. and Zwickl-Bernhard, S. (2027). *Modeling the Impact of Scrap Availability on Low-Emission Steel Production in Europe*. Resources, Conservation & Recycling 239, 109252. https://doi.org/10.1016/j.resconrec.2026.109252

SCRAP is a mixed-integer linear optimization model of the EU crude steel fleet. For 123 production units in 18 countries it decides, from 2025 to 2050, which furnace each unit runs (BF-BOF, NG-DRI, H2-DRI or EAF), when it is relined or converted, and how much scrap, iron ore and pig iron it charges. The objective is the net present value of total system cost. Domestic scrap availability is exogenous and split into a high-quality (HQ) and a low-quality (LQ) grade. The scrap rate of every unit is a decision variable, limited by the scrap supply and by the quality its products require. The complete formulation is given in Appendix A of the paper.

## Contents

| File | Purpose |
|---|---|
| `plots.ipynb` | Reproduces Table 1 and Figures 1–9 of the paper from `results/` |
| `main.py` | Runs the model for the cases reported in the paper |
| `model.py` | The optimization model (Pyomo) |
| `scenarios.py` | Definition of the 19 runs |
| `data/data.xlsx` | All input data |
| `results/` | Results of the 19 runs, as used in the paper |
| `figures/` | Output of `plots.ipynb` |

## Reproducing the figures and tables

The results of every run are included, so the figures need no solver.

```bash
conda env create -f environment.yml
conda activate scrap
jupyter notebook plots.ipynb
```

Running all cells writes `figure_1.pdf` to `figure_9b.pdf` and `table_1.csv` to `figures/`, numbered as in the paper. The last cell prints the robustness results of Section 2.4. Figure text is typeset with LaTeX, so a LaTeX installation is required. The country borders of Figure 1 are downloaded from Eurostat GISCO on first use.

## Running the model

Solving requires [Gurobi](https://www.gurobi.com) (version 11 or later, free licences for academic use), which Pyomo calls through its command-line interface.

```bash
python main.py --list               # list the 19 runs
python main.py S03                  # reference case
python main.py --group h2price      # one group of runs
python main.py                      # all runs, one after another
```

Each run writes its results to `results/<code>/` and overwrites the included ones. The published runs took 0.5–2 h each on a workstation (6 h for `Window_1yr`), about 26 h for all 19. They were solved to a 2% MIP gap (2.5% for `Window_1yr`), which leaves room for a different solution of equal quality. A re-run therefore reproduces the published results within the gap, not digit for digit.

## Runs

Every run is the reference case with one or two parameters changed (see `scenarios.py`).

| Code | Change against the reference case | Used in |
|---|---|---|
| `S03` | Reference case | Table 1, Figures 1–7 |
| `S01`–`S09` | Scrap availability from −10% to +30% in steps of 5% | Section 3.2, Figures 4 and 5 |
| `H2_{low,high}_scrap_{base,high}` | Hydrogen price ×0.8 or ×1.2, at reference and +30% scrap availability | Appendix C.1, Figure 8 |
| `Ore_low`, `Ore_high` | Iron ore and pig iron prices −20% or +20% | Appendix C.2, Figure 9 |
| `Window_1yr`, `Window_3yr` | Investment window of one or three years instead of two | Section 2.4 |
| `HQ_low`, `HQ_high` | 10% of the scrap supply moved between the HQ and LQ grades | Section 2.4 |

## Data

`data/data.xlsx` holds every input the model reads, one sheet per topic:

| Sheet | Content |
|---|---|
| `plant` | The 123 production units with location, capacity, furnace, utilization and product grade |
| `plant_construction` | Furnaces under construction or announced |
| `furnace` | CAPEX, fixed OPEX, lifetime, technology readiness, process emissions and specific energy consumption per furnace |
| `tech` | Energy efficiency improvement per furnace |
| `energy_carrier` | Energy carrier prices by country and year |
| `emission_factor` | Emission factors by country, year and energy carrier |
| `carbon` | EU ETS carbon price |
| `material` | Scrap, iron ore and pig iron prices, scrap availability per grade, and scrap import and export limits |

The sources of all parameters are given in Section 2.3 of the paper. The production unit data are derived from the Global Iron and Steel Tracker of [Global Energy Monitor](https://globalenergymonitor.org/projects/global-iron-and-steel-tracker/) (March 2025 release), licensed under CC BY 4.0.

## License

The code is released under the MIT License (see `LICENSE`). The input data and the results are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the licence of the paper. The country borders downloaded by `plots.ipynb` are © EuroGeographics for the administrative boundaries and are not redistributed here.

## Citation

If you use the model or the data, please cite the paper (see `CITATION.cff`).
