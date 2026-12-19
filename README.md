# On the Integrality Gap in Network Caching

Code and data for the numerical experiments in *On the Integrality Gap in Network Caching*.

## Quick start

Use Python 3.11 or 3.12. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py
python reproduce.py
```

The first script solves a small pair-access instance. It reports the capped relaxation value U, the configuration LP value C and the integer placement value I. The absolute C-gap is U − C and the absolute P-gap is C − I.

The second script uses the supplied data to generate 12 PDF figures and a CSV table in `output/`. The table gives mean relative C-gaps in percent. This step uses saved observations and summaries, so it runs without repeating the full simulation sweeps.

## Individual experiments

Each command runs one instance. The larger optimization problems can take several minutes. Use `python run.py --help` for parameters.

```sh
python run.py catalog --network femto --K 16 --seed 1
python run.py catalog --network routed --phase heat --alpha 0.5 --rho 0.0625
python run.py catalog --network abilene_destination
python run.py routing --probability 0.5 --seed 0 --demand-id 0
python run.py repair --seed 30028
python run.py triangle --alpha 0.56 --K 32
python run.py partition --N 8 --seed 9100000
python run.py partition --condition strength_03 --seed 160000
```

- `zero_gap/` contains the model generators, SciPy/HiGHS solvers, analytical calculations and plots.
- `data/catalogs.csv` records per-catalog objectives. Empty integer columns indicate runs that only require U and C. The relative-gap plots use shortest-path Abilene (`abilene_destination`). The absolute P-gap comparison uses its access-plus-routing variant (`abilene`).
- `data/` also contains network templates, routing-template means, the single-correction repair cohort, triangle summaries and partition measurements. All demands are synthetic. The historical Abilene topology comes from the [Internet Topology Zoo](https://github.com/sk2/topologyzoo/blob/master/sources/Abilene.graphml).
- The repair curve averages over the 124 single-correction catalogs from 4,000 trials. The example seed belongs to that cohort.

The release includes the inputs and summaries used by the plotting scripts. Solver versions and time limits can affect individual runs.
