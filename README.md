# Cooperative revenue sharing

Dividing the surplus of a supply-chain consortium among its partners, using cooperative game theory.

**This game is simulated.** No real dataset exists for it. Every price, capacity, unit cost,
demand and overhead is an **assumption** chosen for illustration. The results describe the model,
not any real consortium. No data was downloaded.

## Problem

Four firms can coordinate: two producers (a manufacturer and a supplier with cheaper capacity but
higher unit cost) and two retailers (a distributor and a retailer). Any coalition that contains
both a producer and a retailer can earn a margin. Which split of the joint profit is fair, and
which splits are *stable*, meaning no subgroup could earn more by leaving?

## Simulation design

- **Partners.** Producers have a `capacity` and a `unit_cost`. Retailers have a `demand`.
- **Market.** A common `price` per unit, and a coordination `overhead` per extra member.
- **Characteristic function v(S).** For each coalition S:
  - Only producers and retailers in S trade, so a coalition without both sides earns 0.
  - Production is dispatched cheapest unit first, up to total retailer demand in S.
  - Only units with positive margin (`price − unit_cost`) are kept.
  - The coalition pays `overhead × (|S| − 1)`, floored at 0.
- **Scenarios.**
  - `default_game`: Fabricante (cap 40, cost 2.0), Fornecedor (cap 30, cost 3.5),
    Distribuidora (demand 25), Varejista (demand 45), price 10, overhead 3. Grand value v(N) = 506.
  - `retail_heavy_game`: same, but Distribuidora demand 50 and Varejista demand 30. Used as a
    contrast case.
- **Monte Carlo.** 300 random consortia (2 producers, 2 retailers) drawn from assumed ranges:
  capacity U(20, 60), unit cost U(1, 8), demand U(20, 60), price U(8, 12), overhead U(0, 8).

## Assumptions

- All economic parameters are assumptions. Results depend on them and are not calibrated.
- Demand is inelastic and every unit is sold at the common price.
- The overhead model (linear in coalition size) is a simplification of real coordination costs.
- Base-case demands were chosen after the retail-heavy version showed an empty core. The retail-heavy
  case is kept as a deliberate contrast, so both are reported.

## Method

- **Shapley value.** Exact formula over all coalition orderings. Efficiency (sum = v(N)) is tested.
- **Core.** Feasibility via LP. The least-core LP minimises ε such that x(S) ≥ v(S) − ε for every
  proper coalition and x(N) = v(N). The core is nonempty iff ε ≤ 0. Per-player core bounds are
  found by LP.
- **Nucleolus.** Sequential LP that lexicographically minimises the sorted dissatisfactions
  v(S) − x(S). Its maximum dissatisfaction equals the least-core ε (tested).
- **Stability check.** Whether an allocation lies in the core, i.e. no coalition has an excess > 0.

## Results

Base game (`default_game`):

| Partner        | Shapley | Nucleolus | Core min | Core max |
|----------------|--------:|----------:|---------:|---------:|
| Fabricante     | 164.00  | 175.75    | 37.50    | 314.00   |
| Fornecedor     | 95.25   | 94.50     | 0.00     | 189.00   |
| Distribuidora  | 85.25   | 79.75     | 0.00     | 159.50   |
| Varejista      | 161.50  | 156.00    | 3.00     | 309.00   |

- Least-core ε = −14.75, so the core is nonempty with slack. Shapley and nucleolus are both in the core.
- **Overhead sweep (0–10).** The core stays nonempty throughout (ε from −16.25 to −11.25) and Shapley stays
  in the core. Each unit of overhead lowers every partner's Shapley share by 0.75 (Fabricante 166.25 → 158.75).
- **Fornecedor cost sweep (1.5–9.5).** Shapley stays in the core up to c = 4.5 and leaves it at c = 5.0.
  Fornecedor's Shapley share falls from 127.3 to 5.3 while Fabricante's rises from 157.8 to 189.0.
  The core becomes empty at c = 9.5 (ε = +0.25).

Retail-heavy contrast (`retail_heavy_game`): ε = +1.5, so the core is **empty**. Neither Shapley nor
nucleolus is in the core (Shapley: 170.67 / 100.67 / 148.17 / 86.50).

Monte Carlo (300 random consortia, seed 2026):

- Core nonempty in **52.3%** of games.
- Shapley in the core in **15.7%** of games overall, and in **29.9%** of games with a nonempty core.

### Figures

![Base allocations](reports/figures/base_allocations.png)

![Overhead sweep](reports/figures/overhead_sweep.png)

![Cost sweep](reports/figures/cost_sweep.png)

![Epsilon grid](reports/figures/epsilon_grid.png)

![Monte Carlo](reports/figures/monte_carlo.png)

## Limitations

- The game is simulated, and every parameter is an assumption. Results are illustrative, not empirical.
- Characteristic functions are built from one stylised trading rule. Real supply chains have contracts,
  lead times, and asymmetric information that this model ignores.
- Only four partners in the base case, and two producers and two retailers in the Monte Carlo. Larger
  consortia are exponentially costlier for exact Shapley and nucleolus.
- The nucleolus takes about 1.3 s per four-player game, so the Monte Carlo study omits it.
- The API accepts any characteristic function up to a size limit and does not validate economic
  meaning; it validates structure only.

## Layout

```
src/cooperative_revenue_sharing/   game model, solutions, simulation helpers, FastAPI app
notebooks/01_analysis.py           analysis (jupytext percent format); .ipynb is executed in place
reports/figures/                   figures produced by the notebook
tests/                             offline pytest suite
data/                              no data (see data/README.md)
```

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,notebook]"

# tests (offline)
.venv/bin/pytest

# notebook: regenerate .ipynb from the .py source and execute it in place
.venv/bin/jupytext --to ipynb notebooks/01_analysis.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb

# API
.venv/bin/uvicorn cooperative_revenue_sharing.api:app --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/shapley -H 'content-type: application/json' -d \
  '{"players":["a","b"],"characteristic_function":[{"coalition":["a"],"value":0},{"coalition":["b"],"value":0},{"coalition":["a","b"],"value":10}]}'
```

`POST /shapley` requires a value for every nonempty coalition. Malformed input returns 422.
