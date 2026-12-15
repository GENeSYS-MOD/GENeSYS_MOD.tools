# GENeSYSMOD parity suite

Compares the models that two versions of [GENeSYSMOD.jl](https://github.com/GENeSYS-MOD/GENeSYS_MOD.jl)
build, and reports exactly what changed. It covers the investment model, the classic dispatch
(`OneNodeSimple`, `OneNodeStorage`, `TwoNodes`) and the power sector dispatch
(`PowerSectorDispatch`), over about 240 option combinations.

It is a tool for checking our own changes, kept outside the package on purpose:

- **Refactoring, performance work, clean-up**: every model must be identical. Run with
  `--strict`.
- **Feature or bug fix**: the model changes by design. Read the report: only the constraint
  and variable families you meant to change should appear. A fix to SI3b that also changes
  E2 has a side effect.

Nothing it generates is committed: fixtures and reference digests are made from the base
commit on demand and cached per base commit.

## Usage

The examples assume that GENeSYS_MOD.tools and GENeSYSMOD.jl are cloned side by side; give
`--repo` the path of your GENeSYSMOD.jl checkout otherwise. Run the commands in this folder.

```sh
# the working tree of a checkout against main; differences are reported
julia compare.jl --repo=../../GENeSYSMOD.jl --base=main

# a refactor commit against its parent: everything must be identical
julia compare.jl --repo=../../GENeSYSMOD.jl --base=HEAD~1 --head=HEAD --strict

# a quick look (5 cases), or a subset, with row-level diffs of the first 3 differing cases
julia compare.jl --repo=../../GENeSYSMOD.jl --base=main --tier=1
julia compare.jl --repo=../../GENeSYSMOD.jl --base=main --filter='^disp_' --detail=3

# the full matrix with the coverage gate, and the solve tier with CPLEX
julia compare.jl --repo=../../GENeSYSMOD.jl --base=main --enforce-coverage --solve=cplex
```

| Option | Meaning |
|---|---|
| `--repo` | a GENeSYSMOD.jl checkout (git) |
| `--base` | the git ref to compare against |
| `--head` | a git ref; without it, the working tree of `--repo`, uncommitted changes included |
| `--strict` | exit status 1 if any model differs |
| `--detail[=n]` | full dumps and a row-level diff of the first n differing cases (default 5) |
| `--tier=1`, `--filter=<regex>` | a subset of the cases (`--tier=1` is 5 cases, a few minutes) |
| `--enforce-coverage` | fail unless the cases together generate every constraint family in `src/` |
| `--reduce` | compare the LPs rather than the models as built: on both sides, drop the columns fixed at 0, the columns with no nonzero coefficient, and the rows left empty that hold at 0. Use it for a change that stops creating such columns (for example declaring variables only where they can be non-zero). Its references are cached apart (`reference-reduced`) |
| `--shuffle=<seed>` | build in a random order (order independence) |
| `--solve=cplex\|highs`, `--heavy` | also the solve tier; `--heavy` adds the full-year classic dispatch |
| `--packages=A,B` | extra packages in both environments |
| `--cache=<dir>` | default `$GENESYSMOD_PARITY_CACHE`, else `~/.genesysmod-parity` |

GENeSYSMOD loads PythonCall. The suite never calls Python, so `compare.jl` sets
`JULIA_CONDAPKG_BACKEND=Null` unless it is set already; then `JULIA_PYTHONCALL_EXE` must name
an existing Python executable.

Timing on a laptop: the full matrix builds in about 65 minutes per side. The base side is
built once per base commit; later comparisons against the same base build only the head.

## How a comparison works

1. The base commit is exported to the cache through a temporary git index (the repository's
   own index and working tree are not touched) and gets its own Julia environment.
2. With the base code: the fixtures, once per base commit, and the reference digest of every
   selected case that has none yet.
3. With the head code, in an environment with the base's package versions: every selected
   case is built and compared with its digest (`runparity.jl check`).
4. A case that the base cannot build but the head can (a new capability, such as a new input
   format) is reported as `NEW`. Its model is checked by its `same_as` assertion.

Each case builds a model, without solving it, and reduces it to a canonical fingerprint
(`fingerprint.jl`):

- for every named constraint: sense, right-hand side and coefficients (sorted, zeros dropped);
- for every variable: bounds and fixed value;
- the objective;
- the `considered_duals` returned by `genesysmod_equ`.

Rows and columns are matched by name, never by position. The digest of a case holds one
SHA-256 and a row count per constraint family and per variable family. Two builds are
identical only if their digests are equal, so the check is exact. A build that throws is
recorded as its error, and the head must throw the same error.

Inputs never come from a solver run on the side being checked:

- The fixtures hold the reduced time series of three time configurations (T1 = test, T2 =
  about 36 slices, T3 = `nthhour=122` as in production), made with the base code. The
  investment cases load them with `load_reduced_timeserie=1`, so Ipopt is not part of the
  comparison. They also hold one investment solution of the base, pruned to what the
  dispatch readers use, in CSV, TXT and DuckDB form, so every reader path has an input.
- D1, the augmented test data, is generated at run time from the package's test data by
  `parity_data.jl`. It sets the data that makes the data-gated constraint families appear.
  D2 is D1 plus finite system-wide emission limits, an RE production target and a minimum
  new capacity (E9, E10, RE1–RE3, NCC2). Newer test-data releases leave those at "no limit".
- The test data comes from each side's own checkout. A change to the test data therefore
  shows up as a model change.

## Matrices (`cases.jl`)

| Kind | Content |
|---|---|
| investment | one-factor-at-a-time over 16 dimensions; distinctive values for every value field; a pairwise covering array (`cases_pairwise_investment.csv`); three-way groups (peaking × base-year bounds, ramping × time, investLimit × reserve × CCS, pathway × errorcheck × infeasibility techs, capacity lock × base-year bounds × data, H2 × data × pathway) |
| classic dispatch | per dispatch type: one factor at a time (region, year, week, reader, options); inertness (investment-only options must not change the model); reader equivalence; a full year; a pairwise array (`cases_pairwise_dispatch.csv`) |
| power dispatch | full factorial of the four improvements × CO2 price; price/quantity curves; full year; reader equivalence (CSV, TXT, DuckDB) |
| CSV input | the test data written as the CSV output of the data pipeline (`write_csv_input`, with integer columns as floats, as pandas writes them) must build the same model as the workbook: investment (D0, D2, and the time-series reduction computed from the hourly series), the three classic dispatch types, the power dispatch (`csv_input_cases`) |

The dispatch pairwise array avoids the combinations that fail to build at the time it was
generated (`disp_forbidden` in `cases.jl`), so every row is a real model. One OFAT case per
error keeps those errors under check. The investment array covers the three data variants
(D0, D1, D2).

The pathway (`MinimalExample`, `Trinity`) only selects input files: the scenario data it
used to switch on in code (production limits, storage durations, trade convergence) is read
from the data, and D1 sets it.

`same_as` marks cases whose model must equal another case's model. Those checks run on both
sides.

**Coverage gate** (`coverage.jl`, `--enforce-coverage`): the cases together must generate
every constraint family whose name literal appears in `src/`, and use every declared variable
family. The only exceptions are the reasoned allow-list in `runparity.jl`.

## When the model gains an option

The case lists follow the package's keyword API. A new option needs cases here: at least
one-factor-at-a-time levels in `cases.jl`, and in the pairwise arrays if it interacts with
others. Otherwise the coverage gate fails on the new constraint families, or the option is
never exercised. Regenerate the pairwise lists only on purpose (`runparity.jl pairwise`): the
case names `inv_pw_*` and `disp_pw_*` depend on them.

## Single steps (`runparity.jl`)

`compare.jl` drives `runparity.jl`, which runs one side in an environment that develops one
checkout. To run a step by hand, use the environments in the cache:

```sh
PARITY_FIXTURES=<cache>/<base>/fixtures julia --project=<cache>/<base>/env runparity.jl check \
    --reference=<cache>/<base>/reference --filter='^inv_ofat_' --dumps=/tmp/B
julia --project=<cache>/<base>/env diff_tool.jl /tmp/A /tmp/B --rtol=1e-12
```

`diff_tool.jl` lists the rows only in one model, rows whose structure changed, and numeric
differences. With `--rtol`, differences within that relative tolerance are listed separately:
they come from reordered arithmetic and must be accepted explicitly in the PR description.

## Solve tier (`solvetier.jl`)

Fifteen representative cases (investment, the three classic dispatches, the power dispatch)
are also solved. The termination status and the objective (relative tolerance 1e-6) must
match the base's. The full-year classic dispatch is included only with `--heavy`: it took
CPLEX 31 min and up to 77 GB of committed memory on a 32 GB laptop. Run it alone.

- Use CPLEX locally for speed (`--solve=cplex` adds CPLEX.jl to both environments).
- One reference serves both solvers, because an LP's optimal objective does not depend on
  the solver. On the test model CPLEX and HiGHS agree to about 1e-11.
- A case that is not OPTIMAL at the base has no objective to compare. It is solved only with
  the solver that wrote its reference, unless `--all` is given. Proving infeasibility can take
  HiGHS hours where CPLEX needs seconds. Both solvers stop at a one-hour limit per case.

## Known behaviour of the package

The suite reproduces the base exactly, bugs included. These are marked in the cases or in
the allow-list, and are fixed in separate PRs:

- **TXT raw results** keep only values above 0, so negative emissions and net trade read back
  as 0. The dispatch read from TXT can differ from the one read from CSV. With the current
  fixture it differs for OneNodeStorage (`known` on `disp_OneNodeStorage_reader_TXT`).
- **`read_emissions(…, region_full, ::TXTandCSV)`** calls `read_investments`, so OneNodeStorage
  and TwoNodes fail with a `MethodError` when reading TXTandCSV.
- **OneNodeStorage with `switch_intertemporal = 1`** fails with "reducing over an empty
  collection".
- **`switch_infeasibility_tech == 1`** in the classic dispatch compares a type with 1 and never
  holds, so the slack technologies are not freed.
- **Families no data can reach**: TAC3, NCC3/NCC4 (limits hard-coded in dataload), SV2/SI3b
  (discount rates and depreciation method hard-coded in settings), and the broken employment
  path (Jobs1). They are allow-listed in `runparity.jl`.
- **A family the test data cannot reach**: `Fix_TradeConnection_` in OneNodeSimple. It needs a
  trade route from a region to itself. It is allow-listed too.

## Self-tests

`julia --project=<env> selftest.jl`: the fingerprint ignores creation order, zero
coefficients and the sign of zero, and catches a changed coefficient (one ulp), a dropped
row, a changed bound, a fix, a changed objective and changed extras. The pairwise covering
arrays cover every pair.
