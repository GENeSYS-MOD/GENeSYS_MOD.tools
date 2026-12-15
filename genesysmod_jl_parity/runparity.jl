# Parity runner: one side of a comparison, in an environment that develops one GENeSYSMOD.jl
# checkout. compare.jl drives both sides; run this directly only for single steps.
#
#   julia --project=<env> runparity.jl fixtures            # freeze inputs (with the base code)
#   julia --project=<env> runparity.jl pairwise [--only=investment|dispatch]   # regenerate the pairwise case CSVs (on purpose only)
#   julia --project=<env> runparity.jl reference [opts]    # write digests (with the base code)
#   julia --project=<env> runparity.jl check [opts]        # compare against the digests
#   julia --project=<env> runparity.jl coverage-merge <tally files...>   # gate over shards
#   julia --project=<env> runparity.jl solve-check --solver=cplex        # solve tier (solvetier.jl)
#
# The fixtures folder is $PARITY_FIXTURES (default: fixtures/ next to this file).
#
# Options: --tier=1|2 (default 2, all cases), --filter=<regex on case names>,
#          --shard=i/n (one of n shards; cases linked by same_as stay in one shard),
#          --dumps=<dir> (write full canonical dumps, for diff_tool.jl),
#          --reference=<dir> (default reference/ next to this file),
#          --missing-only (reference: only the cases without a digest in --reference),
#          --quiet (no build output: one line per case),
#          --enforce-coverage (fail unless every constraint/variable family is exercised),
#          --coverage-out=<file> (save the coverage tally, for coverage-merge),
#          --shuffle=<seed> (run the cases in a random order: order independence),
#          --list (print the selected case names and exit),
#          --all (solve-check: also solve cases that are not OPTIMAL at the baseline with
#          another solver than the reference's; see solvetier.jl),
#          --heavy (solve tier: include the full-year classic dispatch, ~30 min and up to 77 GB).
# `check` exits with status 1 if any case differs from its digest, if a `same_as` assertion
# fails, or (with --enforce-coverage) if coverage is incomplete.

using GENeSYSMOD
using JuMP, Ipopt, HiGHS
using Printf
using Random
using Logging

const PARITY_DIR = @__DIR__
isdefined(@__MODULE__, :ParityFingerprint) || include(joinpath(PARITY_DIR, "fingerprint.jl"))
using .ParityFingerprint
isdefined(@__MODULE__, :ParityCoverage) || include(joinpath(PARITY_DIR, "coverage.jl"))
using .ParityCoverage
isdefined(@__MODULE__, :ParityPairwise) || include(joinpath(PARITY_DIR, "pairwise.jl"))
using .ParityPairwise
isdefined(@__MODULE__, :ParityData) || include(joinpath(PARITY_DIR, "parity_data.jl"))
using .ParityData
include(joinpath(PARITY_DIR, "cases.jl"))

# constraint families that no case is expected to generate, with the reason
const COVERAGE_ALLOW = String[
    "Jobs1_TotalJobs",   # employment path is broken (undefined Emp_Params); fixed in a bug-fix PR
    # variables declared but used in no constraint (removing them changes the raw outputs: bug-fix PR)
    "AccumulatedNewStorageCapacity", "CurtailedEnergy", "RETargetMin", "VariableOperatingCost",
    "RateOfTotalActivity",       # declared with switch_intertemporal = 1, used by no constraint
    # unreachable with any data: TotalTechnologyModelPeriodActivityLowerLimit is hard-coded to 0 in
    # genesysmod_dataload.jl, the discount rates to 0.05 and DepreciationMethod to 1 in genesysmod_settings.jl
    "TAC3_TotalModelHorizonTechnologyActivityLowerLimit", "SV2_SalvageValueAtEndOfPeriod2",
    "SI3b_SalvageValueStorageAtEndOfPeriod2",
    # TotalAnnualMaxCapacityInvestment / MinCapacityInvestment are hard-coded to 999999 / 0 in genesysmod_dataload.jl
    "NCC3_TotalAnnualMaxInvestmentConstraint", "NCC4_TotalAnnualMinInvestmentConstraint",
    # OneNodeSimple keeps one region, so its trade pairs (TradeRoute[r,rr,f,y] != 0 between modelled
    # regions, genesysmod_dataload.jl) exist only with a self route r == rr, which no data has
    "Fix_TradeConnection_",
]

const FIXTURES = get(ENV, "PARITY_FIXTURES", joinpath(PARITY_DIR, "fixtures"))
const REDUCED_TS = joinpath(FIXTURES, "reduced_ts")
const INV_RESULTS = joinpath(FIXTURES, "inv_results")
const TESTDATA_INPUTS = joinpath(pkgdir(GENeSYSMOD), "test", "TestData", "Inputs")

# investment results the dispatch models read (classic readers in genesysmod_dispatch.jl,
# power dispatch read_investment_result); the fixture keeps only these, in every format
const RESULTS_READ = ["TotalCapacityAnnual", "TotalStorageCapacityAnnual", "TotalTradeCapacity",
    "AnnualEmissions", "NetTrade", "NetTradeAnnual", "Demand", "ProductionByTechnologyAnnual",
    "StorageLevelTSStart", "StorageLevelYearStart", "TotalAnnualTechnologyActivityByMode",
    "UseByTechnologyAnnual"]
# written by write_dispatch_inputs as CSV (and DB tables) whatever the raw export
const DISPATCH_INPUTS = ["AvailabilityFactor", "ResourceCosts"]

function parse_args(args)
    mode = isempty(args) ? "check" : args[1]
    opts = Dict{String,String}()
    for a in args[2:end]
        k, v = occursin('=', a) ? split(a, '='; limit=2) : (a, "true")
        opts[lstrip(k, '-')] = v
    end
    return mode, opts
end

# A fresh input folder: the test data plus the frozen reduced time series, copied under every
# pathway name (the file name carries the pathway; the content is the same frozen input). Kept
# apart from test/TestData/Inputs, where test/test.jl rewrites its own reduced time series.
function assemble_inputdir()
    dir = mktempdir()
    for f in (DATA_FILE, HOURLY_FILE)
        cp(joinpath(TESTDATA_INPUTS, f * ".xlsx"), joinpath(dir, f * ".xlsx"))
    end
    # D1: the test data patched to generate the data-gated constraint families
    make_d1!(joinpath(dir, DATA_FILE * ".xlsx"), joinpath(dir, DATA_FILE * "_D1.xlsx"))
    # D2: D1 plus the emission, RE-target and minimum-new-capacity limits
    make_d2!(joinpath(dir, DATA_FILE * "_D1.xlsx"), joinpath(dir, DATA_FILE * "_D2.xlsx"))
    # the same data as the CSV output of the data pipeline (csv_input_cases in cases.jl)
    write_csv_input(joinpath(dir, DATA_FILE * ".xlsx"), dir, CSV_SCENARIO)
    write_csv_input(joinpath(dir, HOURLY_FILE * ".xlsx"), dir, CSV_SCENARIO)
    write_csv_input(joinpath(dir, DATA_FILE * "_D2.xlsx"), dir, CSV_SCENARIO_D2)
    if isdir(REDUCED_TS)
        for f in readdir(REDUCED_TS)
            endswith(f, ".xlsx") || continue
            for p in PATHWAYS
                cp(joinpath(REDUCED_TS, f), joinpath(dir, replace(f, "_MinimalExample_" => "_$(p)_")); force=true)
            end
        end
    end
    return dir
end

# Results folders read by the dispatch cases: the full fixture, or only one raw format of it,
# so each reader path of the dispatch models is exercised.
function results_variants()
    isdir(INV_RESULTS) || return Dict{Symbol,String}()
    v = Dict{Symbol,String}(:all => INV_RESULTS)
    files = readdir(INV_RESULTS)
    for (k, keep) in [(:csv, f -> endswith(f, ".csv")), (:txt, f -> endswith(f, ".txt")),
                      (:db, f -> endswith(f, ".duckdb"))]
        dir = mktempdir()
        for f in files
            isfile(joinpath(INV_RESULTS, f)) || continue
            # the inputs written by write_dispatch_inputs (CSV whatever the export) stay in every variant
            (keep(f) || any(p -> startswith(f, p * "_"), DISPATCH_INPUTS)) && cp(joinpath(INV_RESULTS, f), joinpath(dir, f))
        end
        for d in files
            isdir(joinpath(INV_RESULTS, d)) && cp(joinpath(INV_RESULTS, d), joinpath(dir, d))
        end
        v[k] = dir
    end
    return v
end

function build_case(c::ParityCase, inputdir, results)
    resultdir = mktempdir()
    if c.kind == :investment
        model, data = genesysmod_build_model(; investment_kwargs(c, inputdir, resultdir)...)
        extras = Dict("considered_duals" => join(sort(data["ConsideredDuals"]), "\n"))
    elseif c.kind == :dispatch
        model, data = genesysmod_build_model_dispatch(; dispatch_kwargs(c, inputdir, results[c.results])...)
        extras = Dict("considered_duals" => join(sort(data["ConsideredDuals"]), "\n"))
    elseif c.kind == :power
        model, _ = GENeSYSMOD.genesysmod_build_model_power_dispatch(c.kwargs.switch_dispatch; power_kwargs(c, inputdir, results[c.results])...)
        extras = Dict{String,String}()
    else
        error("unknown case kind $(c.kind)")
    end
    return model, extras
end

function selected_cases(opts)
    tier = parse(Int, get(opts, "tier", "2"))
    rx = Regex(get(opts, "filter", ".*"))
    cases = [c for c in all_cases() if c.tier <= tier && occursin(rx, c.name)]
    if haskey(opts, "shard")
        # deal groups (a case with the cases that are same_as it) round-robin over the shards
        i, n = parse.(Int, split(opts["shard"], '/'))
        groups = String[]
        for c in cases
            g = isempty(c.same_as) ? c.name : c.same_as
            g in groups || push!(groups, g)
        end
        mine = Set(groups[i:n:end])
        cases = [c for c in cases if (isempty(c.same_as) ? c.name : c.same_as) in mine]
    end
    haskey(opts, "shuffle") && shuffle!(MersenneTwister(parse(Int, opts["shuffle"])), cases)
    return cases
end

# ----------------------------------------------------------------------------------------

function make_fixtures(opts=Dict{String,String}())
    mkpath(REDUCED_TS); mkpath(INV_RESULTS)
    inputdir = assemble_inputdir()
    # 1. reduced time series, one per time configuration, from the full reduction (Ipopt)
    for t in sort!(collect(keys(TIME_CONFIGS)))
        c = ParityCase(name="fixture_$(t)", kind=:investment, time=t, kwargs=TESTCFG)
        kw = merge(investment_kwargs(c, inputdir, mktempdir()), (write_reduced_timeserie=1, load_reduced_timeserie=0))
        genesysmod_build_model(; kw...)
        f = "input_reduced_timeserie_$(REGION)_MinimalExample_globalLimit_$(nthhour(t)).xlsx"
        cp(joinpath(inputdir, f), joinpath(REDUCED_TS, f); force=true)
        println("fixture: ", f)
    end
    # 2. one investment solution, written in every raw format, read by the dispatch cases
    inputdir = assemble_inputdir()
    c = ParityCase(name="fixture_inv", kind=:investment, time=:T1, kwargs=TESTCFG)
    kw = merge(investment_kwargs(c, inputdir, INV_RESULTS),
        (solver=solver_optimizer(get(opts, "solver", "highs")), switch_raw_results=TXTandCSV("result_test"), switch_processed_results=0,
         switch_results_db=1, solver_log=false))
    model, _ = Base.invokelatest(genesysmod; kw...)   # invokelatest: the solver may be loaded at run time
    Base.invokelatest() do
        println("fixture: investment results, ", termination_status(model), ", objective ", objective_value(model))
    end
    prune_results_fixture!(INV_RESULTS)
end

# Keep only what the dispatch readers use: the CSVs of RESULTS_READ and DISPATCH_INPUTS, their
# lines in the TXT results (plus the objective line) and their tables in the DuckDB file.
function prune_results_fixture!(dir)
    names = vcat(RESULTS_READ, DISPATCH_INPUTS)
    for f in readdir(dir)
        p = joinpath(dir, f)
        if endswith(f, ".csv")
            first(split(f, "_" * REGION * "_")) in names || rm(p)
        elseif endswith(f, "_inv_run.txt")
            lines = [l for l in eachline(p) if startswith(l, "Objective") || any(n -> startswith(l, n * "["), RESULTS_READ)]
            open(io -> foreach(l -> println(io, l), lines), p, "w")
        elseif endswith(f, ".duckdb")
            DuckDB = GENeSYSMOD.DuckDB; DBInterface = GENeSYSMOD.DBInterface
            tmp = p * ".pruned"
            con = DBInterface.connect(DuckDB.DB, tmp)
            DBInterface.execute(con, "ATTACH '$(replace(p, '\\' => '/'))' AS src (READ_ONLY)")
            have = Set(String(r.table_name) for r in DBInterface.execute(con,
                "SELECT table_name FROM duckdb_tables() WHERE database_name = 'src'"))
            for t in vcat(["raw_" * n for n in RESULTS_READ], DISPATCH_INPUTS)
                t in have && DBInterface.execute(con, "CREATE TABLE \"$(t)\" AS SELECT * FROM src.\"$(t)\"")
            end
            DBInterface.execute(con, "DETACH src"); DBInterface.close!(con)
            mv(tmp, p; force=true)
        elseif !isdir(p)
            rm(p)                      # logs, errorcheck reports
        end
    end
end

function make_pairwise(opts=Dict{String,String}())
    only = get(opts, "only", "")   # --only=investment|dispatch regenerates one array
    if only in ("", "investment")
        inv_dims = [d => first.(lv) for (d, lv) in INV_DIMS]
        rows = covering_array(inv_dims; seed=20261208)
        write_pairwise_csv(joinpath(PARITY_DIR, "cases_pairwise_investment.csv"), rows, first.(inv_dims))
        println("investment pairwise rows: ", length(rows))
    end
    only in ("", "dispatch") || return
    rows = covering_array(DISP_DIMS; seed=20261208, forbidden=disp_forbidden)
    write_pairwise_csv(joinpath(PARITY_DIR, "cases_pairwise_dispatch.csv"), rows, first.(DISP_DIMS))
    println("dispatch pairwise rows: ", length(rows))
end

function error_digest(extras)
    return Dict("summary" => Dict("constraints" => 0, "variables" => 0), "constraints" => Dict(),
        "variables" => Dict(), "objective" => "", "extras" => extras, "duplicates" => String[])
end

function run_cases(mode, opts)
    refdir = get(opts, "reference", joinpath(PARITY_DIR, "reference"))
    dumps = get(opts, "dumps", "")
    cases = selected_cases(opts)
    if mode == "reference" && haskey(opts, "missing-only")
        cases = [c for c in cases if !isfile(joinpath(refdir, c.name * ".toml"))]
        println(length(cases), " cases without a reference digest")
    end
    quiet = haskey(opts, "quiet")
    newcases = String[]
    inputdir = assemble_inputdir()
    results = results_variants()
    failures = String[]
    tally = CoverageTally(source_prefixes(joinpath(pkgdir(GENeSYSMOD), "src")))
    timings = Tuple{String,Float64,Float64,Int,Int}[]
    digests = Dict{String,Dict}()
    # full fingerprints kept only for same_as comparisons with a tolerance
    tolerant = Set(vcat([c.name for c in cases if c.same_as_rtol > 0], [c.same_as for c in cases if c.same_as_rtol > 0]))
    kept = Dict{String,Fingerprint}()
    for c in cases
        println("\n=== ", c.name)
        tb = @elapsed built = try
            if quiet
                redirect_stdout(devnull) do
                    with_logger(NullLogger()) do
                        build_case(c, inputdir, results)
                    end
                end
            else
                build_case(c, inputdir, results)
            end
        catch e
            # a build error is part of the behaviour: the refactor must raise the same error
            e isa InterruptException && rethrow()
            msg = first(split(sprint(showerror, e), '\n'))
            println("build error (recorded): ", typeof(e), ": ", first(msg, 300))
            (nothing, Dict("error" => string(typeof(e)) * ": " * msg))
        end
        model, extras = built
        if model === nothing
            d = error_digest(extras); tf = 0.0
        else
            tf = @elapsed fp = fingerprint(model; extras=extras, reduce=haskey(opts, "reduce"))
            c.name in tolerant && (kept[c.name] = fp)
            d = digest(fp)
            isempty(dumps) || write_dump(joinpath(dumps, c.name * ".dump"), fp)
            tally!(tally, c.name, model)
            isempty(d["duplicates"]) || @warn "$(c.name): duplicate names" d["duplicates"]
        end
        digests[c.name] = d
        push!(timings, (c.name, tb, tf, d["summary"]["constraints"], d["summary"]["variables"]))
        path = joinpath(refdir, c.name * ".toml")
        if mode == "reference"
            write_digest(path, d)
            println("reference written")
        elseif !isfile(path)
            push!(failures, c.name); println("FAIL: no reference digest at ", path)
        else
            ref = read_digest(path)
            diffs = compare_digests(ref, d)
            referr = get(get(ref, "extras", Dict()), "error", nothing)
            if isempty(diffs)
                println("OK")
            elseif referr !== nothing && !haskey(get(d, "extras", Dict()), "error") && !isempty(c.same_as)
                # the base code cannot build this case (a new capability, such as a new input
                # format): its model is checked by its same_as assertion only
                push!(newcases, c.name)
                println("NEW: the base could not build it (", first(referr, 120), "); checked by same_as ", c.same_as)
            else
                push!(failures, c.name)
                println("FAIL: ", length(diffs), " differences")
                foreach(x -> println("  ", x), first(diffs, 30))
            end
        end
        model = nothing; built = nothing
        GC.gc(true)   # full collection: keeps the memory of long runs near one model, not the peak
    end
    # same_as assertions (inertness, reader equivalence), checked in both modes
    for c in cases
        isempty(c.same_as) && continue
        haskey(digests, c.same_as) || (println("same_as: ", c.same_as, " not in this selection, skipped for ", c.name); continue)
        if mode == "reference" && haskey(digests[c.name]["extras"], "error") && !haskey(digests[c.same_as]["extras"], "error")
            # a capability the code at hand does not have (the comparison checks it on the head side)
            println("same_as: skipped for ", c.name, ", which this code cannot build"); continue
        end
        diffs = compare_digests(digests[c.same_as], digests[c.name])
        note = ""
        if !isempty(diffs) && c.same_as_rtol > 0 && haskey(kept, c.name) && haskey(kept, c.same_as)
            r = diff_fingerprints(kept[c.same_as], kept[c.name]; rtol=c.same_as_rtol, io=devnull)
            within = r.missing + r.extra + r.structural + r.numeric == 0 && r.unnamed_same && r.objective_same && r.extras_same
            if within
                note = " (within rtol=$(c.same_as_rtol): $(r.near) rows differ in the last bits)"
                empty!(diffs)
            end
        end
        if isempty(diffs) && isempty(c.known)
            println("same_as OK: ", c.name, " == ", c.same_as, note)
        elseif isempty(diffs)
            push!(failures, c.name * " (known same_as failure now passes: remove the mark)")
            println("same_as UNEXPECTED PASS: ", c.name, " == ", c.same_as, "; it was marked known: ", c.known)
        elseif !isempty(c.known)
            println("same_as KNOWN FAILURE: ", c.name, " != ", c.same_as, " (", c.known, ")")
        else
            push!(failures, c.name * " (same_as " * c.same_as * ")")
            println("same_as FAILED: ", c.name, " != ", c.same_as, " (", length(diffs), " differences)")
            foreach(x -> println("  ", x), first(diffs, 10))
        end
    end
    println("\n", rpad("case", 44), lpad("build s", 9), lpad("fp s", 7), lpad("rows", 10), lpad("cols", 10))
    for (n, tb, tf, nc, nv) in timings
        @printf("%-44s%9.1f%7.1f%10d%10d\n", n, tb, tf, nc, nv)
    end
    @printf("total build %.0f s, fingerprint %.0f s, %d cases\n", sum(t[2] for t in timings; init=0.0),
        sum(t[3] for t in timings; init=0.0), length(timings))
    println()
    haskey(opts, "coverage-out") && save_tally(opts["coverage-out"], tally)
    ps, vs = report(stdout, tally; allow=COVERAGE_ALLOW)
    haskey(opts, "enforce-coverage") && !(isempty(ps) && isempty(vs)) && push!(failures, "<coverage>")
    isempty(newcases) || println("\nnew (the base could not build them; checked by same_as only): ", join(newcases, ", "))
    println(isempty(failures) ? "\nPARITY OK: $(length(cases)) cases" :
        "\nPARITY FAILED: $(length(failures)) of $(length(cases)) cases: $(join(failures, ", "))")
    return failures
end

include(joinpath(PARITY_DIR, "solvetier.jl"))

function main(args)
    mode, opts = parse_args(args)
    # long unattended runs on Windows laptops: keep the system (and display) awake while this
    # process runs, as Modern Standby otherwise stalls it; released when the process exits
    if Sys.iswindows() && mode in ("reference", "check", "fixtures", "solve-reference", "solve-check")
        ccall((:SetThreadExecutionState, "kernel32"), UInt32, (UInt32,), 0x80000003)
    end
    if haskey(opts, "list")
        foreach(c -> println(rpad(c.name, 44), " ", c.kind, " tier ", c.tier), selected_cases(opts)); return
    end
    if mode == "fixtures"
        make_fixtures(opts)
    elseif mode == "pairwise"
        make_pairwise(opts)
    elseif mode == "prune-fixtures"
        prune_results_fixture!(INV_RESULTS)
    elseif mode in ("solve-reference", "solve-check")
        failures = run_solve(mode, opts)
        !isempty(failures) && exit(1)
    elseif mode == "coverage-merge"
        files = [a for a in args[2:end] if !startswith(a, "--")]
        ps, vs = report(stdout, merge_tallies(files); allow=COVERAGE_ALLOW)
        (isempty(ps) && isempty(vs)) || (println("COVERAGE FAILED"); exit(1))
        println("COVERAGE OK")
    elseif mode in ("reference", "check")
        failures = run_cases(mode, opts)
        !isempty(failures) && exit(1)
    else
        error("unknown mode $(mode); use fixtures, pairwise, prune-fixtures, reference, check, " *
            "solve-reference, solve-check or coverage-merge")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
