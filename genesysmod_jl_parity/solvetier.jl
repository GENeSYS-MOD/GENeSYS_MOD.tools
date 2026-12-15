# Solve tier of the parity suite: a few representative cases are solved, and the termination
# status and objective must match the reference within a tolerance. The fingerprints already
# prove the model is identical; this tier guards the path from the model to a solution and is
# the check a reviewer can read at a glance.
#
#   runparity.jl solve-reference [--solver=cplex|highs] [--filter=..] [--heavy]
#   runparity.jl solve-check     [--solver=cplex|highs] [--filter=..] [--all] [--heavy]
#
# CPLEX is used locally (faster); CI has no CPLEX license and uses HiGHS (interior point +
# crossover, the package's own settings). An LP's optimal objective does not depend on the
# solver, so one reference serves both: objectives are compared with SOLVE_RTOL.
#
# A case that is not OPTIMAL at the baseline (infeasible on the test data) has no objective to
# compare across solvers, and proving infeasibility can take HiGHS hours where CPLEX needs
# seconds. `solve-check` therefore solves such a case only with the solver that wrote its
# reference, unless --all is given. Both solvers stop at SOLVE_TIME_LIMIT, so a run cannot hang.

using TOML

const SOLVE_RTOL = 1e-6
const SOLVE_TIME_LIMIT = 3600.0   # seconds (wall clock), per case
solve_refdir(opts) = joinpath(get(opts, "reference", joinpath(PARITY_DIR, "reference")), "solve")
const SOLVE_CASES = [
    # investment
    "inv_base_T1", "inv_defaults_T1", "inv_3w_ramping1_T2", "inv_ofat_peaking_all",
    "inv_ofat_baseyear_soft", "inv_ofat_h2_0.37", "inv_ofat_pathway_Trinity", "inv_ofat_infeas_With",
    # classic dispatch
    "disp_OneNodeSimple_base", "disp_OneNodeStorage_base", "disp_TwoNodes_base",
    "disp_OneNodeSimple_ofat_ramping_1", "disp_OneNodeSimple_fullyear",
    # power sector dispatch
    "power_imp_0000_co2none", "power_imp_1111_co2none",
]
# solved only with --heavy: the full-year classic dispatch took CPLEX 31 min and up to 77 GB of
# committed memory on a 32 GB laptop (integration base, 2026-12-09). Run it alone.
const SOLVE_CASES_HEAVY = ["disp_OneNodeSimple_fullyear"]

function solver_optimizer(name)
    if name == "highs"
        return optimizer_with_attributes(HiGHS.Optimizer, "solver" => "ipm", "run_crossover" => "on",
            "output_flag" => false, "threads" => 1, "time_limit" => SOLVE_TIME_LIMIT)
    elseif name == "cplex"
        # loaded at run time: CPLEX.jl is not a test dependency (CI has no license)
        CPLEX = Base.require(Base.PkgId(Base.UUID("a076750e-1247-5638-91d2-ce28b192dca0"), "CPLEX"))
        return Base.invokelatest(optimizer_with_attributes, CPLEX.Optimizer, "CPX_PARAM_SCRIND" => 0,
            "CPX_PARAM_TILIM" => SOLVE_TIME_LIMIT)
    end
    error("unknown solver $(name); use cplex or highs")
end

function solve_one(c::ParityCase, inputdir, results, optimizer)
    model, _ = build_case(c, inputdir, results)
    set_optimizer(model, optimizer)
    t = @elapsed optimize!(model)
    st = termination_status(model)
    obj = st == MOI.OPTIMAL ? objective_value(model) : NaN
    return string(st), obj, t
end

function run_solve(mode, opts)
    solver = get(opts, "solver", "highs")
    optimizer = solver_optimizer(solver)
    rx = Regex(get(opts, "filter", ".*"))
    names = haskey(opts, "heavy") ? SOLVE_CASES : setdiff(SOLVE_CASES, SOLVE_CASES_HEAVY)
    cases = [c for c in all_cases() if c.name in names && occursin(rx, c.name)]
    length(cases) == count(n -> occursin(rx, n), names) ||
        error("solve cases missing from the case list: ", setdiff(filter(n -> occursin(rx, n), names), [c.name for c in cases]))
    inputdir = assemble_inputdir()
    results = results_variants()
    failures = String[]
    rows = Tuple{String,String,Float64,Float64,String}[]
    skipped = String[]
    for c in cases
        println("\n=== solve ", c.name, " (", solver, ")"); flush(stdout)
        path =joinpath(solve_refdir(opts), c.name * ".toml")
        if mode == "solve-check" && isfile(path) && !haskey(opts, "all")
            ref = TOML.parsefile(path)
            if ref["status"] != "OPTIMAL" && ref["solver"] != solver
                println("skipped: $(ref["status"]) at the baseline (proved with $(ref["solver"])); no objective to compare")
                push!(skipped, c.name); continue
            end
        end
        st, obj, t = try
            # invokelatest: CPLEX may have been loaded after this code was compiled
            Base.invokelatest(solve_one, c, inputdir, results, optimizer)
        catch e
            e isa InterruptException && rethrow()
            ("ERROR: " * first(split(sprint(showerror, e), '\n')), NaN, 0.0)
        end
        verdict = ""
        if mode == "solve-reference"
            mkpath(solve_refdir(opts))
            open(io -> TOML.print(io, Dict("status" => st, "objective" => isnan(obj) ? "NaN" : obj,
                "solver" => solver)), path, "w")
            verdict = "reference written"
        elseif !isfile(path)
            push!(failures, c.name); verdict = "FAIL: no reference"
        else
            ref = TOML.parsefile(path)
            robj = ref["objective"] isa Number ? Float64(ref["objective"]) : NaN
            same_status = ref["status"] == st
            same_obj = (isnan(robj) && isnan(obj)) || (!isnan(robj) && !isnan(obj) &&
                abs(obj - robj) <= SOLVE_RTOL * max(abs(robj), 1.0))
            if same_status && same_obj
                verdict = @sprintf("OK (rel diff %.1e vs %s reference)", isnan(obj) ? 0.0 : abs(obj - robj) / max(abs(robj), 1.0), ref["solver"])
            else
                push!(failures, c.name)
                verdict = "FAIL: reference $(ref["status"]) $(robj), got $(st) $(obj)"
            end
        end
        println(verdict); flush(stdout)   # progress visible when the output goes to a file
        push!(rows, (c.name, st, obj, t, verdict))
    end
    println("\n", rpad("case", 36), rpad("status", 12), lpad("objective", 22), lpad("solve s", 9))
    for (n, st, obj, t, _) in rows
        @printf("%-36s%-12s%22.10e%9.1f\n", n, first(st, 11), obj, t)
    end
    isempty(skipped) || println("\nskipped (not OPTIMAL at the baseline, reference by another solver): ", join(skipped, ", "))
    println(isempty(failures) ? "\nSOLVE TIER OK: $(length(cases) - length(skipped)) cases ($(solver))" :
        "\nSOLVE TIER FAILED: $(join(failures, ", "))")
    return failures
end
