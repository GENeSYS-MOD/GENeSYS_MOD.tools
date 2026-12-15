# Parity cases: which models the suite builds and fingerprints.
#
# Three matrices, one per model kind:
#   C  investment model: one-factor-at-a-time (OFAT), a pairwise covering array, three-way
#      groups for the known interactions, and distinctive values for every value field;
#   D  classic dispatch (OneNodeSimple / OneNodeStorage / TwoNodes): OFAT per type, pairwise,
#      inertness (investment-only options must not change a dispatch model) and reader
#      equivalence (the same case read from each raw-result format);
#   E  power sector dispatch: full factorial of its improvements x CO2 price, plus a pairwise
#      layer over the price/quantity curves, horizon, region and reader.
#
# Every case is built with the legacy keyword API today. Once the option types exist, each
# case is also built through the new API and the two fingerprints must match.
#
# Inputs never come from the solver path: the reduced time series and the investment results
# that the dispatch models read are frozen fixtures (the folder $PARITY_FIXTURES, see runparity.jl).

using GENeSYSMOD
using Ipopt

Base.@kwdef struct ParityCase
    name::String
    kind::Symbol                     # :investment, :dispatch or :power
    time::Symbol                     # TIME_CONFIGS key (investment) or :week (dispatch)
    kwargs::NamedTuple               # case-specific keywords, on top of the common ones
    tier::Int = 2                    # 1: every PR, 2: full parity run
    same_as::String = ""             # this case's model must equal that case's model
    same_as_rtol::Float64 = 0.0      # tolerance of that comparison (0: exact); only for text round trips
    known::String = ""               # why the same_as check fails at the baseline (a bug to fix);
                                     # a known failure that starts to pass is reported too
    results::Symbol = :all           # investment-results fixture variant read by dispatch cases
end

# same_as failures present at the baseline: bugs found by the suite, fixed in separate PRs
const KNOWN_TXT_SIGN = "the TXT raw results keep only values > 0 (genesysmod_results_raw.jl), so " *
    "negative AnnualEmissions/NetTrade read back as 0 and the model differs from the CSV-read one"
const KNOWN_TXTCSV_READER = "read_emissions(Sets, Switch, region_full, ::TXTandCSV) calls read_investments " *
    "(genesysmod_dispatch.jl) and the build fails with a MethodError"

# ----------------------------------------------------------------------------------------
# Common settings

# time configurations of the investment model, each with a frozen reduced-timeseries fixture
const TIME_CONFIGS = Dict(
    :T1 => (elmod_daystep=80, elmod_hourstep=4, elmod_starthour=0),   # the current test, ~4 slices
    :T2 => (elmod_daystep=10, elmod_hourstep=2, elmod_starthour=0),   # ~36 slices, ramping/storage reset
    :T3 => (elmod_daystep=5,  elmod_hourstep=2, elmod_starthour=8),   # nthhour 122 as in production
)
nthhour(t::Symbol) = 24 * TIME_CONFIGS[t].elmod_daystep + TIME_CONFIGS[t].elmod_hourstep

const DATA_FILE = "RegularParameters_testdata"
const HOURLY_FILE = "Timeseries_testdata"
const REGION = "europe"
# The pathway only names files now (the scenario data lives in the input data), so two
# pathways are enough to pin that wiring.
const PATHWAYS = ["MinimalExample", "Trinity"]

# the configuration of test/test.jl: the base of the investment OFAT cases
const TESTCFG = (switch_infeasibility_tech=NoInfeasibilityTechs(), switch_investLimit=1, switch_ccs=1,
    switch_ramping=0, switch_weighted_emissions=1, switch_intertemporal=0, switch_base_year_bounds=0,
    switch_peaking_capacity=0, set_peaking_slack=0, set_peaking_minrun_share=0, set_peaking_res_cf=0,
    set_peaking_startyear=2025, switch_peaking_with_storages=0, switch_peaking_with_trade=0,
    switch_peaking_minrun=0, switch_employment_calculation=0, switch_endogenous_employment=0,
    employment_data_file="", elmod_dunkelflaute=0)

# distinctive values for peaking parameters when peaking is on, so mis-wired fields show
const PEAK_VALUES = (set_peaking_slack=0.93, set_peaking_minrun_share=0.17, set_peaking_res_cf=0.47,
    set_peaking_min_thermal=0.23, set_peaking_startyear=2035)
peaking(on, sto, tra, mr) = on == 0 ?
    (switch_peaking_capacity=0, switch_peaking_with_storages=0, switch_peaking_with_trade=0, switch_peaking_minrun=0) :
    merge((switch_peaking_capacity=1, switch_peaking_with_storages=sto, switch_peaking_with_trade=tra,
        switch_peaking_minrun=mr), PEAK_VALUES)

# ----------------------------------------------------------------------------------------
# C: investment matrix. Each dimension: name => [level => keywords]; the first level is the base.

const INV_DIMS = [
    "infeas"        => ["No" => (switch_infeasibility_tech=NoInfeasibilityTechs(),),
                        "With" => (switch_infeasibility_tech=WithInfeasibilityTechs(),)],
    "investlimit"   => ["1" => (switch_investLimit=1,), "0" => (switch_investLimit=0,)],
    "ccs"           => ["1" => (switch_ccs=1,), "0" => (switch_ccs=0,)],
    "ramping"       => ["0" => (switch_ramping=0,), "1" => (switch_ramping=1,)],
    "weighted"      => ["1" => (switch_weighted_emissions=1,), "0" => (switch_weighted_emissions=0,)],
    "intertemporal" => ["0" => (switch_intertemporal=0,), "1" => (switch_intertemporal=1,)],
    "h2"            => ["1" => (switch_hydrogen_blending_share=1,), "0" => (switch_hydrogen_blending_share=0,),
                        "0.37" => (switch_hydrogen_blending_share=0.37,), "2.0" => (switch_hydrogen_blending_share=2.0,)],
    "baseyear"      => ["off" => (switch_base_year_bounds=0, switch_base_year_bounds_debugging=0),
                        "strict" => (switch_base_year_bounds=1, switch_base_year_bounds_debugging=0),
                        "soft" => (switch_base_year_bounds=1, switch_base_year_bounds_debugging=1),
                        "degenerate" => (switch_base_year_bounds=0, switch_base_year_bounds_debugging=1)],
    "peaking"       => ["off" => peaking(0, 0, 0, 0), "plain" => peaking(1, 0, 0, 0),
                        "storages" => peaking(1, 1, 0, 0), "trade" => peaking(1, 0, 1, 0),
                        "minrun" => peaking(1, 0, 0, 1), "all" => peaking(1, 1, 1, 1)],
    "reserve"       => ["0" => (switch_reserve=0,), "1" => (switch_reserve=1,)],
    "errorcheck"    => ["2" => (switch_errorcheck=2,), "1" => (switch_errorcheck=1,), "0" => (switch_errorcheck=0,)],
    "demandfc"      => ["1" => (switch_endogenous_specifieddemandforecasting=1,),
                        "0" => (switch_endogenous_specifieddemandforecasting=0,)],
    "pathway"       => [p => (emissionPathway=p,) for p in PATHWAYS],
    # 2030: the year D1's group minimum and lock exemption apply to (parity_data.jl)
    "lock"          => ["0" => (historic_capacity_lock_year=0,), "2030" => (historic_capacity_lock_year=2030,)],
    "time"          => ["T1" => NamedTuple(), "T2" => NamedTuple(), "T3" => NamedTuple()],
    # D1 = test data patched to generate the data-gated families, D2 = D1 plus emission, RE-target
    # and minimum-new-capacity limits (parity_data.jl)
    "data"          => ["D0" => (data_file=DATA_FILE,), "D1" => (data_file=DATA_FILE * "_D1",),
                        "D2" => (data_file=DATA_FILE * "_D2",)],
]

# value fields with distinctive non-default values (one OFAT case each)
const INV_VALUES = [
    "symtrans"   => (set_symmetric_transmission=0.87,),
    "storagelvl" => (set_storagelevelstart_up=0.71, set_storagelevelstart_down=0.29),
    "e2p"        => (E2P_ratio_deviation_factor=2.3,),
    "socialdr"   => (socialdiscountrate=0.031,),
    "startyear"  => (year=2018,),     # explicit, to pin the StartYear wiring
]

function inv_case_from_levels(name, levels::Dict{String,String}; tier=2)
    kw = TESTCFG
    for (d, lv) in INV_DIMS
        d == "time" && continue
        kw = merge(kw, Dict(lv)[levels[d]])
    end
    return ParityCase(name=name, kind=:investment, time=Symbol(levels["time"]), kwargs=kw, tier=tier)
end
baselevels(dims) = Dict(d => first(first(lv)) for (d, lv) in dims)

function investment_cases()
    cases = ParityCase[]
    base = baselevels(INV_DIMS)
    push!(cases, inv_case_from_levels("inv_base_T1", base; tier=1))                       # = test/test.jl
    push!(cases, ParityCase(name="inv_defaults_T1", kind=:investment, time=:T1, kwargs=NamedTuple(), tier=1))
    # C1 OFAT: every non-base level of every dimension
    for (d, lv) in INV_DIMS, (l, _) in lv[2:end]
        push!(cases, inv_case_from_levels("inv_ofat_$(d)_$(l)", merge(base, Dict(d => l))))
    end
    for (v, kw) in INV_VALUES
        c = inv_case_from_levels("inv_value_$(v)", base)
        push!(cases, ParityCase(name=c.name, kind=c.kind, time=c.time, kwargs=merge(c.kwargs, kw)))
    end
    # C2 pairwise covering array (committed CSV, see pairwise.jl)
    pw = joinpath(@__DIR__, "cases_pairwise_investment.csv")
    if isfile(pw)
        for (i, row) in enumerate(read_pairwise_csv(pw))
            push!(cases, inv_case_from_levels("inv_pw_$(lpad(i, 3, '0'))", row))
        end
    end
    # C3 three-way groups for the known interactions; combinations that differ from the base
    # in at most one dimension are already OFAT (or the base) and are skipped
    function push3w!(name, changes::Dict{String,String})
        levels = merge(base, changes)
        count(d -> levels[d] != base[d], keys(base)) <= 1 && return
        push!(cases, inv_case_from_levels(name, levels))
    end
    for p in ["off", "plain", "storages", "trade", "minrun", "all"], b in ["off", "strict", "soft", "degenerate"]
        push3w!("inv_3w_peak_$(p)_by_$(b)", Dict("peaking" => p, "baseyear" => b))
    end
    for (sto, tra, mr) in [(1, 1, 0), (1, 0, 1), (0, 1, 1)]   # the remaining sub-flag combinations
        kw = merge(inv_case_from_levels("x", base).kwargs, peaking(1, sto, tra, mr))
        push!(cases, ParityCase(name="inv_3w_peaksub_$(sto)$(tra)$(mr)", kind=:investment, time=:T1, kwargs=kw))
    end
    for t in ["T1", "T2", "T3"], r in ["0", "1"]
        push3w!("inv_3w_ramping$(r)_$(t)", Dict("ramping" => r, "time" => t))
    end
    for il in ["0", "1"], rs in ["0", "1"], cc in ["0", "1"]
        push3w!("inv_3w_il$(il)_rs$(rs)_ccs$(cc)", Dict("investlimit" => il, "reserve" => rs, "ccs" => cc))
    end
    for p in PATHWAYS, e in ["2", "1", "0"], i in ["No", "With"]
        push3w!("inv_3w_$(p)_ec$(e)_inf$(i)", Dict("pathway" => p, "errorcheck" => e, "infeas" => i))
    end
    # the capacity lock leaves fixed variables alone (base-year bounds) and spares what D1 sets a
    # minimum for or exempts
    for l in ["0", "2030"], b in ["off", "strict"], d in ["D0", "D1"]
        push3w!("inv_3w_lock$(l)_by_$(b)_$(d)", Dict("lock" => l, "baseyear" => b, "data" => d))
    end
    for h in ["1", "0", "0.37", "2.0"], d in ["D0", "D1"], p in ["MinimalExample", "Trinity"]
        push3w!("inv_3w_h2$(h)_$(d)_$(p)", Dict("h2" => h, "data" => d, "pathway" => p))
    end
    return unique_cases(cases)
end

# ----------------------------------------------------------------------------------------
# D: classic dispatch matrix

const DISP_TYPES = Dict("OneNodeSimple" => OneNodeSimple, "OneNodeStorage" => OneNodeStorage, "TwoNodes" => TwoNodes)
const READERS = Dict("CSV" => (CSVResult(), :csv), "TXT" => (TXTResult("result_test"), :txt),
    "TXTandCSV" => (TXTandCSV("result_test"), :all))

const DISP_DIMS = [
    "type"          => ["OneNodeSimple", "OneNodeStorage", "TwoNodes"],
    "region"        => ["DE", "FR"],
    "year"          => ["2050", "2030"],
    "week"          => ["1", "26", "52"],
    "reader"        => ["CSV", "TXT", "TXTandCSV"],
    "ramping"       => ["0", "1"],
    "ccs"           => ["1", "0"],
    "weighted"      => ["1", "0"],
    "peaking"       => ["default", "off", "minrun"],
    "baseyear"      => ["off", "strict"],
    "h2"            => ["1", "0", "0.37"],
    "intertemporal" => ["0", "1"],
    "errorcheck"    => ["2", "0"],
    "demandfc"      => ["1", "0"],
]

# combinations that fail to build at the baseline (bugs listed in the README). The pairwise array
# avoids them so that every row is a real model; the OFAT cases keep one example of each error.
# Remove an entry, and regenerate the array, when its bug is fixed.
disp_forbidden(r) = (get(r, "type", "") == "OneNodeStorage" && get(r, "intertemporal", "") == "1") ||
    (get(r, "reader", "") == "TXTandCSV" && get(r, "type", "") in ("OneNodeStorage", "TwoNodes"))

function disp_case_from_levels(name, l::Dict{String,String}; tier=2, same_as="", known="", extra=NamedTuple())
    reader, results = READERS[l["reader"]]
    kw = (switch_dispatch=DISP_TYPES[l["type"]](l["region"]), year=parse(Int, l["year"]),
        dispatch_week=parse(Int, l["week"]), switch_raw_results=reader,
        switch_ramping=parse(Int, l["ramping"]), switch_ccs=parse(Int, l["ccs"]),
        switch_weighted_emissions=parse(Int, l["weighted"]),
        switch_base_year_bounds=(l["baseyear"] == "strict" ? 1 : 0),
        switch_hydrogen_blending_share=parse(Float64, l["h2"]),
        switch_intertemporal=parse(Int, l["intertemporal"]),
        switch_errorcheck=parse(Int, l["errorcheck"]),
        switch_endogenous_specifieddemandforecasting=parse(Int, l["demandfc"]))
    kw = l["peaking"] == "default" ? kw :
         l["peaking"] == "off" ? merge(kw, (switch_peaking_capacity=0,)) :
         merge(kw, (switch_peaking_capacity=1, switch_peaking_minrun=1), PEAK_VALUES)
    return ParityCase(name=name, kind=:dispatch, time=:week, kwargs=merge(kw, extra), tier=tier,
        same_as=same_as, known=known, results=results)
end

function dispatch_cases()
    cases = ParityCase[]
    base = Dict(d => first(lv) for (d, lv) in DISP_DIMS)
    for ty in DISP_DIMS[1].second
        b = merge(base, Dict("type" => ty))
        bname = "disp_$(ty)_base"
        push!(cases, disp_case_from_levels(bname, b; tier=(ty == "OneNodeSimple" ? 1 : 2)))
        # D1 OFAT per type
        for (d, lv) in DISP_DIMS[2:end], l in lv[2:end]
            push!(cases, disp_case_from_levels("disp_$(ty)_ofat_$(d)_$(l)", merge(b, Dict(d => l))))
        end
        # D3 inertness: investment-only options must not change a dispatch model
        for (n, kw) in ["investlimit0" => (switch_investLimit=0,), "reserve1" => (switch_reserve=1,)]
            push!(cases, disp_case_from_levels("disp_$(ty)_inert_$(n)", b; same_as=bname, extra=kw))
        end
        # data variant D2 (emission, RE-target and minimum-new-capacity limits in the dispatch build)
        push!(cases, disp_case_from_levels("disp_$(ty)_data_D2", b; extra=(data_file=DATA_FILE * "_D2",)))
        # D4 reader equivalence (same investment solution, read from each format). With the
        # integration-base fixture the TXT sign bug shows only through NetTrade (OneNodeStorage).
        for r in ["TXT", "TXTandCSV"]
            known = r == "TXT" ? (ty == "OneNodeStorage" ? KNOWN_TXT_SIGN : "") :
                    (ty == "OneNodeSimple" ? "" : KNOWN_TXTCSV_READER)
            push!(cases, disp_case_from_levels("disp_$(ty)_reader_$(r)", merge(b, Dict("reader" => r)); same_as=bname, known=known))
        end
    end
    # full year (8760 h) for the simplest dispatch
    push!(cases, ParityCase(name="disp_OneNodeSimple_fullyear", kind=:dispatch, time=:fullyear,
        kwargs=merge(disp_case_from_levels("x", merge(base, Dict("type" => "OneNodeSimple"))).kwargs, (dispatch_week=nothing,))))
    pw = joinpath(@__DIR__, "cases_pairwise_dispatch.csv")
    if isfile(pw)
        for (i, row) in enumerate(read_pairwise_csv(pw))
            push!(cases, disp_case_from_levels("disp_pw_$(lpad(i, 3, '0'))", row))
        end
    end
    return unique_cases(cases)
end

# ----------------------------------------------------------------------------------------
# E: power sector dispatch matrix

function power_cases()
    cases = ParityCase[]
    bools = (false, true)
    for hb in bools, chp in bools, sfi in bools, tcl in bools, co2 in (nothing, 85.0)
        name = "power_imp_$(Int(hb))$(Int(chp))$(Int(sfi))$(Int(tcl))_co2$(co2 === nothing ? "none" : "85")"
        sd = PowerSectorDispatch(hydro_energy_budget=hb, chp_heat_coupling=chp, storage_from_investment=sfi,
            transmission_costs_and_losses=tcl, co2_price=co2)
        push!(cases, ParityCase(name=name, kind=:power, time=:week, kwargs=(switch_dispatch=sd, switch_raw_results=CSVResult()),
            tier=(name == "power_imp_0000_co2none" ? 1 : 2)))
    end
    # price/quantity curves, horizon, region of the curve and reader
    for (pq, ty) in [("h2", "export"), ("transmission", "export"), ("transmission", "import")]
        sd = PowerSectorDispatch(priceQuantityCurves=pq, priceQuantity_region="DE", priceQuantity_quantity=1.0,
            priceQuantity_type=ty, priceQuantity_use_base_file=false)
        push!(cases, ParityCase(name="power_pq_$(pq)_$(ty)", kind=:power, time=:week,
            kwargs=(switch_dispatch=sd, switch_raw_results=CSVResult())))
    end
    push!(cases, ParityCase(name="power_fullyear", kind=:power, time=:fullyear,
        kwargs=(switch_dispatch=PowerSectorDispatch(), switch_raw_results=CSVResult())))
    for (r, (reader, res)) in sort!(collect(READERS); by=first)
        r == "TXTandCSV" && continue
        push!(cases, ParityCase(name="power_reader_$(r)", kind=:power, time=:week, results=res,
            kwargs=(switch_dispatch=PowerSectorDispatch(), switch_raw_results=reader), same_as="power_imp_0000_co2none",
            same_as_rtol=(r == "TXT" ? 1e-12 : 0.0)))   # TXT: values go through text (last bits)
    end
    push!(cases, ParityCase(name="power_reader_DB", kind=:power, time=:week, results=:db,
        kwargs=(switch_dispatch=PowerSectorDispatch(), switch_raw_results=NoRawResult()), same_as="power_imp_0000_co2none"))
    return cases
end

function unique_cases(cases)
    seen = Set{String}()
    out = ParityCase[]
    for c in cases
        c.name in seen && error("duplicate parity case name $(c.name)")
        push!(seen, c.name); push!(out, c)
    end
    return out
end

# CSV input: the data as the CSV output of the data pipeline (one file <sheet>_<scenario>.csv per
# sheet, written from the workbooks by assemble_inputdir) must build the same model as the
# workbook, for every reader of the input: investment (frozen and computed time-series
# reduction), the three classic dispatch types and the power sector dispatch.
const CSV_SCENARIO = "testdata_csv"
const CSV_SCENARIO_D2 = "testdata_D2_csv"
const CSV_FILES = (data_file="RegularParameters_" * CSV_SCENARIO, hourly_data_file="Timeseries_" * CSV_SCENARIO)

function csv_input_cases()
    cases = ParityCase[]
    invcase(name, levels; kw=NamedTuple(), same_as="", tier=2) = let c = inv_case_from_levels(name, levels)
        ParityCase(name=name, kind=:investment, time=c.time, kwargs=merge(c.kwargs, kw), same_as=same_as, tier=tier)
    end
    base = baselevels(INV_DIMS)
    push!(cases, invcase("inv_csv_T1", base; kw=CSV_FILES, same_as="inv_base_T1", tier=1))
    push!(cases, invcase("inv_csv_data_D2", merge(base, Dict("data" => "D2"));
        kw=merge(CSV_FILES, (data_file="RegularParameters_" * CSV_SCENARIO_D2,)), same_as="inv_ofat_data_D2"))
    # the time-series reduction computed from the hourly series (Ipopt) instead of the frozen one
    push!(cases, invcase("inv_compute_T1", base; kw=(load_reduced_timeserie=0,)))
    push!(cases, invcase("inv_csv_compute_T1", base; kw=merge(CSV_FILES, (load_reduced_timeserie=0,)), same_as="inv_compute_T1"))
    dbase = Dict(d => first(lv) for (d, lv) in DISP_DIMS)
    for ty in DISP_DIMS[1].second
        push!(cases, disp_case_from_levels("disp_$(ty)_csv", merge(dbase, Dict("type" => ty));
            same_as="disp_$(ty)_base", extra=CSV_FILES))
    end
    push!(cases, ParityCase(name="power_csv", kind=:power, time=:week, same_as="power_imp_0000_co2none",
        kwargs=(switch_dispatch=PowerSectorDispatch(), switch_raw_results=CSVResult(), CSV_FILES...)))
    return cases
end

all_cases() = vcat(investment_cases(), dispatch_cases(), power_cases(), csv_input_cases())

# ----------------------------------------------------------------------------------------
# Keywords of each builder

function investment_kwargs(c::ParityCase, inputdir, resultdir)
    common = (DNLPsolver=Ipopt.Optimizer, threads=0, inputdir=inputdir, resultdir=resultdir,
        data_file=DATA_FILE, hourly_data_file=HOURLY_FILE, model_region=REGION,
        write_reduced_timeserie=0, load_reduced_timeserie=1)
    return merge(common, TIME_CONFIGS[c.time], c.kwargs)
end

function dispatch_kwargs(c::ParityCase, inputdir, resultsdir)
    common = (DNLPsolver=Ipopt.Optimizer, threads=0, inputdir=inputdir, resultdir=resultsdir,
        data_file=DATA_FILE, hourly_data_file=HOURLY_FILE, model_region=REGION, year=2050, dispatch_week=1)
    return merge(common, c.kwargs)
end

function power_kwargs(c::ParityCase, inputdir, resultsdir)
    return (year=2050, model_region=REGION, data_base_region="DE", data_file=get(c.kwargs, :data_file, DATA_FILE),
        hourly_data_file=get(c.kwargs, :hourly_data_file, HOURLY_FILE), emissionPathway="MinimalExample", emissionScenario="globalLimit",
        inputdir=inputdir, resultdir=resultsdir, switch_raw_results=c.kwargs.switch_raw_results,
        extr_str_results="inv_run", dispatch_week=(c.time == :fullyear ? nothing : 1))
end
