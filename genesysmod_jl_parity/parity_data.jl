# Data variants of the parity suite.
#
# D0 is the test data as is. D1 ("augmented") is a copy patched so that the constraint families
# that only appear with particular data are generated too. It is made at runtime from D0 by
# this script, deterministically, so nothing binary is committed and the baseline and the
# refactor read exactly the same file. Each patch names the family it activates.
# D2 is D1 plus the limits that newer test-data releases leave at "no limit" (see make_d2!).
# write_csv_input writes a workbook in the layout of the data pipeline's CSV output.

module ParityData

using GENeSYSMOD
const XLSX = GENeSYSMOD.XLSX
const CSV = GENeSYSMOD.CSV
using GENeSYSMOD.DataFrames: DataFrame, names

export make_d1!, make_d2!, write_csv_input

"""
    write_csv_input(xlsx, dir, scenario)

Write every sheet of workbook `xlsx` to `dir` as `<sheet>_<scenario>.csv`, the layout of the
CSV output of the data pipeline (GENeSYS_MOD.data, `output_file_format = "csv"`). As pandas
does there for integer columns with empty cells, `Year` and `Mode_of_operation` are written as
floats ("2018.0", "1.0"), so the reader's conversion back to integers is exercised too.
"""
function write_csv_input(xlsx, dir, scenario)
    xf = XLSX.readxlsx(xlsx)
    for s in XLSX.sheetnames(xf)
        df = DataFrame(XLSX.gettable(xf[s]; first_row=1))
        for c in intersect(names(df), ["Year", "Mode_of_operation"])
            df[!, c] = [x isa Number ? Float64(x) : x for x in df[!, c]]
        end
        CSV.write(joinpath(dir, "$(s)_$(scenario).csv"), df)
    end
    return dir
end

cellvals(sh, r, ncol) = [sh[XLSX.CellRef(r, c)] for c in 1:ncol]

# set the Value (last column) of every data row for which pred(row values) holds
function set_values!(sh, pred, val)
    dims = XLSX.get_dimension(sh)
    ncol = dims.stop.column_number
    n = 0
    for r in 2:dims.stop.row_number
        if pred(cellvals(sh, r, ncol))
            sh[XLSX.CellRef(r, ncol)] = val; n += 1
        end
    end
    return n
end

function append_rows!(sh, rows)
    r0 = XLSX.get_dimension(sh).stop.row_number
    for (i, row) in enumerate(rows), (c, v) in enumerate(row)
        sh[XLSX.CellRef(r0 + i, c)] = v
    end
end

# append rows to a sheet, creating it with `header` if the workbook does not have it yet
# (newer data releases already carry some of these sheets)
function add_rows!(xf, name, header, rows)
    if !(name in XLSX.sheetnames(xf))
        XLSX.addsheet!(xf, name)
        sh = xf[name]
        for (c, h) in enumerate(header)
            sh[XLSX.CellRef(1, c)] = h
        end
    end
    append_rows!(xf[name], rows)
end

# set the Value of the rows matching pred, or append `row` if none matches
function set_or_add!(xf, name, pred, val, row)
    set_values!(xf[name], pred, val) > 0 || append_rows!(xf[name], [row])
end

num(x) = x isa Number ? x : tryparse(Float64, string(x))

"""
    make_d1!(src, dst)

Write the augmented data variant D1 of workbook `src` to `dst`.
"""
function make_d1!(src, dst)
    cp(src, dst; force=true)
    XLSX.openxlsx(dst, mode="rw") do xf
        # EB7_AnnualSelfSufficiency: a non-zero share for a modelled region (SelfSufficiency is
        # read without World inheritance, so the World rows of the test data have no effect)
        append_rows!(xf["Par_SelfSufficiency"], [("DE", "Power", 2030, 0.3), ("DE", "Power", 2050, 0.3)])
        # E13_AnnualSectorEmissionsLimit: one finite sectoral limit
        set_or_add!(xf, "Par_AnnualSectoralEmissionLimit", v -> v[1] == "CO2" && v[2] == "Buildings" && num(v[3]) == 2050,
            100.0, ("CO2", "Buildings", 2050, 100.0))
        # E11_RegionalModelPeriodEmissionsLimit: one finite regional model-period limit
        set_or_add!(xf, "Par_RegionalModelPeriodEmission", v -> v[1] == "DE" && v[2] == "CO2", 20000.0, ("DE", "CO2", 20000.0))
        # AAC3_TotalAnnualTechnologyActivityLowerLimit
        append_rows!(xf["Par_TotalAnnualMinActivity"], [("DE", "P_Gas_CCGT", 2030, 1.0)])
        # S5a_StorageChargeLowerLimit (the data is used as read, so the row is for a modelled region)
        append_rows!(xf["Par_MinStorageCharge"], [("DE", "S_Battery_Li-Ion", 2030, 0.1)])
        # TCC3/TCC4/TCC5 group limits: region subsets and one row in each group sheet
        add_rows!(xf, "Par_TagRegionToSubsets", ["Region", "Subset", "Value"],
            [("DE", "ParityCentral", 1), ("FR", "ParityCentral", 1), ("CH", "ParityAlpine", 1), ("IT", "ParityAlpine", 1)])
        add_rows!(xf, "Par_GroupTotalAnnualMaxCapacity", ["Subset", "RegionSubset", "Year", "Value"],
            [("Solar", "ParityCentral", 2030, 500.0)])
        add_rows!(xf, "Par_GroupTotalAnnualMinCapacity", ["Subset", "RegionSubset", "Year", "Value"],
            [("Wind", "ParityCentral", 2030, 1.0)])
        add_rows!(xf, "Par_GroupTotalAnnualMaxNewCap", ["Subset", "RegionSubset", "Year", "Value"],
            [("Solar", "ParityAlpine", 2035, 50.0)])
        # The scenario-data sheets (empty in the test data). AAC4: an absolute and a zero maximum
        append_rows!(xf["Par_TotalAnnualMaxProduction"],
            [("DE", "CHP_WasteToEnergy", "Heat_District", 2030, 5.9), ("FR", "CHP_WasteToEnergy", "Heat_District", 2040, 0.0)])
        # AAC5
        append_rows!(xf["Par_TotalAnnualMinProduction"], [("FR", "P_Nuclear", "Power", 2030, 10.0)])
        # AAC6: a share of a non-zero demand, and one of a fuel without demand
        append_rows!(xf["Par_MaxProductionShareOfDemand"],
            [("DE", "HB_Oil_Boiler", "Heat_Buildings", 2035, 0.3), ("DE", "HLI_Geothermal", "Heat_Low_Industrial", 2030, 0.25)])
        # S8 + S9 for one storage, S9 alone for another
        append_rows!(xf["Par_StorageMinDuration"], [("DE", "S_Battery_Li-Ion", 4.0)])
        append_rows!(xf["Par_StorageMaxDuration"], [("DE", "S_Battery_Li-Ion", 8.0), ("FR", "S_Battery_Redox", 6.0)])
        # TrC8: one direction, and a pair given both ways with the same year (built once)
        append_rows!(xf["Par_TradeCapConvergenceYear"],
            [("DE", "FR", "Power", 2040), ("CH", "IT", "Power", 2045), ("IT", "CH", "Power", 2045)])
        # historic_capacity_lock!: one exemption (lock year 2030 in the "lock" cases)
        append_rows!(xf["Par_CapacityLockExemption"], [("FR", "P_PV_Utility_Avg", 1)])
        # CC1 (curtailment cost) with a distinctive factor, and a peaking margin addition
        append_rows!(xf["Par_CurtailmentCostFactor"], [("DE", "Power", 2030, 0.37)])
        append_rows!(xf["Par_PeakingMarginAdd"], [("FR", 0.02)])
    end
    return dst
end

"""
    make_d2!(d1, dst)

Write data variant D2 to `dst`: the D1 workbook `d1` plus finite system-wide emission limits,
a regional RE production target and a minimum new capacity. Newer test-data releases carry
only the "no limit" values (999999 / 0) for these, so without D2 the families below are not
generated. D2 is kept apart from D1 so that adding it left every D1 digest unchanged; it can
be folded into D1 the next time the references are regenerated from a new baseline.
"""
function make_d2!(d1, dst)
    cp(d1, dst; force=true)
    XLSX.openxlsx(dst, mode="rw") do xf
        # E9_AnnualEmissionsLimit: finite system-wide CO2 limits in 2040 and 2050
        set_or_add!(xf, "Par_AnnualEmissionLimit", v -> v[1] == "CO2" && num(v[2]) == 2040, 900.0, ("CO2", 2040, 900.0))
        set_or_add!(xf, "Par_AnnualEmissionLimit", v -> v[1] == "CO2" && num(v[2]) == 2050, 300.0, ("CO2", 2050, 300.0))
        # E10_ModelPeriodEmissionsLimit
        set_or_add!(xf, "Par_ModelPeriodEmissionLimit", v -> v[1] == "CO2", 40000.0, ("CO2", 40000.0))
        # RE1/RE2/RE3: an RE production target for DE Power (read without World inheritance, so
        # the World rows of the test data have no effect); RE3 needs a model year after the start
        # year with Power demand in that year and the one before
        for (y, v) in [(2030, 0.4), (2050, 0.8)]
            set_or_add!(xf, "Par_REMinProductionTarget", r -> r[1] == "DE" && r[2] == "Power" && num(r[3]) == y,
                v, ("DE", "Power", y, v))
        end
        # NCC2_AnnualMinNewCapacityConstraint
        set_or_add!(xf, "Par_AnnualMinNewCapacity", r -> r[1] == "DE" && r[2] == "P_PV_Utility_Avg" && num(r[3]) == 2030,
            0.5, ("DE", "P_PV_Utility_Avg", 2030, 0.5))
    end
    return dst
end

end # module
