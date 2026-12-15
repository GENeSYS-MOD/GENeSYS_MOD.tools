# Self-tests of the parity fingerprint: it must ignore what does not change the model
# (creation order, zero coefficients, the sign of zero) and catch everything that does.

using Test
using JuMP
isdefined(@__MODULE__, :ParityFingerprint) || include(joinpath(@__DIR__, "fingerprint.jl"))
using .ParityFingerprint

# a small model shaped like GENeSYS-MOD: indexed variables, pipe-separated row names
function toy(; order=:forward, coef=2.0, drop_row=false, ub=10.0, fixit=false, zero_term=false,
        dup_name=false)
    m = Model()
    @variable(m, 0 <= x[i in 1:3] <= ub)
    @variable(m, y >= 0)
    rows = order == :forward ? (1:3) : reverse(1:3)
    for i in rows
        drop_row && i == 2 && continue
        expr = zero_term ? (coef * x[i] + 1.0 * y + 0.0 * x[mod1(i + 1, 3)]) : (coef * x[i] + 1.0 * y)
        @constraint(m, expr <= Float64(i), base_name="R1_Cap|$(i)|DE")
    end
    @constraint(m, sum(x) == 4.0, base_name=dup_name ? "R1_Cap|1|DE" : "R2_Sum|DE")
    fixit && fix(y, 1.5; force=true)
    @objective(m, Min, sum(x) + 3y)
    return m
end

dg(m; kw...) = digest(fingerprint(m; kw...))

@testset "parity fingerprint" begin
    base = dg(toy())

    @testset "invariances" begin
        @test isempty(compare_digests(base, dg(toy(order=:reverse))))      # creation order
        @test isempty(compare_digests(base, dg(toy(zero_term=true))))      # zero coefficients
        @test isempty(compare_digests(base, dg(toy())))                    # determinism
        # an rhs of -0.0 folds into 0.0
        m1 = Model(); @variable(m1, z); @constraint(m1, z <= -0.0, base_name="Z|1")
        m2 = Model(); @variable(m2, z); @constraint(m2, z <= 0.0, base_name="Z|1")
        @test isempty(compare_digests(dg(m1), dg(m2)))
    end

    @testset "sensitivities" begin
        d = compare_digests(base, dg(toy(coef=2.0000000000000004)))         # one ulp
        @test any(x -> x.section == "constraints" && x.key == "R1_Cap" && x.kind == :content, d)
        d = compare_digests(base, dg(toy(drop_row=true)))
        @test any(x -> x.key == "R1_Cap" && x.kind == :count, d)
        d = compare_digests(base, dg(toy(ub=11.0)))
        @test any(x -> x.section == "variables" && x.key == "x" && x.kind == :content, d)
        d = compare_digests(base, dg(toy(fixit=true)))
        @test any(x -> x.section == "variables" && x.key == "y", d)
        m = toy(); set_objective_coefficient(m, m[:y], 4.0)
        @test any(x -> x.section == "objective", compare_digests(base, dg(m)))
        d = compare_digests(dg(toy(); extras=Dict("considered_duals" => "a\nb")),
                            dg(toy(); extras=Dict("considered_duals" => "a")))
        @test any(x -> x.section == "extras", d)
    end

    @testset "duplicates and unnamed rows" begin
        @test dg(toy(dup_name=true))["duplicates"] == ["C:R1_Cap|1|DE"]
        m1 = Model(); @variable(m1, z); @constraint(m1, z <= 1); @constraint(m1, z <= 1)
        m2 = Model(); @variable(m2, z); @constraint(m2, z <= 1)
        @test !isempty(compare_digests(dg(m1), dg(m2)))                   # multiplicity counts
    end

    @testset "families" begin
        @test family("CA1_TotalNewCapacity|2025|P_PV|DE") == "CA1_TotalNewCapacity"
        @test family("NewCapacity[2025,P_PV,DE]") == "NewCapacity"
        @test family("ScenarioData_Europe_MaxCap_DE_2025") == "ScenarioData_Europe_MaxCap"
        @test family("TrC7_TradeCapacityLimitNonPower2025|H2|DE|FR") == "TrC7_TradeCapacityLimitNonPower2025"
    end

    @testset "reduced LP" begin
        # a column fixed at 0, one used nowhere, and a row left empty: gone with reduce, not without
        function lp(; extra)
            m = Model()
            @variable(m, x >= 0); @variable(m, y >= 0)
            @constraint(m, c1, x + y >= 1); @objective(m, Min, x + 2y)
            if extra
                @variable(m, z >= 0); fix(z, 0; force=true)
                @variable(m, unused >= 0)
                set_normalized_coefficient(c1, z, 3.0)
                @constraint(m, c0, 2z <= 5)
            end
            return m
        end
        rdg(m) = digest(fingerprint(m; reduce=true))
        @test isempty(compare_digests(rdg(lp(extra=true)), rdg(lp(extra=false))))
        @test !isempty(compare_digests(dg(lp(extra=true)), dg(lp(extra=false))))
        # a row that fails at 0 stays, so an infeasible model never reduces to a feasible one
        m = lp(extra=false); @variable(m, w >= 0); fix(w, 0; force=true); @constraint(m, bad, w >= 1)
        @test !isempty(compare_digests(rdg(m), rdg(lp(extra=false))))
    end

    @testset "dump round trip and row diff" begin
        fp = fingerprint(toy(fixit=true))
        path = joinpath(mktempdir(), "toy.dump")
        write_dump(path, fp)
        @test isempty(compare_digests(digest(fp), digest(read_dump(path))))
        r = diff_fingerprints(fingerprint(toy()), fingerprint(toy(coef=2.0000000000000004)); io=devnull)
        @test r.numeric == 3 && r.near == 0
        r = diff_fingerprints(fingerprint(toy()), fingerprint(toy(coef=2.0000000000000004)); rtol=1e-12, io=devnull)
        @test r.numeric == 0 && r.near == 3
        r = diff_fingerprints(fingerprint(toy()), fingerprint(toy(drop_row=true)); io=devnull)
        @test r.missing == 1
    end
end
