using Test
isdefined(@__MODULE__, :ParityPairwise) || include(joinpath(@__DIR__, "pairwise.jl"))
using .ParityPairwise

@testset "pairwise covering array" begin
    dims = ["a" => ["0", "1"], "b" => ["x", "y", "z"], "c" => ["0", "1"], "d" => ["p", "q", "r", "s"], "e" => ["0", "1"]]
    rows = covering_array(dims; seed=3)
    for (i, (ni, li)) in enumerate(dims), (j, (nj, lj)) in enumerate(dims)
        j <= i && continue
        for a in li, b in lj
            @test any(r -> r[ni] == a && r[nj] == b, rows)
        end
    end
    @test length(rows) < prod(length(last(d)) for d in dims)      # much smaller than full factorial
    @test length(rows) >= 4 * 3                                     # at least |d| x |b|

    # a forbidden combination never appears, all other pairs are still covered
    forb(r) = get(r, "a", "") == "1" && get(r, "d", "") == "s"
    rows = covering_array(dims; seed=3, forbidden=forb)
    @test !any(r -> r["a"] == "1" && r["d"] == "s", rows)
    @test any(r -> r["a"] == "0" && r["d"] == "s", rows)

    path = joinpath(mktempdir(), "pw.csv")
    write_pairwise_csv(path, rows, first.(dims))
    @test read_pairwise_csv(path) == rows
end
