# Self-tests of the suite itself (no model is built): the fingerprint ignores what does not
# change a model and catches what does; the covering arrays cover every pair.
#   julia --project=<env with JuMP> selftest.jl
using Test
@testset verbose=true "parity suite self-tests" begin
    include(joinpath(@__DIR__, "test_fingerprint.jl"))
    include(joinpath(@__DIR__, "test_pairwise.jl"))
end
