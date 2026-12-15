# Row-level diff of parity dumps, to diagnose a digest mismatch.
#
#   1. at the baseline:  runparity.jl reference --dumps=<A>
#   2. on the change:    runparity.jl check --dumps=<B>
#   3. julia --project=<env> diff_tool.jl <A> <B> [--rtol=1e-12] [--maxshow=20] [--filter=<regex>]
#
# <A> and <B> are dump folders (cases matched by file name) or two single .dump files.
# With --rtol, rows that differ by at most that relative amount are listed apart: such
# last-bit differences come from reordered arithmetic and must be accepted explicitly in the
# PR description. Exits with status 1 if any case differs beyond --rtol.

isdefined(@__MODULE__, :ParityFingerprint) || include(joinpath(@__DIR__, "fingerprint.jl"))
using .ParityFingerprint

function main(args)
    pos = [a for a in args if !startswith(a, "--")]
    opts = Dict(split(lstrip(a, '-'), '='; limit=2)[1] => split(a, '='; limit=2)[end] for a in args if startswith(a, "--"))
    length(pos) == 2 || error("usage: diff_tool.jl <reference dump(s)> <new dump(s)> [--rtol=x] [--maxshow=n] [--filter=regex]")
    rtol = parse(Float64, get(opts, "rtol", "0"))
    maxshow = parse(Int, get(opts, "maxshow", "20"))
    rx = Regex(get(opts, "filter", ".*"))
    a, b = pos
    pairs = if isfile(a) && isfile(b)
        [(basename(a), a, b)]
    else
        names = sort!(filter(f -> endswith(f, ".dump") && occursin(rx, f), union(readdir(a), readdir(b))))
        [(n, joinpath(a, n), joinpath(b, n)) for n in names]
    end
    bad = 0
    for (n, pa, pb) in pairs
        if !isfile(pa) || !isfile(pb)
            println("== ", n, ": only in ", isfile(pa) ? "reference" : "new"); bad += 1; continue
        end
        fa = read_dump(pa); fb = read_dump(pb)
        if isempty(compare_digests(digest(fa), digest(fb)))
            println("== ", n, ": identical"); continue
        end
        println("== ", n, ":")
        r = diff_fingerprints(fa, fb; rtol=rtol, maxshow=maxshow)
        beyond = r.missing + r.extra + r.structural + r.numeric > 0 || !r.unnamed_same || !r.objective_same || !r.extras_same
        beyond && (bad += 1)
        println("   => ", beyond ? "DIFFERENT" : "only differences within rtol=$(rtol)", "  ", r)
    end
    println(bad == 0 ? "\nno differences beyond rtol" : "\n$(bad) case(s) differ")
    bad == 0 || exit(1)
end

main(ARGS)
