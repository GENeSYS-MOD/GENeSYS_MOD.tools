# Pairwise (2-way) covering arrays for the parity matrices.
#
# Every pair of levels of every two dimensions appears in at least one row. Greedy (AETG-like):
# each new row starts from an uncovered pair and fills the other dimensions with the level that
# covers most new pairs; the best of several candidates is kept. The result is committed as a
# CSV next to the cases, because random streams may change between Julia versions and the case
# list must not: regenerate it only on purpose (`write_pairwise_csv`).

module ParityPairwise

using Random

export covering_array, write_pairwise_csv, read_pairwise_csv

"""
    covering_array(dims; seed=1, candidates=40, forbidden=(row)->false) -> Vector{Dict{String,String}}

`dims` is a vector of `name => levels` (levels as strings). `forbidden(row)` rejects partial or
complete rows that must not be generated (e.g. combinations the model cannot build); pairs that
only occur in forbidden rows are reported and skipped.
"""
function covering_array(dims::Vector{<:Pair}; seed=1, candidates=40, forbidden=(row) -> false)
    rng = MersenneTwister(seed)
    names = [String(first(d)) for d in dims]
    levels = [String.(last(d)) for d in dims]
    k = length(names)
    uncovered = Set{NTuple{4,Int}}()          # (i, a, j, b) with i < j
    for i in 1:k, j in i+1:k, a in eachindex(levels[i]), b in eachindex(levels[j])
        push!(uncovered, (i, a, j, b))
    end
    rows = Vector{Vector{Int}}()
    asdict(r) = Dict(names[d] => levels[d][r[d]] for d in 1:k if r[d] != 0)
    newpairs(r) = count(p -> r[p[1]] == p[2] && r[p[3]] == p[4], uncovered)
    skipped = NTuple{4,Int}[]
    while !isempty(uncovered)
        best = Int[]; bestgain = 0
        pool = sort!(collect(uncovered))
        starts = length(pool) <= candidates ? collect(eachindex(pool)) : rand(rng, eachindex(pool), candidates)
        for s in starts
            (i, a, j, b) = pool[s]
            r = zeros(Int, k); r[i] = a; r[j] = b
            forbidden(asdict(r)) && continue
            for d in shuffle(rng, setdiff(1:k, (i, j)))
                gains = Int[]
                for l in eachindex(levels[d])
                    r[d] = l
                    push!(gains, forbidden(asdict(r)) ? -1 :
                        count(p -> (p[1] == d && r[p[3]] == p[4] && p[2] == l && r[p[3]] != 0) ||
                                   (p[3] == d && r[p[1]] == p[2] && p[4] == l && r[p[1]] != 0), uncovered))
                end
                m = maximum(gains)
                choices = findall(==(m), gains)
                r[d] = m < 0 ? 0 : choices[rand(rng, eachindex(choices))]
                r[d] == 0 && break
            end
            any(==(0), r) && continue
            g = newpairs(r)
            g > bestgain && (best = copy(r); bestgain = g)
        end
        if bestgain == 0
            # the remaining pairs cannot be placed in an allowed row: report and stop
            append!(skipped, uncovered); empty!(uncovered); break
        end
        push!(rows, best)
        filter!(p -> !(best[p[1]] == p[2] && best[p[3]] == p[4]), uncovered)
    end
    isempty(skipped) || @warn "pairs only possible in forbidden rows, not covered" [
        (names[i], levels[i][a], names[j], levels[j][b]) for (i, a, j, b) in skipped]
    return [Dict(names[d] => levels[d][r[d]] for d in 1:k) for r in rows]
end

function write_pairwise_csv(path, rows, names)
    open(path, "w") do io
        println(io, join(names, ","))
        for r in rows
            println(io, join([r[n] for n in names], ","))
        end
    end
end

function read_pairwise_csv(path)
    lines = readlines(path)
    names = split(lines[1], ',')
    return [Dict(String(n) => String(v) for (n, v) in zip(names, split(l, ','))) for l in lines[2:end] if !isempty(l)]
end

end # module
