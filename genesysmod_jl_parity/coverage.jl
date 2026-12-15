# Coverage gates of the parity suite: the cases must generate every constraint family that the
# source can generate, and use every variable family, so "extensive" is measured.
#
# Constraint families come from the literal start of every `base_name="..."` in src/ (the text
# before the first `|` or `$(`), so a new constraint family without a case makes the gate fail.

module ParityCoverage

using JuMP

using TOML

export source_prefixes, CoverageTally, tally!, report, uncovered, save_tally, merge_tallies

"""
    source_prefixes(srcdir) -> Vector{String}

Literal prefixes of all constraint names in the source files under `srcdir`.
"""
function source_prefixes(srcdir)
    prefixes = Set{String}()
    for (root, _, files) in walkdir(srcdir), f in files
        endswith(f, ".jl") || continue
        inblock = false
        for line in eachline(joinpath(root, f))
            # skip commented-out code: `#` lines and `#= ... =#` blocks
            s = lstrip(line)
            if inblock
                occursin("=#", s) && (inblock = false)
                continue
            elseif startswith(s, "#=")
                inblock = !occursin("=#", s[3:end]); continue
            elseif startswith(s, "#")
                continue
            end
            code = (i = findfirst('#', s); i === nothing ? s : s[1:prevind(s, i)])
            for m in eachmatch(r"base_name\s*=\s*\"([^\"$|]+)", code)
                push!(prefixes, m.captures[1])
            end
        end
    end
    return sort!(collect(prefixes))
end

mutable struct CoverageTally
    prefixes::Vector{String}
    hit_prefixes::Dict{String,Vector{String}}        # prefix => cases that generated it
    declared_variables::Set{String}                  # variable families seen in any model
    used_variables::Dict{String,Vector{String}}      # variable family => cases with a nonzero coefficient
    unmatched_rows::Set{String}                      # row families that match no source prefix
end
CoverageTally(prefixes) = CoverageTally(prefixes, Dict(), Set(), Dict(), Set())

varfamily(v) = (n = name(v); i = findfirst('[', n); i === nothing ? n : n[1:prevind(n, i)])
rowfamily(n) = (i = findfirst(c -> c == '|' || c == '[', n); i === nothing ? n : n[1:prevind(n, i)])

"""
    tally!(t, casename, model)

Record which constraint prefixes and variable families `model` exercises.
"""
function tally!(t::CoverageTally, casename::String, model::Model)
    seen_rows = Dict{String,String}()     # row family => one full name
    used = Set{String}()
    for (F, S) in list_of_constraint_types(model)
        F == VariableRef && continue
        for con in all_constraints(model, F, S)
            n = name(con)
            isempty(n) || get!(seen_rows, rowfamily(n), n)
            f = constraint_object(con).func
            if f isa GenericAffExpr
                for (v, c) in f.terms
                    c == 0 || push!(used, varfamily(v))
                end
            end
        end
    end
    obj = objective_function(model)
    if obj isa GenericAffExpr
        for (v, c) in obj.terms
            c == 0 || push!(used, varfamily(v))
        end
    end
    for v in all_variables(model)
        push!(t.declared_variables, varfamily(v))
    end
    for u in used
        push!(get!(t.used_variables, u, String[]), casename)
    end
    for (fam, example) in seen_rows
        matched = false
        for p in t.prefixes
            if startswith(example, p)
                push!(get!(t.hit_prefixes, p, String[]), casename); matched = true
            end
        end
        matched || push!(t.unmatched_rows, fam)
    end
    return t
end

"""
    uncovered(t; allow=String[]) -> (prefixes, variables)

Constraint prefixes no case generated, and declared variable families no case used, minus
the explicit allow-list.
"""
function uncovered(t::CoverageTally; allow=String[])
    ps = [p for p in t.prefixes if !haskey(t.hit_prefixes, p) && !(p in allow)]
    vs = sort!([v for v in t.declared_variables if !haskey(t.used_variables, v) && !(v in allow)])
    return ps, vs
end

"""
    save_tally(path, t) / merge_tallies(paths) -> CoverageTally

CI runs the cases in shards; each shard saves its tally and a final job merges them, so the
coverage gate holds over the whole matrix.
"""
function save_tally(path, t::CoverageTally)
    mkpath(dirname(path))
    d = Dict("prefixes" => t.prefixes, "hit_prefixes" => t.hit_prefixes,
        "declared_variables" => sort!(collect(t.declared_variables)), "used_variables" => t.used_variables,
        "unmatched_rows" => sort!(collect(t.unmatched_rows)))
    open(io -> TOML.print(io, d; sorted=true), path, "w")
end

function merge_tallies(paths)
    t = nothing
    for p in paths
        d = TOML.parsefile(p)
        t === nothing && (t = CoverageTally(String.(d["prefixes"])))
        String.(d["prefixes"]) == t.prefixes || error("coverage tallies come from different sources: $(p)")
        for (k, v) in d["hit_prefixes"]; append!(get!(t.hit_prefixes, k, String[]), String.(v)); end
        for (k, v) in d["used_variables"]; append!(get!(t.used_variables, k, String[]), String.(v)); end
        union!(t.declared_variables, String.(d["declared_variables"]))
        union!(t.unmatched_rows, String.(d["unmatched_rows"]))
    end
    t === nothing && error("no coverage tallies given")
    return t
end

function report(io::IO, t::CoverageTally; allow=String[])
    ps, vs = uncovered(t; allow=allow)
    np = length(t.prefixes); nh = count(p -> haskey(t.hit_prefixes, p), t.prefixes)
    println(io, "constraint families: ", nh, " of ", np, " source prefixes generated (",
        round(100 * nh / max(np, 1); digits=1), "%)")
    isempty(ps) || println(io, "  not generated by any case: ", join(ps, ", "))
    nv = length(t.declared_variables); nu = nv - count(v -> !haskey(t.used_variables, v), t.declared_variables)
    println(io, "variable families: ", nu, " of ", nv, " used with a nonzero coefficient")
    isempty(vs) || println(io, "  never used: ", join(vs, ", "))
    isempty(t.unmatched_rows) || println(io, "  row families with no source prefix (check the extraction): ",
        join(sort!(collect(t.unmatched_rows)), ", "))
    return ps, vs
end

end # module
