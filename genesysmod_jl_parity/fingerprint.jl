"""
Canonical, order-independent fingerprint of a JuMP model.

The parity suite uses it to prove that a refactor leaves the built model unchanged: two
models are the same if every named constraint has the same sense, right-hand side and
coefficients, every variable has the same bounds and fixed value, and the objective is the
same. Rows and columns are compared by name, never by index, because the creation order
depends on hash-ordered sets.

Canonical form
- constraint: `sense <TAB> rhs <TAB> var*coef <TAB> ...`, terms sorted by variable name,
  zero coefficients dropped (JuMP keeps them), a non-zero function constant kept as `+const`.
- variable: `lb <TAB> ub <TAB> fixed <TAB> kind`, `-` when absent. `fix(force=true)` creates
  unnamed VariableIndex constraints; they are covered here, by variable name.
- numbers: exact round-trip text (`repr`), with -0.0 folded into 0.0.
"""
module ParityFingerprint

using JuMP
using SHA
using TOML

const MOI = JuMP.MOI

export Fingerprint, fingerprint, family, digest, write_digest, read_digest, compare_digests,
    write_dump, read_dump, diff_fingerprints, DigestDifference

struct Fingerprint
    constraints::Dict{String,String}      # name => canonical row
    unnamed::Dict{String,Int}             # canonical row => multiplicity, for unnamed rows
    variables::Dict{String,String}        # name => canonical bounds
    objective::String
    extras::Dict{String,String}           # e.g. "considered_duals" => sorted list
    duplicates::Vector{String}            # names seen twice (constraints "C:", variables "V:")
end

cnum(x::Real) = (y = Float64(x); y == 0 ? "0" : repr(y))

canon_set(s::MOI.EqualTo) = "==\t" * cnum(s.value)
canon_set(s::MOI.LessThan) = "<=\t" * cnum(s.upper)
canon_set(s::MOI.GreaterThan) = ">=\t" * cnum(s.lower)
canon_set(s::MOI.Interval) = "in\t" * cnum(s.lower) * "\t" * cnum(s.upper)
canon_set(s) = "set\t" * string(s)

function canon_terms(f::GenericAffExpr; drop=nothing, used=nothing)
    terms = Tuple{String,Float64}[]
    for (v, c) in f.terms
        c == 0 && continue
        drop === nothing || (v in drop && continue)
        used === nothing || push!(used, v)
        push!(terms, (name(v), c))
    end
    sort!(terms; by=first)
    parts = [string(n, "*", cnum(c)) for (n, c) in terms]
    f.constant == 0 || push!(parts, "+const*" * cnum(f.constant))
    return join(parts, "\t")
end
canon_terms(f::GenericQuadExpr; kw...) = "quad\t" * string(f)
canon_terms(f; kw...) = "func\t" * string(f)

# whether a row with no term left holds (0 is in its set)
empty_row_holds(s::MOI.EqualTo) = s.value == 0
empty_row_holds(s::MOI.LessThan) = 0 <= s.upper
empty_row_holds(s::MOI.GreaterThan) = 0 >= s.lower
empty_row_holds(s::MOI.Interval) = s.lower <= 0 <= s.upper
empty_row_holds(s) = false

function canon_variable(v::VariableRef)
    lb = has_lower_bound(v) ? cnum(lower_bound(v)) : "-"
    ub = has_upper_bound(v) ? cnum(upper_bound(v)) : "-"
    fx = is_fixed(v) ? cnum(fix_value(v)) : "-"
    kind = is_binary(v) ? "B" : (is_integer(v) ? "I" : "C")
    return string(lb, "\t", ub, "\t", fx, "\t", kind)
end

"""
    fingerprint(model; extras=Dict{String,String}(), reduce=false) -> Fingerprint

Canonicalise `model`. `extras` carries other outputs of the build that must not change,
such as the `considered_duals` returned by `genesysmod_equ` (pass them already as strings).

`reduce = true` canonicalises the LP the model stands for rather than the model as built, for
changes that stop creating columns a solver's presolve removes at once:
- a variable fixed at 0 is left out, and so are its terms in every row and in the objective;
- a variable with no non-zero coefficient in any row or the objective is left out;
- a row with no term left is left out if it holds at 0; one that fails stays, as a marker of an
  infeasible model.
Two models with equal reduced fingerprints are the same LP up to such columns and rows.
"""
function fingerprint(model::Model; extras::AbstractDict=Dict{String,String}(), reduce::Bool=false)
    drop = reduce ? Set(v for v in all_variables(model) if is_fixed(v) && fix_value(v) == 0) : nothing
    used = reduce ? Set{VariableRef}() : nothing
    constraints = Dict{String,String}()
    unnamed = Dict{String,Int}()
    duplicates = String[]
    for (F, S) in list_of_constraint_types(model)
        F == VariableRef && continue   # bounds, fixes, integrality: captured per variable
        for con in all_constraints(model, F, S)
            obj = constraint_object(con)
            terms = canon_terms(obj.func; drop=drop, used=used)
            reduce && isempty(terms) && empty_row_holds(obj.set) && continue
            row = canon_set(obj.set) * "\t" * terms
            nm = name(con)
            if isempty(nm)
                unnamed[row] = get(unnamed, row, 0) + 1
            elseif haskey(constraints, nm)
                push!(duplicates, "C:" * nm)
            else
                constraints[nm] = row
            end
        end
    end
    objterms = canon_terms(objective_function(model); drop=drop, used=used)
    variables = Dict{String,String}()
    for v in all_variables(model)
        reduce && (v in drop || !(v in used)) && continue
        nm = name(v)
        isempty(nm) && (nm = "<anonymous>#" * string(index(v).value))
        haskey(variables, nm) && push!(duplicates, "V:" * nm)
        variables[nm] = canon_variable(v)
    end
    objective = string(objective_sense(model)) * "\t" * objterms
    return Fingerprint(constraints, unnamed, variables, objective,
        Dict{String,String}(string(k) => string(v) for (k, v) in extras), sort!(duplicates))
end

"""
    family(name)

The constraint or variable family a name belongs to: the text before the first `|` or `[`.
Names without either (a few scenario-data and dispatch rows use underscores) are cut before
their trailing index tokens (all digits, or short upper-case region-like codes).
"""
function family(nm::AbstractString)
    i = findfirst(c -> c == '|' || c == '[', nm)
    i === nothing || return nm[1:prevind(nm, i)]
    tokens = split(nm, '_')
    while length(tokens) > 2 && occursin(r"^([0-9]+|[A-Z][A-Z0-9-]{0,5})$", tokens[end])
        pop!(tokens)
    end
    return join(tokens, "_")
end

sha_lines(lines) = bytes2hex(sha256(join(sort(lines), "\n")))

"""
    digest(fp::Fingerprint) -> Dict

Small, diffable summary: per-family row count and SHA-256 of the sorted canonical rows, for
constraints and variables, plus the objective and extras. Equal digests mean equal models.
"""
function digest(fp::Fingerprint)
    cgroups = Dict{String,Vector{String}}()
    for (n, row) in fp.constraints
        push!(get!(cgroups, family(n), String[]), n * "\t" * row)
    end
    for (row, k) in fp.unnamed
        push!(get!(cgroups, "<unnamed>", String[]), row * "\tx" * string(k))
    end
    vgroups = Dict{String,Vector{String}}()
    for (n, b) in fp.variables
        push!(get!(vgroups, family(n), String[]), n * "\t" * b)
    end
    grp(g) = Dict(k => Dict("count" => length(v), "sha" => sha_lines(v)) for (k, v) in g)
    return Dict(
        "summary" => Dict("constraints" => length(fp.constraints),
            "unnamed_constraints" => sum(values(fp.unnamed); init=0),
            "variables" => length(fp.variables),
            "constraint_families" => length(cgroups), "variable_families" => length(vgroups)),
        "constraints" => grp(cgroups),
        "variables" => grp(vgroups),
        "objective" => bytes2hex(sha256(fp.objective)),
        "extras" => Dict(k => bytes2hex(sha256(v)) for (k, v) in fp.extras),
        "duplicates" => fp.duplicates,
    )
end

write_digest(path, d::AbstractDict) = (mkpath(dirname(path)); open(io -> TOML.print(io, d; sorted=true), path, "w"))
read_digest(path) = TOML.parsefile(path)

struct DigestDifference
    section::String     # "constraints", "variables", "objective", "extras", "duplicates", "summary"
    key::String
    kind::Symbol        # :missing (only in reference), :extra (only in new), :count, :content
    reference::Any
    new::Any
end

Base.show(io::IO, d::DigestDifference) =
    print(io, d.section, " / ", d.key, ": ", d.kind, " (reference ", d.reference, ", new ", d.new, ")")

"""
    compare_digests(reference, new) -> Vector{DigestDifference}

Empty when the two digests are identical.
"""
function compare_digests(ref::AbstractDict, new::AbstractDict)
    diffs = DigestDifference[]
    for section in ("constraints", "variables")
        r = get(ref, section, Dict()); n = get(new, section, Dict())
        for k in sort!(collect(union(keys(r), keys(n))))
            if !haskey(n, k)
                push!(diffs, DigestDifference(section, k, :missing, r[k]["count"], nothing))
            elseif !haskey(r, k)
                push!(diffs, DigestDifference(section, k, :extra, nothing, n[k]["count"]))
            elseif r[k]["count"] != n[k]["count"]
                push!(diffs, DigestDifference(section, k, :count, r[k]["count"], n[k]["count"]))
            elseif r[k]["sha"] != n[k]["sha"]
                push!(diffs, DigestDifference(section, k, :content, first(r[k]["sha"], 12), first(n[k]["sha"], 12)))
            end
        end
    end
    get(ref, "objective", "") == get(new, "objective", "") ||
        push!(diffs, DigestDifference("objective", "objective", :content, first(ref["objective"], 12), first(new["objective"], 12)))
    re = get(ref, "extras", Dict()); ne = get(new, "extras", Dict())
    for k in sort!(collect(union(keys(re), keys(ne))))
        get(re, k, nothing) == get(ne, k, nothing) ||
            push!(diffs, DigestDifference("extras", k, :content, get(re, k, nothing), get(ne, k, nothing)))
    end
    get(ref, "duplicates", []) == get(new, "duplicates", []) ||
        push!(diffs, DigestDifference("duplicates", "names", :content, get(ref, "duplicates", []), get(new, "duplicates", [])))
    return diffs
end

# ---------------------------------------------------------------------------------------
# Full dumps and row-level diffs (for diagnosing a digest mismatch)

"""
    write_dump(path, fp)

Write every canonical row, sorted, one per line: `C name row`, `U row count`, `V name bounds`,
`O objective`, `X key value`. Tabs separate the fields.
"""
function write_dump(path, fp::Fingerprint)
    mkpath(dirname(path))
    lines = String[]
    for (n, r) in fp.constraints; push!(lines, "C\t" * n * "\t" * r); end
    for (r, k) in fp.unnamed; push!(lines, "U\t" * r * "\t" * string(k)); end
    for (n, b) in fp.variables; push!(lines, "V\t" * n * "\t" * b); end
    push!(lines, "O\t" * fp.objective)
    for (k, v) in fp.extras; push!(lines, "X\t" * k * "\t" * replace(v, "\n" => "\\n")); end
    sort!(lines)
    open(path, "w") do io
        for l in lines; println(io, l); end
    end
end

function read_dump(path)
    constraints = Dict{String,String}(); unnamed = Dict{String,Int}()
    variables = Dict{String,String}(); extras = Dict{String,String}(); objective = ""
    for l in eachline(path)
        tag, rest = l[1], l[3:end]
        if tag == 'C'
            n, r = split(rest, '\t'; limit=2); constraints[n] = r
        elseif tag == 'U'
            i = findlast('\t', rest); unnamed[rest[1:prevind(rest, i)]] = parse(Int, rest[nextind(rest, i):end])
        elseif tag == 'V'
            n, b = split(rest, '\t'; limit=2); variables[n] = b
        elseif tag == 'O'
            objective = rest
        elseif tag == 'X'
            k, v = split(rest, '\t'; limit=2); extras[k] = replace(v, "\\n" => "\n")
        end
    end
    return Fingerprint(constraints, unnamed, variables, objective, extras, String[])
end

# parse a canonical row into (sense, rhs values, Dict(var => coef))
function parse_row(row::AbstractString)
    f = split(row, '\t')
    sense = f[1]
    nr = sense == "in" ? 2 : 1
    rhs = [parse(Float64, x) for x in f[2:1+nr]]
    terms = Dict{String,Float64}()
    for t in f[2+nr:end]
        isempty(t) && continue
        i = findlast('*', t)
        terms[t[1:prevind(t, i)]] = parse(Float64, t[nextind(t, i):end])
    end
    return sense, rhs, terms
end

reldiff(a, b) = a == b ? 0.0 : abs(a - b) / max(abs(a), abs(b), eps())

"""
    diff_fingerprints(ref, new; rtol=0.0, maxshow=20, io=stdout) -> NamedTuple

Row-level comparison. Rows that differ only numerically by at most `rtol` (relative) are
counted as `near` and listed separately; with the default `rtol=0` every difference counts.
Returns counts of missing, extra, structural, numeric and near rows.
"""
function diff_fingerprints(ref::Fingerprint, new::Fingerprint; rtol=0.0, maxshow=20, io=stdout)
    missing_c = setdiff(keys(ref.constraints), keys(new.constraints))
    extra_c = setdiff(keys(new.constraints), keys(ref.constraints))
    structural = String[]; numeric = Tuple{String,Float64}[]; near = Tuple{String,Float64}[]
    for n in intersect(keys(ref.constraints), keys(new.constraints))
        a = ref.constraints[n]; b = new.constraints[n]
        a == b && continue
        sa, ra, ta = parse_row(a); sb, rb, tb = parse_row(b)
        if sa != sb || length(ra) != length(rb) || Set(keys(ta)) != Set(keys(tb))
            push!(structural, n)
        else
            d = maximum(vcat([reldiff(x, y) for (x, y) in zip(ra, rb)], [reldiff(ta[k], tb[k]) for k in keys(ta)]); init=0.0)
            d <= rtol ? push!(near, (n, d)) : push!(numeric, (n, d))
        end
    end
    missing_v = setdiff(keys(ref.variables), keys(new.variables))
    extra_v = setdiff(keys(new.variables), keys(ref.variables))
    changed_v = [n for n in intersect(keys(ref.variables), keys(new.variables)) if ref.variables[n] != new.variables[n]]
    unnamed_same = ref.unnamed == new.unnamed
    objective_same = ref.objective == new.objective
    extras_same = ref.extras == new.extras

    show_list(title, xs) = begin
        isempty(xs) && return
        println(io, "  ", title, " (", length(xs), "):")
        for x in first(sort!(collect(xs)), maxshow); println(io, "    ", x); end
    end
    show_list("constraints only in reference", missing_c)
    show_list("constraints only in new", extra_c)
    show_list("constraints with different structure", structural)
    show_list("constraints with numeric differences > rtol", [string(n, "  rel=", d) for (n, d) in numeric])
    show_list("constraints with differences <= rtol (accept explicitly)", [string(n, "  rel=", d) for (n, d) in near])
    show_list("variables only in reference", missing_v)
    show_list("variables only in new", extra_v)
    show_list("variables with different bounds/fix", [string(n, ": ", ref.variables[n], " -> ", new.variables[n]) for n in changed_v])
    unnamed_same || println(io, "  unnamed constraints differ")
    objective_same || println(io, "  objective differs")
    extras_same || println(io, "  extras differ: ", [k for k in union(keys(ref.extras), keys(new.extras)) if get(ref.extras, k, nothing) != get(new.extras, k, nothing)])

    return (missing=length(missing_c) + length(missing_v), extra=length(extra_c) + length(extra_v),
        structural=length(structural), numeric=length(numeric) + length(changed_v), near=length(near),
        unnamed_same=unnamed_same, objective_same=objective_same, extras_same=extras_same)
end

end # module
