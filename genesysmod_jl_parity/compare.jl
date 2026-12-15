# Build the parity models with two versions of GENeSYSMOD.jl and report what changed.
#
#   julia compare.jl --repo=<GENeSYSMOD.jl checkout> --base=<git ref> [--head=<git ref>]
#                    [--strict] [--detail[=n]] [--tier=1|2] [--filter=<regex>] [--enforce-coverage]
#                    [--shuffle=<seed>] [--solve=cplex|highs] [--heavy] [--packages=CPLEX,...]
#                    [--cache=<dir>] [--reduce]
#
# --reduce compares the LPs rather than the models as built: columns fixed at 0, columns with no
# coefficient anywhere and rows left empty are taken out on both sides first (see `fingerprint`).
# Use it for changes that stop creating such columns; its reference digests are cached apart.
#
# Without --head, the head side is the working tree of --repo, uncommitted changes included.
#
# 1. The base commit is exported to the cache (a temporary git index; the repository's own
#    index and working tree are not touched) with its own Julia environment.
# 2. With the base code: the fixtures (once per base commit) and the reference digest of every
#    selected case that has none yet. Both are cached, so a later comparison against the same
#    base only builds the head side.
# 3. With the head code, in an environment with the same package versions as the base: every
#    selected case is built and compared with its reference digest (runparity.jl check).
# 4. --detail: for the first n differing cases (default 5), full dumps on both sides and a
#    row-level diff (diff_tool.jl).
# 5. --solve: the solve tier (solvetier.jl) on both sides, with that solver.
#
# Differences are reported, and the exit status is 0, unless --strict is given (refactors,
# performance work, clean-ups: every model must be identical). The cache defaults to
# $GENESYSMOD_PARITY_CACHE or ~/.genesysmod-parity.
#
# GENeSYSMOD loads PythonCall. The suite never calls Python, so JULIA_CONDAPKG_BACKEND
# defaults to Null here; then JULIA_PYTHONCALL_EXE must name an existing Python executable.

using TOML

const TOOL = @__DIR__
const DEPS = ["JuMP", "HiGHS", "Ipopt", "SHA", "TOML", "Test", "Printf", "Random", "Logging"]
const GENESYSMOD_UUID = "9f3a37f9-d498-4265-a124-3ae3e9ff3acf"
const PASS = ["tier", "filter", "enforce-coverage", "shuffle", "reduce"]   # options handed to runparity.jl

function parse_opts(args)
    opts = Dict{String,String}()
    for a in args
        startswith(a, "--") || error("unexpected argument $(a); see the header of compare.jl")
        k, v = occursin('=', a) ? split(a[3:end], '='; limit=2) : (a[3:end], "true")
        opts[k] = v
    end
    return opts
end

stamp(msg) = (println("[compare ", Libc.strftime("%H:%M:%S", time()), "] ", msg); flush(stdout))
julia_cmd(env, args...) = `$(Base.julia_cmd()) --startup-file=no --project=$(env) $(collect(args))`
passthrough(opts) = [v == "true" ? "--$(k)" : "--$(k)=$(v)" for (k, v) in opts if k in PASS]
gitread(repo, args...) = readchomp(`git -C $(repo) $(collect(args))`)

# the tree of commit `sha` written to `dir`, through a temporary index
function export_commit(repo, sha, dir)
    isfile(joinpath(dir, ".exported")) && return dir
    rm(dir; force=true, recursive=true); mkpath(dir)
    index = tempname()
    try
        withenv("GIT_INDEX_FILE" => index) do
            run(`git -C $(repo) read-tree $(sha)`)
            run(`git -C $(repo) --work-tree=$(dir) checkout-index -a -f`)
        end
    finally
        rm(index; force=true)
    end
    touch(joinpath(dir, ".exported"))
    return dir
end

# an environment that develops `pkg`: fresh for the base, with the base's versions for the head
function make_env(env, pkg; like=nothing, extra=String[])
    mkpath(env)
    if like === nothing
        isfile(joinpath(env, "Manifest.toml")) && return env
        code = "using Pkg; Pkg.develop(path=$(repr(pkg))); Pkg.add($(repr(vcat(DEPS, extra)))); Pkg.instantiate()"
    else
        for f in ("Project.toml", "Manifest.toml")
            d = TOML.parsefile(joinpath(like, f))
            if f == "Manifest.toml"
                for e in d["deps"]["GENeSYSMOD"]; e["path"] = pkg; end
            elseif haskey(d, "sources") && haskey(d["sources"], "GENeSYSMOD")
                d["sources"]["GENeSYSMOD"]["path"] = pkg
            end
            open(io -> TOML.print(io, d), joinpath(env, f), "w")
        end
        # keeps every version the head's own dependencies allow (Pkg.resolve preserves them)
        code = "using Pkg; Pkg.resolve(); Pkg.instantiate()"
    end
    stamp("environment $(env)")
    run(julia_cmd(env, "-e", code))
    return env
end

# run a runparity.jl step; its output goes to the terminal and to `log`; returns (ok, lines)
function runparity(env, fixtures, log, args...; echo=true)
    cmd = setenv(julia_cmd(env, joinpath(TOOL, "runparity.jl"), args...),
        merge(ENV, Dict("PARITY_FIXTURES" => fixtures)))
    lines = String[]
    proc = open(pipeline(ignorestatus(cmd); stderr=stderr), "r")
    open(log, "a") do lio
        for l in eachline(proc)
            echo && println(l); println(lio, l); push!(lines, l)
        end
    end
    wait(proc)
    return success(proc), lines
end

function failed_cases(lines)
    i = findlast(l -> startswith(l, "PARITY FAILED"), lines)
    i === nothing && return String[]
    names = strip.(split(split(lines[i], "cases: "; limit=2)[end], ", "))
    return unique([first(split(n, " ")) for n in names if n != "<coverage>"])
end

function main(args)
    opts = parse_opts(args)
    haskey(opts, "repo") && haskey(opts, "base") || error("--repo and --base are required; see the header of compare.jl")
    haskey(ENV, "JULIA_CONDAPKG_BACKEND") || (ENV["JULIA_CONDAPKG_BACKEND"] = "Null")
    repo = abspath(opts["repo"])
    cache = abspath(get(opts, "cache", get(ENV, "GENESYSMOD_PARITY_CACHE", joinpath(homedir(), ".genesysmod-parity"))))
    extra = haskey(opts, "packages") ? String.(split(opts["packages"], ',')) : String[]
    haskey(opts, "solve") && opts["solve"] == "cplex" && !("CPLEX" in extra) && push!(extra, "CPLEX")

    base = gitread(repo, "rev-parse", "--verify", opts["base"] * "^{commit}")
    bdir = joinpath(cache, first(base, 12) * (isempty(extra) ? "" : "+" * join(sort(extra), "+")))
    stamp("base $(opts["base"]) = $(first(base, 12)), cache $(bdir)")
    bsrc = export_commit(repo, base, joinpath(bdir, "src"))
    benv = make_env(joinpath(bdir, "env"), bsrc; extra=extra)
    fixtures = joinpath(bdir, "fixtures"); refs = joinpath(bdir, haskey(opts, "reduce") ? "reference-reduced" : "reference")
    runs = joinpath(cache, "runs"); mkpath(runs)
    log = joinpath(runs, Libc.strftime("%Y%m%d-%H%M%S", time()) * ".log")
    stamp("full output also in $(log)")

    if !isfile(joinpath(fixtures, ".complete"))
        stamp("fixtures, with the base code")
        rm(fixtures; force=true, recursive=true)
        ok, _ = runparity(benv, fixtures, log, "fixtures")
        ok || error("making the fixtures with the base code failed; see $(log)")
        touch(joinpath(fixtures, ".complete"))
    end
    stamp("reference digests, with the base code (only the missing ones)")
    runparity(benv, fixtures, log, "reference", "--reference=$(refs)", "--missing-only", "--quiet", passthrough(opts)...)
    _, listed = runparity(benv, fixtures, log, "check", "--list", passthrough(opts)...; echo=false)
    names = [first(split(l)) for l in listed if occursin(r"^\S+\s+(investment|dispatch|power) tier \d", l)]
    isempty(names) && error("no case selected; see $(log)")
    missing_refs = [n for n in names if !isfile(joinpath(refs, n * ".toml"))]
    isempty(missing_refs) || error("no reference digest for $(join(missing_refs, ", ")); see $(log)")

    if haskey(opts, "head")
        head = gitread(repo, "rev-parse", "--verify", opts["head"] * "^{commit}")
        hdir = joinpath(cache, first(head, 12) * "-head")
        hsrc = export_commit(repo, head, joinpath(hdir, "src"))
        stamp("head $(opts["head"]) = $(first(head, 12))")
    else
        hdir = joinpath(cache, "worktree-" * string(hash(repo); base=16))
        hsrc = repo
        stamp("head: the working tree of $(repo)")
    end
    henv = make_env(joinpath(hdir, "env-" * first(base, 12)), hsrc; like=benv)

    stamp("building the head models and comparing them with the base digests")
    same, lines = runparity(henv, fixtures, log, "check", "--reference=$(refs)", "--quiet", passthrough(opts)...)
    bad = failed_cases(lines)

    if !same && haskey(opts, "detail") && !isempty(bad)
        n = opts["detail"] == "true" ? 5 : parse(Int, opts["detail"])
        sel = first(bad, n)
        stamp("row-level diff of $(join(sel, ", "))")
        d = mktempdir(); filt = "--filter=^(" * join(sel, "|") * ")\$"
        runparity(benv, fixtures, log, "reference", "--reference=$(joinpath(d, "r"))", "--dumps=$(joinpath(d, "A"))", "--quiet", filt)
        runparity(henv, fixtures, log, "check", "--reference=$(joinpath(d, "r"))", "--dumps=$(joinpath(d, "B"))", "--quiet", filt)
        run(ignorestatus(julia_cmd(benv, joinpath(TOOL, "diff_tool.jl"), joinpath(d, "A"), joinpath(d, "B"), "--rtol=1e-12")))
    end

    solved = true
    if haskey(opts, "solve")
        sv = "--solver=" * opts["solve"]; heavy = haskey(opts, "heavy") ? ["--heavy"] : String[]
        filt = haskey(opts, "filter") ? ["--filter=" * opts["filter"]] : String[]
        if !isdir(joinpath(refs, "solve"))
            stamp("solve tier, base")
            runparity(benv, fixtures, log, "solve-reference", "--reference=$(refs)", sv, heavy..., filt...)
        end
        stamp("solve tier, head")
        solved, _ = runparity(henv, fixtures, log, "solve-check", "--reference=$(refs)", sv, heavy..., filt...)
    end

    println()
    if same && solved
        stamp("IDENTICAL: every selected model of the head equals the base's")
    else
        stamp("DIFFERENT: " * (isempty(bad) ? "see above" : join(bad, ", ")) * (solved ? "" : "; solve tier differs"))
        stamp(haskey(opts, "strict") ? "--strict: failing" : "reported only (no --strict): check that only the intended families changed")
        haskey(opts, "strict") && exit(1)
    end
end

main(ARGS)
