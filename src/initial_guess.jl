"""
Key of an `@init` specification.

It is either the name written on the left-hand side (`x`, `x₁`, `u`, `tf`), or, for an
indexed left-hand side, the pair `(name, index)`: `(:x, 1)` for `x[1]`, `(:x, 1:2)` for
`x[1:2]`. A name is passed to `CTModels` as it is. An indexed key is resolved to component
names when the generated code runs, with [`__init_component_keys`](@ref), since only the
model knows them: with `x = (r, v) ∈ R², state`, `x[1]` is `r`.

See also: [`__init_key`](@ref), [`__init_namedtuple`](@ref)
"""
const InitKey = Union{Symbol,Tuple{Symbol,Union{Int,UnitRange{Int}}}}

"""
$(TYPEDSIGNATURES)

Read the index of an indexed `@init` left-hand side, after alias substitution.

Only literal indices are accepted, because the index is read when `@init` expands: an
alias such as `i = 2` is substituted before, but a value known only at run time is not.

# Arguments

- `i`: the index expression, `2` in `x[2]` or `:(1:2)` in `x[1:2]`.

# Returns

- `Int`: for an integer literal.
- `UnitRange{Int}`: for a range `a:b` of integer literals with `a ≤ b`.
- `Nothing`: for any other form: `end`, a step range `a:s:b`, an empty range, a name
  that is not an alias, a non-integer literal.

# Example

```julia-repl
julia> CTParser.__init_index(2)
2

julia> CTParser.__init_index(:(1:3))
1:3

julia> CTParser.__init_index(:end) === nothing
true
```
"""
function __init_index(i)
    i isa Integer && return Int(i)
    if i isa Expr && i.head == :call && length(i.args) == 3 && i.args[1] == :(:)
        a, b = i.args[2], i.args[3]
        (a isa Integer && b isa Integer && a ≤ b) && return Int(a):Int(b)
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Return the [`InitKey`](@ref) of an `@init` left-hand side.

# Arguments

- `lhs`: the left-hand side before `:=` or `(arg) :=`, after alias substitution.

# Returns

- `Symbol`: the name itself, when `lhs` is a `Symbol`.
- `Tuple{Symbol,Union{Int,UnitRange{Int}}}`: `(name, index)` for `name[i]` or
  `name[a:b]`, with the index read by [`__init_index`](@ref).

# Throws

- `CTBase.ParsingError`: for an unsupported index (`x[end]`, `x[1:2:3]`, `x[i]` with `i`
  not an alias) or any other left-hand side (`x[1, 2]`, `x[1][2]`, `(q + v)`). `@init`
  re-emits it with the line of the block.

# Example

```julia-repl
julia> CTParser.__init_key(:x₁)
:x₁

julia> CTParser.__init_key(:(x[1:2]))
(:x, 1:2)
```
"""
function __init_key(lhs)::InitKey
    lhs isa Symbol && return lhs
    if lhs isa Expr && lhs.head == :ref && length(lhs.args) == 2 && lhs.args[1] isa Symbol
        idx = __init_index(lhs.args[2])
        isnothing(idx) && throw(
            ERR.ParsingError(
                "Unsupported index in @init: $lhs";
                suggestion="The index must be an integer literal or a range a:b of integer literals; an alias such as i = 2 is substituted first",
            ),
        )
        return (lhs.args[1], idx)
    end
    return throw(
        ERR.ParsingError(
            "Unsupported left-hand side in @init: $lhs";
            suggestion="Accepted forms: x, x[i] and x[i:j], followed by := or by (arg) :=",
        ),
    )
end

"""
$(TYPEDSIGNATURES)

Format an [`InitKey`](@ref) as it is written in the `@init` block.

Used in the log string (`log = true`) and in error messages.

# Arguments

- `key`: a name, or a `(name, index)` pair.

# Returns

- `String`: `"x"`, `"x[1]"` or `"x[1:2]"`.
"""
__init_key_string(key::Symbol) = string(key)
__init_key_string(key::Tuple) = string(key[1], "[", key[2], "]")

"""
$(TYPEDSIGNATURES)

Resolve the indexed `@init` key `name[idx]` to component names of `ocp`.

It is called by the code `@init` generates, when it runs, because the component names are
stored in the model and `@init` only receives the symbol `ocp`. `name` must be the name of
the state, the control or the variable. For a one-dimensional component, the only
component name is the name itself, so `x[1]` on a scalar state resolves to the block key
`x`, as `x[1]` is an alias of `x` in `@def`.

This function maps a (name, index) pair to components. It is meant to be shared with
`@def` once both macros resolve names through the same symbol table
([#289](https://github.com/control-toolbox/CTParser.jl/issues/289)).

# Arguments

- `ocp`: the optimal control problem, built with `@def`.
- `name::Symbol`: the name before the brackets, `x` in `x[1]`.
- `idx::Union{Int,UnitRange{Int}}`: the index or the range.

# Returns

- `Vector{Symbol}`: the component names, one per index: `[:x₁]` for `x[1]`, `[:r, :v]` for
  `x[1:2]` with `x = (r, v) ∈ R², state`.

# Throws

- `CTBase.IncorrectArgument`: `name` is not the state, control or variable name of `ocp`
  (a component label such as `x₁` cannot be indexed), or `idx` is not within the dimension.

See also: [`__init_namedtuple`](@ref)
"""
function __init_component_keys(ocp, name::Symbol, idx::Union{Int,UnitRange{Int}})
    pref = FUN
    blocks = (
        (pref.state_name(ocp), pref.state_components(ocp)),
        (pref.control_name(ocp), pref.control_components(ocp)),
        (pref.variable_name(ocp), pref.variable_components(ocp)),
    )
    for (bname, comps) in blocks
        (isempty(comps) || Symbol(bname) != name) && continue
        n = length(comps)
        if !(first(idx) ≥ 1 && last(idx) ≤ n)
            throw(
                ERR.IncorrectArgument(
                    "Index out of range in @init: $name[$idx]";
                    got="index $idx",
                    expected="an index or a range within 1:$n",
                    suggestion="$name has dimension $n",
                    context="@init indexed left-hand side",
                ),
            )
        end
        return Symbol.(comps[idx isa Int ? (idx:idx) : idx])
    end
    names = [String(b[1]) for b in blocks if !isempty(b[2])]
    return throw(
        ERR.IncorrectArgument(
            "Unknown name in @init: $name[$idx]";
            got=String(name),
            expected="one of " * join(names, ", "),
            suggestion="Index the state, the control or the variable by its name, or use a component label",
            context="@init indexed left-hand side",
        ),
    )
end

"""
$(TYPEDSIGNATURES)

Split the value of an `@init` specification on a range of components, one value per component.

A function of time `f` gives `t -> f(t)[k]`, which evaluates `f` once per component; a
constant `c` gives `c[k]`. A time grid `(T, X)` on a range is not supported: the layout of
`X` (matrix or vector of vectors, by rows or by columns) would have to be guessed.

# Arguments

- `val`: the value of the specification, as computed by the generated code.
- `n::Int`: the length of the range.
- `temporal::Bool`: whether the specification is written `lhs(arg) := rhs`; a temporal
  value that is not a function is a time grid.
- `key`: the [`InitKey`](@ref), for error messages.

# Returns

- `Vector{Any}`: the `n` values.

# Throws

- `CTBase.PreconditionError`: the value is a time grid (a range combined with a grid).
- `CTBase.IncorrectArgument`: the value is a constant whose length is not `n`.
"""
function __init_split(val, n::Int, temporal::Bool, key)
    lhs = __init_key_string(key)
    if val isa Function
        return Any[t -> val(t)[k] for k in 1:n]
    elseif temporal
        throw(
            ERR.PreconditionError(
                "Time grid on a range of components in @init: $lhs(T) := data";
                reason="a range is split per component, and the layout of grid data for part of a block is not defined",
                suggestion="Give one line per component ($(key[1])[i](T) := ...), or initialise the whole block ($(key[1])(T) := ...)",
                context="@init indexed left-hand side",
            ),
        )
    elseif length(val) != n
        throw(
            ERR.IncorrectArgument(
                "Wrong number of values in @init: $lhs";
                got="$(length(val)) value(s)",
                expected="$n value(s)",
                suggestion="Give one value per component of $lhs",
                context="@init indexed left-hand side",
            ),
        )
    end
    return Any[val[k] for k in 1:n]
end

"""
$(TYPEDSIGNATURES)

Build the `NamedTuple` passed to `build_initial_guess` when an `@init` block has an indexed key.

Without an indexed key, `@init` writes the `NamedTuple` when it expands. With one, the
keys are only known when the generated code runs: names are kept, indexed keys are resolved
with [`__init_component_keys`](@ref), and range values are split with
[`__init_split`](@ref). Two specifications that resolve to the same component, such as
`x[1]` and `x₁`, are rejected here, since `@init` cannot see that they are the same.
Mixing a component with its whole block (`x[1]` and `x`) is rejected by `CTModels`.

# Arguments

- `ocp`: the optimal control problem, built with `@def`.
- `entries...`: one `(key, value, temporal)` tuple per specification, in the order of the
  block, where `key` is an [`InitKey`](@ref) and `temporal` says whether the
  specification is written `lhs(arg) := rhs`.

# Returns

- `NamedTuple`: one field per component or block name, in the order of the block.

# Throws

- `CTBase.PreconditionError`: two specifications initialise the same component.
- `CTBase.IncorrectArgument`, `CTBase.PreconditionError`: an indexed key cannot be
  resolved or split (see [`__init_component_keys`](@ref) and [`__init_split`](@ref)).
"""
function __init_namedtuple(ocp, entries...)
    keys = Symbol[]
    vals = Any[]
    sources = String[]
    for (key, val, temporal) in entries
        ks, vs = if key isa Symbol
            [key], Any[val]
        elseif key[2] isa Int
            __init_component_keys(ocp, key[1], key[2]), Any[val]
        else
            __init_component_keys(ocp, key[1], key[2]),
            __init_split(val, length(key[2]), temporal, key)
        end
        for (k, v) in zip(ks, vs)
            j = findfirst(==(k), keys)
            if !isnothing(j)
                throw(
                    ERR.PreconditionError(
                        "Component initialised twice in @init: $k";
                        reason="$(sources[j]) and $(__init_key_string(key)) both name the component $k",
                        suggestion="Remove one of the two specifications",
                        context="@init indexed left-hand side",
                    ),
                )
            end
            push!(keys, k)
            push!(vals, v)
            push!(sources, __init_key_string(key))
        end
    end
    return NamedTuple{Tuple(keys)}(Tuple(vals))
end

"""
$(TYPEDSIGNATURES)

Generate runtime code for a temporal specification `lhs(arg) := rhs`.

This function produces the Julia expression that will be evaluated at runtime
to determine whether the specification represents a time-dependent function
or a time grid, based on whether `arg` matches `time_name(ocp)`.

# Arguments

- `pref::Module`: module providing `time_name` (interpolated into the
  generated code, so it resolves where `@init` is defined — see `FUN`).
- `ocp`: symbolic OCP variable passed from the macro.
- `arg`: argument used in the specification (e.g. `:t`, `:s`, or a literal array after alias expansion).
- `rhs`: right-hand side expression.
- `arg_in_rhs::Bool`: whether `arg` appears in `rhs` (computed at parse-time via `has`).

# Returns

- `val_sym::Symbol`: generated symbol to store the computed value.
- `code::Expr`: expression block to insert in the generated code.

# Notes

When `arg` is not a Symbol (e.g., a literal array after alias expansion like
`[0.0, 0.5, 1.0]`), it is always treated as a time grid specification.

When `arg` is a Symbol and `arg_in_rhs` is `true`, the specification is definitely
a time-dependent function, so we validate that `arg == Symbol(time_name(ocp))` and
throw an error if not. When `arg_in_rhs` is `false`, we generate a runtime conditional
that checks whether `arg` matches the time name to decide between a constant
function or a time grid.
"""
function __gen_temporal_value(pref, ocp, arg, rhs, arg_in_rhs)
    val_sym = __symgen(:init_val)

    # Early return: if arg is not a Symbol (e.g., literal array after alias expansion),
    # it's always a grid specification
    if !(arg isa Symbol)
        code = :($val_sym = ($arg, $rhs))
        return val_sym, code
    end

    arg_quoted = QuoteNode(arg)

    if arg_in_rhs
        # arg appears in rhs → must be a time-dependent function
        # Validate at runtime that arg matches time_name(ocp)
        e_pref = ERR
        code = quote
            let _expected = Symbol($pref.time_name($ocp))
                if $arg_quoted != _expected
                    throw(
                        $e_pref.IncorrectArgument(
                            "Incorrect time variable in @init: " * string($arg_quoted);
                            got=string($arg_quoted),
                            expected=string(_expected) * " (the time name of the problem)",
                            suggestion="Use " *
                                       string(_expected) *
                                       " instead of " *
                                       string($arg_quoted) *
                                       " in your @init block",
                            context="@init time-dependent specification",
                        ),
                    )
                end
            end
            $val_sym = $arg -> $rhs
        end
    else
        # arg does NOT appear in rhs → ambiguous
        # Runtime check: if arg matches time_name → constant function, else → grid
        code = quote
            $val_sym = if Symbol($pref.time_name($ocp)) == $arg_quoted
                $arg -> $rhs          # constant time function
            else
                ($arg, $rhs)          # time grid
            end
        end
    end

    return val_sym, code
end

"""
$(TYPEDSIGNATURES)

Generate runtime code for a single initialisation specification.

This function dispatches based on the specification kind (`:constant` or
`:temporal`) and delegates to the appropriate code generator.

# Arguments

- `pref::Module`: module providing the backend (see `FUN`).
- `ocp`: symbolic OCP variable.
- `spec::Tuple`: specification tuple, either `(:constant, rhs)` or
  `(:temporal, arg, rhs, arg_in_rhs)`.

# Returns

- `val_sym::Symbol`: generated symbol to store the value.
- `code::Expr`: expression to insert in the generated code.
"""
function __gen_spec_value(pref, ocp, spec)
    # _collect_init_specs only produces the kinds :constant and :temporal
    if spec[1] == :constant
        rhs = spec[2]
        val_sym = __symgen(:init_val)
        code = :($val_sym = $rhs)
        return val_sym, code
    end
    arg, rhs, arg_in_rhs = spec[2], spec[3], spec[4]
    return __gen_temporal_value(pref, ocp, arg, rhs, arg_in_rhs)
end

"""
$(TYPEDSIGNATURES)

Format a single initialisation specification for logging.

This function produces a human-readable string representation of a
specification, used when `log = true` is passed to `@init`.

# Arguments

- `key`: the [`InitKey`](@ref): a name (`:u`, `:x`) or a `(name, index)` pair.
- `spec::Tuple`: specification tuple.

# Returns

- `String`: formatted string like `"u = t -> sin(t)"`, `"x = 1.0"` or `"x[1] = t -> t"`.
"""
function __log_spec(key, spec)
    kind = spec[1]
    if kind == :constant
        rhs = spec[2]
        rhs_str = if rhs isa Expr
            sprint(Base.show_unquoted, Base.remove_linenums!(deepcopy(rhs)))
        else
            sprint(show, rhs)
        end
        return string(__init_key_string(key), " = ", rhs_str)
    elseif kind == :temporal
        arg, rhs = spec[2], spec[3]
        rhs_clean = if rhs isa Expr
            Base.remove_linenums!(deepcopy(rhs))
        else
            rhs
        end
        rhs_str = sprint(Base.show_unquoted, rhs_clean)

        # If arg is not a Symbol (e.g., literal array after alias expansion),
        # format as grid specification
        if arg isa Symbol
            return string(__init_key_string(key), " = ", arg, " -> ", rhs_str)
        else
            arg_str = sprint(Base.show_unquoted, arg)
            return string(__init_key_string(key), " = (", arg_str, ", ", rhs_str, ")")
        end
    else
        return string(__init_key_string(key), " = ???")
    end
end

"""
$(TYPEDSIGNATURES)

Internal helper that parses the body of an `@init` block.

The function walks through the expression `ex` and splits it into

- *alias statements* of the form `lhs = rhs`, which are stored in a dictionary
  and substituted into subsequent statements at parse-time using `subs`;
- *initialisation specifications* of the form `lhs := rhs` or
  `lhs(arg) := rhs`, which are converted into structured specification
  tuples after alias and cross-spec expansion.

The left-hand side of a specification is a name (`x`, `x₁`, `tf`) or an indexed name
(`x[1]`, `x[1:2]`), read by [`__init_key`](@ref). A left-hand side written twice (same
key, whatever the form `:=` or `(arg) :=`) is rejected here. Two different keys that name
the same component (`x[1]` and `x₁`) can only be detected when the generated code runs,
by [`__init_namedtuple`](@ref).

For expressions of the form `lhs(arg) := rhs`, this function uses `has(rhs, arg)`
to determine whether `arg` appears in the right-hand side. This information
is stored in the specification tuple and used later to generate appropriate
runtime code that distinguishes time-dependent functions from time grids.

Alias substitution happens before each statement is matched, enabling
time-dependent aliases like `phi = 2π * t` and accumulated aliases like
`a = t; s = a`.

After each specification is matched, its (pattern, rhs) pair is stored
for *cross-spec substitution*: subsequent specifications can reference
previous ones in their right-hand side. Substitution is applied on the
RHS only (post-matching) to avoid corrupting the LHS. The already-substituted
RHS is stored, so transitive references are resolved automatically.

All combinations are supported:
- temporal → temporal: `q(t) := sin(t); v(t) := 1.0 + q(t)`
- constant → temporal: `c := 0.1; v(t) := c + sin(t)`
- constant → constant: `a := 1.0; b := a + 2.0`
- indexed: `x[1](t) := sin(t); x[2](t) := 1 + x[1](t)`

Order matters: a spec can only reference specs that appear before it. The substitution is
syntactic: a reference is replaced only if it is written as the earlier left-hand side,
so `x[1](t)` does not refer to an earlier `x₁(t) := …`.

# Arguments

- `ex::Any`: expression or block coming from the body of `@init`.
- `lnum::Int`: line number for error reporting.
- `line_str::String`: line string for error reporting.

# Returns

- `keys::Vector{InitKey}`: keys of the specifications, in the order of the block: names
  (e.g. `:q`, `:v`, `:u`, `:tf`) or `(name, index)` pairs (see [`InitKey`](@ref)).
- `specs::Vector{Tuple}`: specification tuples, either `(:constant, rhs)`
  for constant values or `(:temporal, arg, rhs, arg_in_rhs)` for temporal
  specifications where `arg_in_rhs` indicates whether `arg` appears in `rhs`.

# Throws

- `CTBase.ParsingError`: for an unrecognised statement, an alias whose left-hand side is not
  a name, an unsupported left-hand side or index, or a left-hand side written twice.
  `@init` re-emits it with the line of the block; any other exception is a parser bug and
  propagates as it is.
"""
function _collect_init_specs(ex, lnum::Int, line_str::String)
    aliases = OrderedCollections.OrderedDict{Union{Symbol,Expr},Any}()
    spec_subs = Tuple{Any,Any}[]   # substitution list: (pattern, rhs) for cross-spec references
    keys = InitKey[]               # keys of the NamedTuple (q, v, x, u, tf, ...) or indexed keys
    specs = Tuple[]                # specification tuples

    # Same key written twice (x[1] twice, x(t) and x, ...): rejected at expansion time.
    # Two keys naming the same component in different ways (x[1] and x₁) are only known
    # to be the same when the generated code runs.
    function push_key!(key, lhs)
        key in keys && throw(
            ERR.ParsingError(
                "Duplicate left-hand side in @init: $lhs is initialised more than once";
                suggestion="Remove one of the specifications of $lhs",
            ),
        )
        return push!(keys, key)
    end

    stmts = if ex isa Expr && ex.head == :block
        ex.args
    else
        Any[ex]
    end

    for st in stmts
        st isa LineNumberNode && continue

        # Substitute all known aliases before matching
        for a in Base.keys(aliases)
            st = subs(st, a, aliases[a])
        end

        @match st begin
            # Alias: store for future substitution
            :($lhs = $rhs) => begin
                lhs isa Symbol || throw(
                    ERR.ParsingError(
                        "Unsupported alias left-hand side in @init: $lhs";
                        suggestion="An alias is name = expression; for a specification, write $lhs := ...",
                    ),
                )
                aliases[lhs] = rhs
            end

            # Forms q(arg) := rhs
            # After alias expansion, arg may be a Symbol or an Expr (literal grid)
            :($lhs($arg) := $rhs) => begin
                key = __init_key(lhs)

                # Apply cross-spec substitutions on rhs only (post-matching)
                for (pattern, replacement) in spec_subs
                    rhs = subs(rhs, pattern, replacement)
                end

                # Check if arg appears in rhs using has() from utils.jl
                # Note: if arg is not a Symbol (e.g., after alias expansion to a literal array),
                # has() will return false, which is correct for grid specifications
                arg_in_rhs = (arg isa Symbol) && has(rhs, arg)

                push_key!(key, lhs)
                push!(specs, (:temporal, arg, rhs, arg_in_rhs))

                # Store for cross-spec substitution in subsequent specs
                push!(spec_subs, (Expr(:call, lhs, arg), rhs))
            end

            # Constant / variable form: lhs := rhs
            :($lhs := $rhs) => begin
                key = __init_key(lhs)

                # Apply cross-spec substitutions on rhs only (post-matching)
                for (pattern, replacement) in spec_subs
                    rhs = subs(rhs, pattern, replacement)
                end

                push_key!(key, lhs)
                push!(specs, (:constant, rhs))

                # Store for cross-spec substitution in subsequent specs
                push!(spec_subs, (lhs, rhs))
            end

            # Fallback: strict mode - reject unrecognized statements
            _ => begin
                throw(
                    ERR.ParsingError(
                        "Unrecognized statement in @init block: $st";
                        suggestion="Only alias assignments (a = expr) and specifications (lhs := rhs or lhs(arg) := rhs) are allowed",
                    ),
                )
            end
        end
    end

    return keys, specs
end

"""
$(TYPEDSIGNATURES)

Lowering function used by `@init` to build the expanded code.

Given an optimal control problem `ocp` and the body `e` of an `@init`
block, this function collects the initialisation specifications, builds
an appropriate `NamedTuple` expression and constructs the call to
`build_initial_guess` / `validate_initial_guess` on `CTModels` (the module
is interpolated into the generated code — see `FUN`).

The `NamedTuple` is written at expansion time when every key is a name. When a key is
indexed (`x[1]`), the generated code calls [`__init_namedtuple`](@ref) instead, which
resolves the keys against the model when it runs. Blocks without an indexed key therefore
generate the same code as before indexed keys existed.

It also produces a compact string representation of the specification,
used for optional logging when `log = true` is requested at the
macro level.

# Arguments

- `ocp`: symbolic optimal control problem built with `@def`.
- `e`: expression corresponding to the body of the `@init` block.
- `lnum::Int`: line number for error reporting.
- `line_str::String`: line string for error reporting.

# Returns

- `log_str::String`: human-readable `NamedTuple`-like description of
  the specification.
- `code_expr::Expr`: block of Julia code that builds and validates the
  initial guess when executed.
"""
function init_fun(ocp, e, lnum::Int, line_str::String)
    keys, specs = _collect_init_specs(e, lnum, line_str)
    pref = FUN

    # If there is no init specification, delegate to build_initial_guess/validate_initial_guess
    if isempty(keys)
        build_call = :($pref.build_initial_guess($ocp, ()))
        validate_call = :($pref.validate_initial_guess($ocp, $build_call))
        code_expr = validate_call
        log_str = "()"
        return log_str, code_expr
    end

    # Generate runtime code for each specification
    body_stmts = Any[]

    val_syms = Symbol[]
    for spec in specs
        val_sym, code = __gen_spec_value(pref, ocp, spec)
        push!(val_syms, val_sym)
        push!(body_stmts, code)
    end

    # Build the NamedTuple with the generated value symbols. Without indexed keys, the keys
    # are known at expansion time; otherwise they are resolved against the model at run time.
    nt_expr = if all(k -> k isa Symbol, keys)
        key_nodes = [QuoteNode(k) for k in keys]
        keys_tuple = Expr(:tuple, key_nodes...)
        vals_tuple = Expr(:tuple, val_syms...)
        :(NamedTuple{$keys_tuple}($vals_tuple))
    else
        entries = [
            Expr(:tuple, k isa Symbol ? QuoteNode(k) : k, v, s[1] == :temporal) for
            (k, v, s) in zip(keys, val_syms, specs)
        ]
        :($__init_namedtuple($ocp, $(entries...)))
    end

    build_call = :($pref.build_initial_guess($ocp, $nt_expr))
    validate_call = :($pref.validate_initial_guess($ocp, $build_call))
    push!(body_stmts, validate_call)
    code_expr = Expr(:block, body_stmts...)

    # Build log string using __log_spec helper
    pairs_str = [__log_spec(k, s) for (k, s) in zip(keys, specs)]
    log_str = if length(pairs_str) == 1
        string("(", pairs_str[1], ",)")
    else
        string("(", join(pairs_str, ", "), ")")
    end

    return log_str, code_expr
end

"""
    @init ocp begin
        ...
    end

Build an initial guess object for an optimal control problem from a small
initialisation DSL.

The block following `@init` is interpreted as a collection of assignment
rules for the state, control and variable components of an optimal control
problem, using a compact syntax of the form

```julia
q(t) := sin(t)     # time-dependent function
x(T) := X          # time grid and associated samples
u := 0.1           # constant value
a = 1.0           # ordinary Julia alias (not part of the initial guess)
v(t) := a         # time-dependent function using the alias above
```

The left-hand side is the name of a block (`x`, `u`, the variable), the label of a
component (`x₁`, or `q` with `x = (q, v) ∈ R², state`), or, as in `@def`, an indexed
block: `x[1](t) := …`, `x[2] := …`, `x[1](T) := …`, `x[1:2](t) := …`, `x[1:2] := …`. The
index is an integer literal or a range `a:b` of integer literals, after alias
substitution. An indexed left-hand side is resolved to component names when the
generated code runs, since only the model knows them. A range is split per component;
a time grid on a range is not supported.

A specification can refer to an earlier one in its right-hand side, written as the
earlier left-hand side: `x[1](t)` refers to `x[1](t) := …`, not to `x₁(t) := …`.

A left-hand side written twice is a `CTBase.ParsingError`, detected at expansion time;
two left-hand sides naming the same component (`x[1]` and `x₁`) are a
`CTBase.PreconditionError`, and an out-of-range index or an unknown name a
`CTBase.IncorrectArgument`, detected when the generated code runs.

The macro itself only rewrites this DSL into a `NamedTuple`-based
representation. All dimensional checks, interpretation of aliases and
construction of the concrete initial guess object are delegated to
`CTModels`, via `build_initial_guess` and `validate_initial_guess`.

An optional keyword-like trailing argument controls logging:

```julia
ig = @init ocp begin
    u(t) := t
end log = true
```

When `log = true`, the macro additionally prints a human-readable
`NamedTuple`-like representation of the specification.

# Arguments

- `ocp`: symbolic optimal control problem built with `@def`.
- `begin ... end`: block containing the initialisation DSL.
- `log`: optional Boolean keyword (default `false`) enabling textual
  logging of the parsed specification.

# Returns

- `AbstractInitialGuess`: initial guess
  object produced by `CTModels`.

# Throws

- `CTBase.ParsingError`: detected at expansion time, for an unrecognised statement, an
  unsupported left-hand side or index, a left-hand side written twice, or a trailing
  argument other than `log = …`.
- `CTBase.IncorrectArgument`: when the generated code runs, for a time variable that is not
  the time name of the problem, an indexed left-hand side that cannot be resolved
  (unknown name, index out of range), a constant of the wrong length on a range, and any
  inconsistency `CTModels` detects (dimension, block mixed with components).
- `CTBase.PreconditionError`: when the generated code runs, for two specifications of the
  same component (`x[1]` and `x₁`) and for a time grid on a range.

See the developer page "The `@init` macro" for the design.

# Example

```julia-repl
julia> using CTParser

julia> ocp = @def begin
           t ∈ [0, 1], time
           x ∈ R, state
           u ∈ R, control
           ẋ(t) == u(t)
           x(0) == 0
           x(1) == 0
           ∫(0.5u(t)^2) → min
       end

julia> ig = @init ocp begin
           u(t) := t
       end

julia> ig isa CTModels.AbstractInitialGuess
true
```
"""
macro init(ocp, e, rest...)
    src = __source__
    lnum = src.line
    line_str = sprint(show, e)

    # Optional trailing keyword-like argument: @init ocp begin ... end log = true
    log_expr = :(false)
    if length(rest) == 1
        opt = rest[1]
        if opt isa Expr && opt.head == :(=) && opt.args[1] == :log
            log_expr = opt.args[2]
        else
            throw_expr = CTParser.__throw(
                "Unsupported trailing argument in @init. Use `log = true` or `log = false`.",
                lnum,
                line_str,
            )
            return esc(throw_expr)
        end
    elseif length(rest) > 1
        throw_expr = CTParser.__throw(
            "Too many trailing arguments in @init. Only a single `log = ...` keyword is supported.",
            lnum,
            line_str,
        )
        return esc(throw_expr)
    end

    log_str, code = try
        init_fun(ocp, e, lnum, line_str)
    catch err
        # A ParsingError raised while reading the block is re-emitted with the line of the
        # block, and thrown when the generated code runs. Any other exception is a bug of
        # the parser and propagates as it is.
        if err isa ERR.ParsingError
            throw_expr = CTParser.__throw(err.msg, lnum, line_str; suggestion=err.suggestion)
            return esc(throw_expr)
        else
            rethrow()
        end
    end

    # When log is true, print the NamedTuple-like string corresponding to the DSL
    logged_code = :(
        begin
            if $log_expr
                println($log_str)
            end
            $code
        end
    )

    wrapped = CTParser.__wrap(logged_code, lnum, line_str)
    return esc(wrapped)
end
