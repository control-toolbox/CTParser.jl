# onepass
# todo:
# - add tests to compare runs of exa with scalar vs vec dynamics
#
# - as_range / as_vector for rg / lb, ub could be done here in p_constraint when calling constraint!
# - cannot call solve if problem not fully defined (dynamics not defined...)
# - doc: explain projections wrt to t0, tf, t; (...x1...x2...)(t) -> ...gensym1...gensym2... (most internal first)
# - additional checks: when generating functions (constraints, dynamics, costs), there should not be any x or u left
#   (but the user might indeed do so); meaning that has(ee, x/u/t) must be false (postcondition)
# - tests exceptions (parsing and semantics/runtime)
# - add assert for pre/post conditions and invariants
# - add tests on ParsingError + run time errors (wrapped in try ... catch's - use string to be precise)
# - currently "t ∈ [ 0+0, 1 ], time" is allowed, and compels to declare "x(0+0) == ..."
# - exa: generated function forbids to use kwarg names (grid_size...) in expressions; could either (i) replace such names in the user code (e.g. prefixing by a gensym...), but not so readable; (ii) throw an explicit error ("grid_size etc. are reserved names")
# - exa: x = ExaModels.variable($p_ocp, $n / 1:$n...) ?
# - exa: what about expressions with x(t), not indexed but used as a scalar? should be x[:, ...] in ExaModels? does it occur (sum(x(t)...))

"""
$(TYPEDEF)

**Fields**

"""
@with_kw mutable struct ParsingInfo
    v::Symbol = __symgen(:unset) # not nothing as, if unset, this name is still used in function args
    t::Union{Symbol,Nothing} = nothing
    t0::Union{Real,Symbol,Expr,Nothing} = nothing
    tf::Union{Real,Symbol,Expr,Nothing} = nothing
    x::Union{Symbol,Nothing} = nothing
    u::Union{Symbol,Nothing} = nothing
    dim_v::Union{Integer,Symbol,Expr,Nothing} = nothing
    dim_x::Union{Integer,Symbol,Expr,Nothing} = nothing
    dim_u::Union{Integer,Symbol,Expr,Nothing} = nothing
    is_autonomous::Bool = true
    criterion::Union{Symbol,Nothing} = nothing # :min or :max
    aliases::OrderedDict{Union{Symbol,Expr},Union{Real,Symbol,Expr}} = __init_aliases() # Dict ordered by Symbols *and Expr* just for scalar variable / state / control
    lnum::Int = 0
    line::String = ""
    expr::Any = nothing # the current statement as written, see `__as_written`
    dt::Symbol = __symgen(:dt)
    is_global_dyn::Bool = false
    is_coord_dyn::Bool = false
    dyn_coords::Vector{Int64} = Int64[]
    dyn_con::Union{Symbol,Nothing} = nothing
    l_v::Symbol = __symgen(:l_v)
    u_v::Symbol = __symgen(:u_v)
    box_v::Expr = :(LineNumberNode(0, "box constraints: variable"))
    l_x::Symbol = __symgen(:l_x)
    u_x::Symbol = __symgen(:u_x)
    box_x::Expr = :(LineNumberNode(0, "box constraints: state"))
    l_u::Symbol = __symgen(:l_u)
    u_u::Symbol = __symgen(:u_u)
    box_u::Expr = :(LineNumberNode(0, "box constraints: control"))
end

"""
$(TYPEDSIGNATURES)

Initialise the dictionary of textual aliases for the parser.

This includes mappings such as `R₁`, `R₂`, … for powers of `R`, and
ASCII fallbacks like `<=` → `≤`, `>=` → `≥`, `=>` → `→`, etc.
"""
__init_aliases(; max_dim=20) = begin
    al = OrderedDict{Symbol,Union{Real,Symbol,Expr}}()
    for i in 1:max_dim
        al[Symbol(:R, CTBase.ctupperscripts(i))] = :(R^$i)
    end
    al[:<=] = :≤
    al[:>=] = :≥
    al[:derivative] = :∂
    al[:integral] = :∫
    al[:(=>)] = :→
    al[:in] = :∈
    return al
end

"""
$(TYPEDSIGNATURES)

Helper to build a static `ParsingError` expression.

This is used for syntactic and semantic errors detected at macro
expansion time. It formats the message with line information and wraps
it in a `throw(ParsingError(...))` expression qualified on `ERR` (`CTBase`).
The message is `"Line n: <line>\n<mess>"`: it starts with `Line`, without a leading
newline, so that `CTBase` displays no blank line before it.

The optional `suggestion` keyword says how to fix the error; it is stored in the
`suggestion` field of the `ParsingError`.
"""
function __throw(mess, n, line; suggestion=nothing)
    e_pref = ERR
    info = string("Line ", n, ": ", line, "\n", mess)
    isnothing(suggestion) && return :(throw($e_pref.ParsingError($info)))
    return :(throw($e_pref.ParsingError($info; suggestion=$suggestion)))
end

"""
$(TYPEDSIGNATURES)

Wrap a block of generated code with selective line-aware error reporting.

The returned expression executes `e` inside a `try/catch` block. Structured
`CTBase.CTException` values are rethrown unchanged because they already carry
their own diagnostic information; other exceptions are preceded by the
originating line number and source text before being rethrown.
"""
__wrap(e, n, line) = begin
    ct_exception = CTBase.CTException
    return quote
        try
            $e
        catch err
            if !(err isa $ct_exception)
                println("Line ", $n, ": ", $line)
            end
            rethrow()
        end
    end
end

"""
$(TYPEDSIGNATURES)

Build the code that writes the value of `e` into the output array `r` of a generated
function (dynamics, boundary or path constraint).

When `e` is a vector literal without splat, `[e₁, e₂, …]`, the generated code evaluates the
`n` entries into local variables, checks that `r` has `n` entries, then assigns them one by
one: the temporary vector that `@views r[:] .= [e₁, e₂, …]` allocates at every call is
avoided. The entries are evaluated before any assignment, so the result is the same when `r`
shares memory with an input. Any other expression is broadcast, as before.
"""
function __fill(r, e)
    if e isa Expr &&
        e.head == :vect &&
        !isempty(e.args) &&
        !any(a -> a isa Expr && a.head in (:..., :parameters, :kw, :(=)), e.args)
        n = length(e.args)
        vals = [__symgen(:val) for _ in 1:n]
        evals = [:($(vals[i]) = @views $(e.args[i])) for i in 1:n]
        sets = [:($r[$i] = $(vals[i])) for i in 1:n]
        msg = "the output of the generated function has $n entries, not "
        return quote
            $(evals...)
            length($r) == $n || throw(DimensionMismatch($msg * string(length($r))))
            $(sets...)
        end
    end
    return :(@views $r[:] .= $e)
end

"""
$(TYPEDSIGNATURES)

Render a tuple of symbols as the human-readable list `":a, :b or :c"` used in the
`expected` field of generated errors.
"""
function _or_list(syms)
    items = string.(":", syms)
    length(items) == 1 && return items[1]
    return string(join(items[1:(end - 1)], ", "), " or ", items[end])
end

"""
Numerical schemes accepted by the `:exa` backend. Their aliases, `EXA_SCHEME_ALIASES`,
are accepted too but not advertised. Keep in sync with the `scheme` branches of
`p_dynamics_exa!`, `p_dynamics_coord_exa!` and `p_lagrange_exa!`.
"""
const EXA_SCHEMES = (:euler, :euler_implicit, :midpoint, :trapeze)

"""
Aliases of the `:exa` schemes, resolved to their canonical name (`EXA_SCHEMES`) at the
top of the generated model builder, so the `scheme` branches only know canonical names.
`:euler_explicit` and `:euler_forward` (aliases of `:euler`) and `:euler_backward`
(alias of `:euler_implicit`) are the names the `:adnlp` modeler of CTDirect accepts;
`:euler_b` and `:trapezoidal` are deprecated.
"""
const EXA_SCHEME_ALIASES = (
    euler_explicit=:euler,
    euler_forward=:euler,
    euler_backward=:euler_implicit,
    euler_b=:euler_implicit,
    trapezoidal=:trapeze,
)

"""
$(TYPEDSIGNATURES)

Build the run-time check that the bounds `e1` and `e3` of a constraint have matching
lengths, and, unless `rg` is `nothing`, that they also match the length of the
constrained range `rg`.

The check is emitted into generated code because the bounds are only known at build
time. It throws a `PreconditionError` whose `context` names the originating `@def` line
(`n: line`): `__wrap` does not print that line for structured exceptions, so the
exception must carry it.
"""
function _bound_length_check(e1, e3, rg, n, line)
    e_pref = ERR
    context = string("line ", n, ": ", line)
    if isnothing(rg)
        return :(
            length($e1) == length($e3) || throw(
                $e_pref.PreconditionError(
                    "lower and upper bounds have different lengths";
                    reason=string(
                        "lower bound has length ",
                        length($e1),
                        ", upper bound has length ",
                        length($e3),
                    ),
                    suggestion="give both bounds the same length",
                    context=($context),
                ),
            )
        )
    end
    return :(
        length($e1) == length($e3) == length($rg) || throw(
            $e_pref.PreconditionError(
                "bound lengths do not match the constrained range";
                reason=string(
                    "lower bound has length ",
                    length($e1),
                    ", upper bound has length ",
                    length($e3),
                    ", range has length ",
                    length($rg),
                ),
                suggestion="give both bounds the same length as the range",
                context=($context),
            ),
        )
    )
end

"""
$(TYPEDSIGNATURES)

Build the run-time error raised by generated `:exa` code when the `scheme` keyword is
not one of `EXA_SCHEMES`.

No source line is attached: the scheme is chosen when the model is built, not on a
line of the `@def` block.
"""
function _unknown_scheme_error()
    e_pref = ERR
    return :(throw(
        $e_pref.IncorrectArgument(
            "unknown numerical scheme";
            got=string(scheme),
            expected=$(_or_list(EXA_SCHEMES)),
            suggestion="pass one of the supported schemes to the :exa backend",
            context="scheme keyword of the :exa model builder",
        ),
    ))
end

# Main code

"""
$(TYPEDSIGNATURES)

Parse the expression `e` and update the `ParsingInfo` structure `p`.

The aliases are substituted in a single pass, in the order in which they were defined
(`p.aliases` is ordered). This is enough because the right-hand side of an alias is itself
parsed, hence expanded with the aliases known at that point: an alias value never contains
an alias defined before it, and a name used before it is defined is substituted by the
later alias since the later keys come after in the pass. See the tests "aliases defined
from other aliases".

# Example
```julia
parse!(p, :p_ocp, :(v ∈ R, variable))
```
"""
function parse!(p, p_ocp, e; log=false, backend=__default_parsing_backend())
    #
    p.lnum = p.lnum + 1
    p.expr = e
    p.line = string(__as_written(e))
    __is_equation_with_assign(e) && return __throw_equation_with_assign(p, e)
    __is_alias_redefinition(p, e) && return __throw_alias_redefinition(p, e)
    for a in keys(p.aliases)
        e = subs(e, a, p.aliases[a])
    end
    #
    @match e begin
        # PRAGMA
        :(PRAGMA($e)) => p_pragma!(p, p_ocp, e; log, backend)
        # aliases
        :($a = $e1) => @match e1 begin
            :(($names) ∈ R^$q, variable) =>
                p_variable!(p, p_ocp, a, q; components_names=names, log, backend)
            :([$names] ∈ R^$q, variable) =>
                p_variable!(p, p_ocp, a, q; components_names=names, log, backend)
            :(($names) ∈ R^$n, state) =>
                p_state!(p, p_ocp, a, n; components_names=names, log, backend)
            :([$names] ∈ R^$n, state) =>
                p_state!(p, p_ocp, a, n; components_names=names, log, backend)
            :(($names) ∈ R^$m, control) =>
                p_control!(p, p_ocp, a, m; components_names=names, log, backend)
            :([$names] ∈ R^$m, control) =>
                p_control!(p, p_ocp, a, m; components_names=names, log, backend)
            _ => if __is_malformed_declaration(e1)
                __throw_malformed_declaration(p, a, e1)
            else
                p_alias!(p, p_ocp, a, e1; log, backend) # alias
            end # alias
        end
        # variable                    
        :($v ∈ R^$q, variable) => p_variable!(p, p_ocp, v, q; log, backend)
        :($v ∈ R, variable) => p_variable!(p, p_ocp, v, 1; log, backend)
        # time                        
        :($t ∈ [$t0, $tf], time) => p_time!(p, p_ocp, t, t0, tf; log, backend)
        # state                       
        :($x ∈ R^$n, state) => p_state!(p, p_ocp, x, n; log, backend)
        :($x ∈ R, state) => p_state!(p, p_ocp, x, 1; log, backend)
        # control                     
        :($u ∈ R^$m, control) => p_control!(p, p_ocp, u, m; log, backend)
        :($u ∈ R, control) => p_control!(p, p_ocp, u, 1; log, backend)
        # dynamics                    
        :(∂($x[$i])($t) == $e1) => p_dynamics_coord!(p, p_ocp, x, i, t, e1; log, backend) # must be filtered before ∂($x)($t) pattern
        :(∂($x[$i])($t) == $e1, $label) =>
            p_dynamics_coord!(p, p_ocp, x, i, t, e1, label; log, backend)
        :(∂($x)($t) == $e1) => p_dynamics!(p, p_ocp, x, t, e1; log, backend)
        :(∂($x)($t) == $e1, $label) => p_dynamics!(p, p_ocp, x, t, e1, label; log, backend)
        # constraints                 
        :($e1 == $e2) => p_constraint!(p, p_ocp, e2, e1, e2; log, backend)
        :($e1 == $e2, $label) => p_constraint!(p, p_ocp, e2, e1, e2, label; log, backend)
        :($e1 ≤ $e2 ≤ $e3) => p_constraint!(p, p_ocp, e1, e2, e3; log, backend)
        :($e1 ≤ $e2 ≤ $e3, $label) =>
            p_constraint!(p, p_ocp, e1, e2, e3, label; log, backend)
        :($e2 ≤ $e3) => p_constraint!(p, p_ocp, nothing, e2, e3; log, backend)
        :($e2 ≤ $e3, $label) =>
            p_constraint!(p, p_ocp, nothing, e2, e3, label; log, backend)
        :($e3 ≥ $e2 ≥ $e1) => p_constraint!(p, p_ocp, e1, e2, e3; log, backend)
        :($e3 ≥ $e2 ≥ $e1, $label) =>
            p_constraint!(p, p_ocp, e1, e2, e3, label; log, backend)
        :($e2 ≥ $e1) => p_constraint!(p, p_ocp, e1, e2, nothing; log, backend)
        :($e2 ≥ $e1, $label) =>
            p_constraint!(p, p_ocp, e1, e2, nothing, label; log, backend)
        # lagrange cost
        :(∫($e1) → min) => p_lagrange!(p, p_ocp, e1, :min; log, backend)
        :(-∫($e1) → min) => p_lagrange!(p, p_ocp, :(-$e1), :min; log, backend)
        :($e1 * ∫($e2) → min) => if has(e1, p.t) # this test (and those similar below) is here to allow reduction to p_lagrange! standard call
            (return __throw("time $(p.t) must not appear in $e1", p.lnum, p.line))
        else
            p_lagrange!(p, p_ocp, :($e1 * $e2), :min; log, backend)
        end
        :(∫($e1) → max) => p_lagrange!(p, p_ocp, e1, :max; log, backend)
        :(-∫($e1) → max) => p_lagrange!(p, p_ocp, :(-$e1), :max; log, backend)
        :($e1 * ∫($e2) → max) => if has(e1, p.t)
            (return __throw("time $(p.t) must not appear in $e1", p.lnum, p.line))
        else
            p_lagrange!(p, p_ocp, :($e1 * $e2), :max; log, backend)
        end
        # bolza cost
        :($e1 + ∫($e2) → min) => p_bolza!(p, p_ocp, e1, e2, :min; log, backend)
        :($e1 + $e2 * ∫($e3) → min) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, e1, :($e2 * $e3), :min; log, backend)
        end
        :($e1 - ∫($e2) → min) => p_bolza!(p, p_ocp, e1, :(-$e2), :min; log, backend)
        :($e1 - $e2 * ∫($e3) → min) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, e1, :(-$e2 * $e3), :min; log, backend)
        end
        :($e1 + ∫($e2) → max) => p_bolza!(p, p_ocp, e1, e2, :max; log, backend)
        :($e1 + $e2 * ∫($e3) → max) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, e1, :($e2 * $e3), :max; log, backend)
        end
        :($e1 - ∫($e2) → max) => p_bolza!(p, p_ocp, e1, :(-$e2), :max; log, backend)
        :($e1 - $e2 * ∫($e3) → max) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, e1, :(-$e2 * $e3), :max; log, backend)
        end
        :(∫($e2) + $e1 → min) => p_bolza!(p, p_ocp, e1, e2, :min; log, backend)
        :($e2 * ∫($e3) + $e1 → min) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, e1, :($e2 * $e3), :min; log, backend)
        end
        :(∫($e2) - $e1 → min) => p_bolza!(p, p_ocp, :(-$e1), e2, :min; log, backend)
        :($e2 * ∫($e3) - $e1 → min) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, :(-$e1), :($e2 * $e3), :min; log, backend)
        end
        :(∫($e2) + $e1 → max) => p_bolza!(p, p_ocp, e1, e2, :max; log, backend)
        :($e2 * ∫($e3) + $e1 → max) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, e1, :($e2 * $e3), :max; log, backend)
        end
        :(∫($e2) - $e1 → max) => p_bolza!(p, p_ocp, :(-$e1), e2, :max; log, backend)
        :($e2 * ∫($e3) - $e1 → max) => if has(e2, p.t)
            (return __throw("time $(p.t) must not appear in $e2", p.lnum, p.line))
        else
            p_bolza!(p, p_ocp, :(-$e1), :($e2 * $e3), :max; log, backend)
        end
        # mayer cost
        :($e1 → min) => p_mayer!(p, p_ocp, e1, :min; log, backend)
        :($e1 → max) => p_mayer!(p, p_ocp, e1, :max; log, backend)
        #
        _ => begin
            if e isa LineNumberNode
                p.lnum = p.lnum - 1
                e
            elseif e isa Expr && e.head == :block
                p.lnum = p.lnum - 1
                Expr(:block, map(e -> parse!(p, p_ocp, e; log, backend), e.args)...)
                # !!! assumes that map is done sequentially for side effects on p
            else
                return __throw("unknown syntax", p.lnum, p.line)
            end
        end
    end
end

"""
$(TYPEDSIGNATURES)

Tell whether the right-hand side `e1` of `a = e1` has the shape of a declaration with
named components, `(names) ∈ dom, kind` with `kind` one of `state`, `control` or
`variable`.

It is called on the right-hand sides that none of the valid declaration patterns of
[`parse!`](@ref) matched (the domain is not `R^n`). Without this test such a line would
silently become an alias, and nothing would be declared.
"""
function __is_malformed_declaration(e1)
    e1 isa Expr && e1.head == :tuple && length(e1.args) == 2 || return false
    e1.args[2] ∈ (:state, :control, :variable) || return false
    d = e1.args[1]
    return d isa Expr && d.head == :call && length(d.args) == 3 && d.args[1] == :∈
end

"""
$(TYPEDSIGNATURES)

Build the `ParsingError` expression for a declaration `a = (names) ∈ dom, kind` whose
domain is not `R^n`, for example `u = (z,) ∈ R, control`.

Named components need an explicit dimension; a one-dimensional element is declared
without names, `a ∈ R, kind`, and its only component is named `a`.
"""
function __throw_malformed_declaration(p, a, e1)
    kind = e1.args[2]
    return __throw(
        "invalid $kind declaration: named components need a domain `R^n` with " *
        "n ≥ 2, but the domain here is `$(e1.args[1].args[3])`",
        p.lnum,
        p.line;
        suggestion="declare a one-dimensional $kind as `$a ∈ R, $kind`, or name the " *
                   "components of an n-dimensional one, n ≥ 2, as " *
                   "`$a = (name₁, …, nameₙ) ∈ R^n, $kind`",
    )
end

"""
$(TYPEDSIGNATURES)

Tell whether the statement `e` has the shape `f(args) = body`.

Julia reads it as a short function definition. In the DSL it is a mistake: an alias has a
name and no arguments, and an equation, for instance the dynamics `ẋ(t) = u(t)`, is
written with `==`. It is tested before the aliases are substituted, so that the error shows
what the user wrote (`ẋ(t)`, not the internal `∂(x)(t)`).
"""
function __is_equation_with_assign(e)
    return e isa Expr && e.head == :(=) && e.args[1] isa Expr && e.args[1].head == :call
end

"""
$(TYPEDSIGNATURES)

Build the `ParsingError` expression for a statement `f(args) = body`, see
[`__is_equation_with_assign`](@ref). The suggestion repeats the statement with `==`.
"""
function __throw_equation_with_assign(p, e)
    lhs = __as_written(e.args[1])
    rhs = __as_written(e.args[2])
    return __throw(
        "`=` defines an alias, which is a name without arguments; " *
        "an equation or a constraint is written with `==`",
        p.lnum,
        p.line;
        suggestion="write `$lhs == $rhs`",
    )
end

"""
$(TYPEDSIGNATURES)

Tell whether the statement `e` is `name = body` where `name` is an alias already defined.

It is tested before the aliases are substituted: afterwards `c = 7` has become `5 = 7`, and
the name of the alias is lost.
"""
function __is_alias_redefinition(p, e)
    return e isa Expr &&
           e.head == :(=) &&
           e.args[1] isa Symbol &&
           haskey(p.aliases, e.args[1])
end

"""
$(TYPEDSIGNATURES)

Build the `ParsingError` expression for the redefinition of an alias, see
[`__is_alias_redefinition`](@ref).
"""
function __throw_alias_redefinition(p, e)
    a = e.args[1]
    return __throw(
        "the alias `$a` is already defined",
        p.lnum,
        p.line;
        suggestion="rename the second alias, or remove the first one",
    )
end

"""
$(TYPEDSIGNATURES)

Tell whether a declaration names the components (`components_names`) of an element of
dimension `q = 1`, for example `u = (z,) ∈ R^1, control`.

A one-dimensional variable, state or control is a scalar whose only component has the name
of the element: naming it separately would give two names to one scalar, and the
declaration `u = (z,) ∈ R, control` is already refused. The two spellings of dimension one,
`R` and `R^1`, are treated alike.
"""
__is_named_scalar(components_names, q) = !isnothing(components_names) && q == 1

"""
$(TYPEDSIGNATURES)

Build the `ParsingError` expression for a declaration that names the components of a
one-dimensional `kind` (`"variable"`, `"state"` or `"control"`) `a`, see
[`__is_named_scalar`](@ref).
"""
function __throw_named_scalar(p, kind, a)
    return __throw(
        "invalid $kind declaration: a one-dimensional $kind has no component names; " *
        "its only component is named `$a`",
        p.lnum,
        p.line;
        suggestion="declare it as `$a ∈ R, $kind`, or give a dimension n ≥ 2 to name its " *
                   "components",
    )
end

function p_pragma!(p, p_ocp, e; log=false, backend=__default_parsing_backend())
    log && println("PRAGMA: $e")
    return parsing(:pragma, backend)(p, p_ocp, e)
end

function p_pragma_fun!(p, p_ocp, e)
    ee = QuoteNode(e)
    code = :(LineNumberNode(0, "PRAGMA (inactive): " * string($ee))) # todo: implement in :fun if returning function
    return __wrap(code, p.lnum, p.line)
end

function p_pragma_exa!(p, p_ocp, e)
    code = e
    return __wrap(code, p.lnum, p.line)
end

function p_alias!(p, p_ocp, a, e; log=false, backend=__default_parsing_backend())
    log && println("alias: $a = $(__as_user(e))")
    a isa Symbol || return __throw("forbidden alias name: $a", p.lnum, p.line)
    p.aliases[a] = e
    return parsing(:alias, backend)(p, p_ocp, a, e)
end

function p_alias_fun!(p, p_ocp, a, e)
    aa = QuoteNode(a)
    ee = QuoteNode(e)
    code = :(LineNumberNode(0, "alias: " * string($aa) * " = " * string($ee)))
    return __wrap(code, p.lnum, p.line)
end

p_alias_exa! = p_alias_fun!

"""
$(TYPEDSIGNATURES)

Look in the expression `e` of a statement for the state or the control used without being
evaluated at a time of the problem, and return the `ParsingError` expression for the first
one found, or `nothing`.

The state and the control are functions of time. In `e`, `x(t)` and `u(t)` (and the same at the
initial and the final time, `x(t0)`, `x(tf)`) are the legitimate uses; once they are replaced,
any `x` or `u` left over is a mistake: a bare `x₁` or `u`, or a call with another time, as in
`x₁(0.5)`. Without this test the mistake goes through the parser, and fails late or not at all,
if a variable of the same name exists where the model is evaluated.
"""
function __stray_error(p, e)
    xs = __symgen(:xs)
    us = __symgen(:us)
    # the legitimate uses: x(t) and u(t), and x at the initial and the final time
    ee = replace_call(e, [p.x, p.u], p.t, [xs, us])
    isnothing(p.t0) || (ee = replace_call(ee, [p.x], p.t0, [xs]))
    isnothing(p.tf) || (ee = replace_call(ee, [p.x], p.tf, [xs]))
    for (sym, kind) in ((p.x, "state"), (p.u, "control"))
        isnothing(sym) && continue
        has(ee, sym) || continue
        name = first(split(string(sym), "##"))
        args = __find_call(ee, sym)
        if isnothing(args)
            return __throw(
                "The $kind `$name` is used here without being evaluated at a time; " *
                "a $kind is a function of time",
                p.lnum,
                p.line;
                suggestion="write `$name($(p.t))` for its value at the time `$(p.t)`" * (
                    if kind == "state"
                        ", or evaluate it at the initial or the " *
                        "final time of the problem"
                    else
                        ""
                    end
                ),
            )
        elseif kind == "state"
            return __throw(
                "The state `$name` is evaluated at `$args`, which is neither the time " *
                "`$(p.t)`, nor the initial time, nor the final time of the problem",
                p.lnum,
                p.line;
                suggestion="evaluate the state at `$(p.t)`, `$(p.t0)` or `$(p.tf)`",
            )
        else
            return __throw(
                "The control `$name` is evaluated at `$args`, which is not the time " *
                "`$(p.t)`; a control is only evaluated at the time `$(p.t)`",
                p.lnum,
                p.line;
                suggestion="write `$name($(p.t))`",
            )
        end
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Return the arguments, as a string, of the first call of `sym` (`sym(args)` or
`sym[i](args)`) found in `e`, or `nothing` if `sym` appears in `e` only without being called
with an argument.
"""
function __find_call(e, sym)
    e isa Expr || return nothing
    if e.head == :call && length(e.args) ≥ 2
        f = e.args[1]
        if f == sym || (f isa Expr && f.head == :ref && f.args[1] == sym)
            return join(e.args[2:end], ", ")
        end
    end
    for a in e.args
        found = __find_call(a, sym)
        isnothing(found) || return found
    end
    return nothing
end

function p_variable!(
    p, p_ocp, v, q; components_names=nothing, log=false, backend=__default_parsing_backend()
)
    log && println("variable: $v, dim: $q")
    __is_named_scalar(components_names, q) && return __throw_named_scalar(p, "variable", v)
    v isa Symbol || return __throw("forbidden variable name: $v", p.lnum, p.line)
    vv = QuoteNode(v)
    if q == 1
        vg = __symgen(v)
        p.aliases[:($v[1])] = :($vg[1]) # case for which the Dict of aliases can be indexed by Expr, not only Symbol; avoids (otherwise harmless) vg[1][1] that will not be accepted for t0 or tf (same for state and control)
        p.aliases[v] = :($vg[1])
        p.aliases[Symbol(v, CTBase.ctindices(1))] = :($vg[1])
        p.aliases[Symbol(v, 1)] = :($vg[1])
        v = vg
    end
    p.v = v
    p.dim_v = q
    qq = q isa Int ? q : 9
    for i in 1:qq
        p.aliases[Symbol(v, CTBase.ctindices(i))] = :($v[$i])
    end # make v₁, v₂... if the variable is named v
    for i in 1:qq
        p.aliases[Symbol(v, i)] = :($v[$i])
    end # make v1, v2... if the variable is named v
    if !isnothing(components_names)
        for i in 1:length(components_names.args)
            p.aliases[components_names.args[i]] = :($v[$i])
        end # aliases from names given by the user
    end
    return parsing(:variable, backend)(
        p, p_ocp, v, q, vv; components_names=components_names
    )
end

function p_variable_fun!(p, p_ocp, v, q, vv; components_names=nothing)
    pref = FUN
    if isnothing(components_names)
        code = :($pref.variable!($p_ocp, $q, $vv))
    else
        ss = QuoteNode(string.(components_names.args))
        code = :($pref.variable!($p_ocp, $q, $vv, $ss))
    end
    return __wrap(code, p.lnum, p.line)
end

function p_variable_exa!(p, p_ocp, v, q, vv; components_names=nothing)
    pref = EXA
    code_box = :($(p.l_v) = -Inf * ones($q); $(p.u_v) = Inf * ones($q))
    p.box_v = concat(p.box_v, code_box)
    code = :($pref.add_var($p_ocp, $q; lvar=($(p.l_v)), uvar=($(p.u_v)), start=init[1]))
    code = __wrap(code, p.lnum, p.line)
    code = :(($p_ocp, $v) = $code) # affectation must be done outside try ... catch (otherwise declaration known only to try local scope); add_var returns (core, var), so the core is rebound here
    return code
end

function p_time!(p, p_ocp, t, t0, tf; log=false, backend=__default_parsing_backend())
    log && println("time: $t, initial time: $(__as_user(t0)), final time: $(__as_user(tf))")
    t isa Symbol || return __throw("forbidden time name: $t", p.lnum, p.line)
    p.t = t
    p.t0 = t0
    p.tf = tf
    @match (has(t0, p.v), has(tf, p.v)) begin
        (false, false) => nothing
        (true, false) => @match t0 begin
            :($v1[$i]) && if (v1 == p.v)
            end => nothing
            _ => return __throw("bad time declaration: $t0", p.lnum, p.line)
        end
        (false, true) => @match tf begin
            :($v1[$i]) && if (v1 == p.v)
            end => nothing
            _ => return __throw("bad time declaration: $tf", p.lnum, p.line)
        end
        _ => @match (t0, tf) begin
            (:($v1[$i]), :($v2[$j])) && if (v1 == v2 == p.v)
            end => nothing
            _ => return __throw("bad time declaration: $t0, $tf", p.lnum, p.line)
        end
    end
    return parsing(:time, backend)(p, p_ocp, t, t0, tf)
end

function p_time_fun!(p, p_ocp, t, t0, tf)
    pref = FUN
    tt = QuoteNode(t)
    code = @match (has(t0, p.v), has(tf, p.v)) begin
        (false, false) => :($pref.time!($p_ocp; t0=($t0), tf=($tf), time_name=($tt)))
        (true, false) => @match t0 begin
            :($v1[$i]) && if (v1 == p.v)
            end => :($pref.time!($p_ocp; ind0=($i), tf=($tf), time_name=($tt)))
            _ => return __throw("p_time: internal error", p.lnum, p.line) # todo: should not happen, check and remove
        end
        (false, true) => @match tf begin
            :($v1[$i]) && if (v1 == p.v)
            end => :($pref.time!($p_ocp; t0=($t0), indf=($i), time_name=($tt)))
            _ => return __throw("p_time: internal error", p.lnum, p.line) # todo: should not happen, check and remove
        end
        _ => @match (t0, tf) begin
            (:($v1[$i]), :($v2[$j])) && if (v1 == v2 == p.v)
            end => :($pref.time!($p_ocp; ind0=($i), indf=($j), time_name=($tt)))
            _ => return __throw("p_time: internal error", p.lnum, p.line) # todo: should not happen, check and remove
        end
    end
    return __wrap(code, p.lnum, p.line)
end

function p_time_exa!(p, p_ocp, t, t0, tf)
    code = :(($tf - $t0) / grid_size)
    code = __wrap(code, p.lnum, p.line)
    code = :($(p.dt) = $code) # affectation must be done outside try ... catch (otherwise declaration known only to try local scope)
    return code
end

function p_state!(
    p, p_ocp, x, n; components_names=nothing, log=false, backend=__default_parsing_backend()
)
    log && println("state: $x, dim: $n")
    __is_named_scalar(components_names, n) && return __throw_named_scalar(p, "state", x)
    x isa Symbol || return __throw("forbidden state name: $x", p.lnum, p.line)
    p.aliases[Symbol(Unicode.normalize(string(x, "̇")))] = :(∂($x))
    xx = QuoteNode(x)
    if n == 1
        xg = __symgen(x)
        p.aliases[:($x[1])] = :($xg[1]) # not compulsory as xg[1][1] is ok
        p.aliases[x] = :($xg[1])
        p.aliases[Symbol(x, CTBase.ctindices(1))] = :($xg[1])
        p.aliases[Symbol(x, 1)] = :($xg[1])
        x = xg
    end
    p.x = x
    p.dim_x = n
    nn = n isa Int ? n : 9
    for i in 1:nn
        p.aliases[Symbol(x, CTBase.ctindices(i))] = :($x[$i])
    end # make x₁, x₂... if the state is named x
    for i in 1:nn
        p.aliases[Symbol(x, i)] = :($x[$i])
    end # make x1, x2... if the state is named x
    if !isnothing(components_names)
        for i in 1:length(components_names.args)
            p.aliases[components_names.args[i]] = :($x[$i])
            # todo: in future, add aliases for state components (scalar) derivatives, i.e. alias ẋ₁(t), ẋ1(t) to ∂(x[1])(t)
        end
    end
    return parsing(:state, backend)(p, p_ocp, x, n, xx; components_names=components_names)
end

function p_state_fun!(p, p_ocp, x, n, xx; components_names=nothing)
    pref = FUN
    if isnothing(components_names)
        code = :($pref.state!($p_ocp, $n, $xx))
    else
        ss = QuoteNode(string.(components_names.args))
        code = :($pref.state!($p_ocp, $n, $xx, $ss))
    end
    return __wrap(code, p.lnum, p.line)
end

function p_state_exa!(p, p_ocp, x, n, xx; components_names=nothing)
    pref = EXA
    code_box = :($(p.l_x) = -Inf * ones($n); $(p.u_x) = Inf * ones($n))
    p.box_x = concat(p.box_x, code_box)
    i = __symgen(:i)
    j = __symgen(:j)
    code = :($pref.add_var(
        $p_ocp,
        $n,
        0:grid_size;
        lvar=[$(p.l_x)[$i] for ($i, $j) in Base.product(1:($n), 0:grid_size)],
        uvar=[$(p.u_x)[$i] for ($i, $j) in Base.product(1:($n), 0:grid_size)],
        start=init[2],
    ))
    code = __wrap(code, p.lnum, p.line)
    p.dyn_con = __symgen(:dyn_con) # name for the constraints associated with the dynamics
    code = quote
        ($p_ocp, $x) = $code # add_var returns (core, var), so the core is rebound here
        $(p.dyn_con) = Vector{$pref.Constraint}(undef, $n) # affectation must be done outside try ... catch (otherwise declaration known only to try local scope)
    end
    return code
end

function p_control!(
    p, p_ocp, u, m; components_names=nothing, log=false, backend=__default_parsing_backend()
)
    log && println("control: $u, dim: $m")
    __is_named_scalar(components_names, m) && return __throw_named_scalar(p, "control", u)
    (p.is_global_dyn || p.is_coord_dyn) &&
        return __throw("control must be declared before dynamics", p.lnum, p.line)
    !isnothing(p.criterion) &&
        return __throw("control must be declared before cost criterion", p.lnum, p.line)
    u isa Symbol || return __throw("forbidden control name: $u", p.lnum, p.line)
    uu = QuoteNode(u)
    if m == 1
        ug = __symgen(u)
        p.aliases[:($u[1])] = :($ug[1]) # not compulsory as ug[1][1] is ok
        p.aliases[u] = :($ug[1])
        p.aliases[Symbol(u, CTBase.ctindices(1))] = :($ug[1])
        p.aliases[Symbol(u, 1)] = :($ug[1])
        u = ug
    end
    p.u = u
    p.dim_u = m
    mm = m isa Int ? m : 9
    for i in 1:mm
        p.aliases[Symbol(u, CTBase.ctindices(i))] = :($u[$i])
    end # make u₁, u₂... if the control is named u
    for i in 1:mm
        p.aliases[Symbol(u, i)] = :($u[$i])
    end # make u1, u2... if the control is named u
    if !isnothing(components_names)
        for i in 1:length(components_names.args)
            p.aliases[components_names.args[i]] = :($u[$i])
        end # aliases from names given by the user
    end
    return parsing(:control, backend)(p, p_ocp, u, m, uu; components_names=components_names)
end

function p_control_fun!(p, p_ocp, u, m, uu; components_names=nothing)
    pref = FUN
    if isnothing(components_names)
        code = :($pref.control!($p_ocp, $m, $uu))
    else
        ss = QuoteNode(string.(components_names.args))
        code = :($pref.control!($p_ocp, $m, $uu, $ss))
    end
    return __wrap(code, p.lnum, p.line)
end

function p_control_exa!(p, p_ocp, u, m, uu; components_names=nothing)
    pref = EXA
    code_box = :($(p.l_u) = -Inf * ones($m); $(p.u_u) = Inf * ones($m))
    p.box_u = concat(p.box_u, code_box)
    i = __symgen(:i)
    j = __symgen(:j)
    code = :($pref.add_var(
        $p_ocp,
        $m,
        0:grid_size;
        lvar=[$(p.l_u)[$i] for ($i, $j) in Base.product(1:($m), 0:grid_size)],
        uvar=[$(p.u_u)[$i] for ($i, $j) in Base.product(1:($m), 0:grid_size)],
        start=init[3],
    ))
    code = __wrap(code, p.lnum, p.line)
    code = :(($p_ocp, $u) = $code) # affectation must be done outside try ... catch (otherwise declaration known only to try local scope); add_var returns (core, var), so the core is rebound here
    return code
end

function p_constraint!(
    p,
    p_ocp,
    e1,
    e2,
    e3,
    label=__symgen(:label);
    log=false,
    backend=__default_parsing_backend(),
)
    c_type = constraint_type(e2, p.t, p.t0, p.tf, p.x, p.u, p.v)
    if log
        # an unlabelled constraint has a generated label, which is not worth showing
        shown_label = occursin("##", string(label)) ? "" : ",    ($label)"
        println(
            "constraint ($c_type): $(__as_user(e1)) ≤ $(__as_user(e2)) ≤ $(__as_user(e3))$shown_label",
        )
    end
    label isa Int && (label = Symbol(:eq, label))
    label isa Symbol || return __throw("forbidden label: $label", p.lnum, p.line)
    # a constraint bound must be "effective": lb/ub are evaluated once at build time,
    # so they cannot reference v/x/u/t (doing so leaks an internal gensym — see #343)
    for (b, side) in ((e1, "lower"), (e3, "upper"))
        isnothing(b) && continue
        for (sym, what) in (
            (p.v, "the variable"),
            (p.x, "the state"),
            (p.u, "the control"),
            (p.t, "the time"),
        )
            isnothing(sym) && continue
            has(b, sym) && return __throw_dependent_bound(p, e1, e2, e3, side, b, what)
        end
    end
    stray = __stray_error(p, e2)
    isnothing(stray) || return stray
    xut = __symgen(:xut)
    ee2 = replace_call(e2, [p.x, p.u], p.t, [xut, xut])
    has(ee2, p.t) && (p.is_autonomous = false)
    return parsing(:constraint, backend)(p, p_ocp, e1, e2, e3, c_type, label)
end

"""
$(TYPEDSIGNATURES)

Return the operands `(e1, e2, e3)` of a constraint statement `e` as they are passed to
[`p_constraint!`](@ref): the lower bound `e1`, the constrained expression `e2` and the
upper bound `e3`, where a missing bound is `nothing` and an equality `a == b` has the
bound `b` on both sides. Return `nothing` if `e` is not a constraint.

It mirrors the constraint patterns of [`parse!`](@ref) and is used on the statement as
the user wrote it, to show the operands in an error message.
"""
function __constraint_parts(e)
    return @match e begin
        :($a == $b) || :($a == $b, $_) => (b, a, b)
        :($a ≤ $b ≤ $c) || :($a ≤ $b ≤ $c, $_) => (a, b, c)
        :($b ≤ $c) || :($b ≤ $c, $_) => (nothing, b, c)
        :($c ≥ $b ≥ $a) || :($c ≥ $b ≥ $a, $_) => (a, b, c)
        :($b ≥ $a) || :($b ≥ $a, $_) => (a, b, nothing)
        _ => nothing
    end
end

"""
$(TYPEDSIGNATURES)

Build the `ParsingError` expression for a constraint `e1 ≤ e2 ≤ e3` whose bound `b`
(`side` is `"lower"` or `"upper"`) depends on `what`, which a bound cannot do: bounds are
evaluated once, when the model is built.

The suggestion is built from the constraint itself:

- an equality `e2 == b`: `e2 - b == 0`;
- the constrained expression `e2` does not depend on anything, the bound does (the two
  sides are in the wrong order, as in `1 ≤ x₂(t)`): the same constraint with the sides
  swapped, `x₂(t) ≥ 1`;
- otherwise: the term moved to the constrained side, `e2 - b ≤ 0` (`b - e2 ≤ 0` for a
  lower bound).
"""
function __throw_dependent_bound(p, e1, e2, e3, side, b, what)
    syms = filter(!isnothing, (p.v, p.x, p.u, p.t))
    e2_is_free = !any(sym -> has(e2, sym), syms)
    # by now the expressions are substituted (`x₂` is `x[2]`, `u` is `u##123[1]`); the
    # error must show what the user wrote, so take the operands from the statement itself
    written = __constraint_parts(p.expr)
    if !isnothing(written)
        w1, w2, w3 = written
        e1, e2, e3 = w1, w2, w3
        b = side == "upper" ? w3 : w1
    end
    suggestion = if !isnothing(e1) && e1 == e3
        "move the term to the constrained side: write `$e2 - $b == 0`"
    elseif e2_is_free && side == "upper" && isnothing(e1)
        "put the expression that depends on $what first: write `$b ≥ $e2`"
    elseif e2_is_free && side == "lower" && isnothing(e3)
        "put the expression that depends on $what first: write `$b ≤ $e2`"
    elseif side == "upper"
        "move the term to the constrained side: write `$e2 - $b ≤ 0`"
    else
        "move the term to the constrained side: write `$b - $e2 ≤ 0`"
    end
    return __throw(
        "The $side bound `$b` of this constraint depends on $what; a bound is " *
        "evaluated once, when the model is built, so it cannot depend on the " *
        "variable, the state, the control or the time",
        p.lnum,
        p.line;
        suggestion,
    )
end

# Name of the function generated for a boundary or path constraint, so that it displays
# as `boundary_eq1!##…` or `path!##…` (#433). An unlabelled constraint has a generated
# label (`label##…`), which tells the reader nothing and is left out.
function __constraint_fun_name(kind, label)
    occursin("##", string(label)) && return __symgen(kind, :!)
    return __symgen(kind, :_, label, :!)
end

function p_constraint_fun!(p, p_ocp, e1, e2, e3, c_type, label)
    pref = FUN
    llabel = QuoteNode(label)
    code = @match c_type begin
        :boundary || :variable_fun || (:initial, rg) || (:final, rg) => begin # :initial and :final now treated as boundary
            fun = __constraint_fun_name(:boundary, label)
            x0 = __symgen(:x0)
            xf = __symgen(:xf)
            r = __symgen(:r)
            ee2 = replace_call(e2, p.x, p.t0, x0)
            ee2 = replace_call(ee2, p.x, p.tf, xf)
            args = [r, x0, xf, p.v]
            quote
                function $fun($(args...))
                    $(__fill(r, ee2))
                    return nothing
                end
                $pref.constraint!(
                    $p_ocp, :boundary; f=($fun), lb=($e1), ub=($e3), label=($llabel)
                )
            end
        end
        (:control_range, rg) => :($pref.constraint!(
            $p_ocp, :control; rg=($rg), lb=($e1), ub=($e3), label=($llabel)
        ))
        (:state_range, rg) => :($pref.constraint!(
            $p_ocp, :state; rg=($rg), lb=($e1), ub=($e3), label=($llabel)
        ))
        (:variable_range, rg) => :($pref.constraint!(
            $p_ocp, :variable; rg=($rg), lb=($e1), ub=($e3), label=($llabel)
        ))
        :state_fun || :control_fun || :mixed => begin # now all treated as path
            fun = __constraint_fun_name(:path, label)
            xt = __symgen(:xt)
            ut = __symgen(:ut)
            r = __symgen(:r)
            ee2 = replace_call(e2, [p.x, p.u], p.t, [xt, ut])
            args = [r, p.t, xt, ut, p.v]
            quote
                function $fun($(args...))
                    $(__fill(r, ee2))
                    return nothing
                end
                $pref.constraint!(
                    $p_ocp, :path; f=($fun), lb=($e1), ub=($e3), label=($llabel)
                )
            end
        end
        _ => return __throw("bad constraint declaration", p.lnum, p.line)
    end
    return __wrap(code, p.lnum, p.line)
end

function p_constraint_exa!(p, p_ocp, e1, e2, e3, c_type, label)
    pref = EXA
    isnothing(e1) && (e1 = :(-Inf * ones(length($e3))))
    isnothing(e3) && (e3 = :(Inf * ones(length($e1))))
    code = @match c_type begin
        :boundary || :variable_fun => begin
            x0 = __symgen(:x0)
            xf = __symgen(:xf)
            k = __symgen(:k)
            l = __symgen(:l)
            e2 = replace_call(e2, p.x, p.t0, x0)
            e2 = replace_call(e2, p.x, p.tf, xf)
            e2 = subs2(e2, x0, p.x, 0)
            e2 = subs(e2, x0, :([$(p.x)[$k, 0] for $k in 1:($(p.dim_x))]))
            e2 = subs2(e2, xf, p.x, :grid_size)
            e2 = subs(e2, xf, :([$(p.x)[$k, grid_size] for $k in 1:($(p.dim_x))]))
            quote
                $(_bound_length_check(e1, e3, nothing, p.lnum, p.line))
                if length($e1) == 1
                    ($p_ocp, _) = $pref.add_con($p_ocp, $e2; lcon=($e1[1]), ucon=($e3[1])) # todo: add _denull
                else
                    for $l in 1:length($e1)
                        ($p_ocp, _) = $pref.add_con(
                            $p_ocp, $e2[$l]; lcon=($e1[$l]), ucon=($e3[$l])
                        ) # todo: add _denull
                    end
                end
            end
        end
        (:initial, rg) => begin
            if isnothing(rg)
                rg = :(1:($(p.dim_x))) # x(t0) implies rg == nothing but means x[1:p.dim_x](t0)
                e2 = subs(e2, p.x, :($(p.x)[$rg]))
            else
                rg = as_range(rg) # case rg = i (vs i:j or i:p:j)
            end
            code = _bound_length_check(e1, e3, rg, p.lnum, p.line)
            x0 = __symgen(:x0)
            i = __symgen(:i)
            e2 = replace_call(e2, p.x, p.t0, x0)
            e2 = subs3(e2, x0, p.x, i, 0)
            concat(
                code,
                :(
                    ($p_ocp, _) = $pref.add_con(
                        $p_ocp, $e2 for $i in $rg; lcon=($e1), ucon=($e3)
                    )
                ),
            )
        end
        (:final, rg) => begin
            if isnothing(rg)
                rg = :(1:($(p.dim_x)))
                e2 = subs(e2, p.x, :($(p.x)[$rg]))
            else
                rg = as_range(rg) # case rg = i (vs i:j or i:p:j)
            end
            code = _bound_length_check(e1, e3, rg, p.lnum, p.line)
            xf = __symgen(:xf)
            i = __symgen(:i)
            e2 = replace_call(e2, p.x, p.tf, xf)
            e2 = subs3(e2, xf, p.x, i, :grid_size)
            concat(
                code,
                :(
                    ($p_ocp, _) = $pref.add_con(
                        $p_ocp, $e2 for $i in $rg; lcon=($e1), ucon=($e3)
                    )
                ),
            )
        end
        (:variable_range, rg) => begin
            if isnothing(rg)
                rg = :(1:($(p.dim_v)))
                e2 = subs(e2, p.v, :($(p.v)[$rg]))
            else
                rg = as_range(rg) # case rg = i (vs i:j or i:p:j)
            end
            code_box = _bound_length_check(e1, e3, rg, p.lnum, p.line)
            code_box = __wrap(
                concat(code_box, :($(p.l_v)[$rg] .= $e1; $(p.u_v)[$rg] .= $e3)),
                p.lnum,
                p.line,
            )
            p.box_v = concat(p.box_v, code_box) # not __wrapped since contains definition of l_v/u_v
            :()
        end
        (:state_range, rg) => begin
            if isnothing(rg)
                rg = :(1:($(p.dim_x))) # NB. no need to update e2 (unused) here
            else
                rg = as_range(rg) # case rg = i (vs i:j or i:p:j)
            end
            code_box = _bound_length_check(e1, e3, rg, p.lnum, p.line)
            code_box = __wrap(
                concat(code_box, :($(p.l_x)[$rg] .= $e1; $(p.u_x)[$rg] .= $e3)),
                p.lnum,
                p.line,
            )
            p.box_x = concat(p.box_x, code_box) # not __wrapped since contains definition of l_x/u_x
            :()
        end
        (:control_range, rg) => begin
            if isnothing(rg)
                rg = :(1:($(p.dim_u))) # NB. no need to update e2 (unused here)
            else
                rg = as_range(rg) # case rg = i (vs i:j or i:p:j)
            end
            code_box = _bound_length_check(e1, e3, rg, p.lnum, p.line)
            code_box = __wrap(
                concat(code_box, :($(p.l_u)[$rg] .= $e1; $(p.u_u)[$rg] .= $e3)),
                p.lnum,
                p.line,
            )
            p.box_u = concat(p.box_u, code_box) # not __wrapped since contains definition of l_u/u_u
            :()
        end
        :state_fun || :control_fun || :mixed => begin
            xt = __symgen(:xt)
            ut = __symgen(:ut)
            j = __symgen(:j)
            k = __symgen(:k)
            l = __symgen(:l)
            e2 = replace_call(e2, [p.x, p.u], p.t, [xt, ut])
            e2 = subs2(e2, xt, p.x, j)
            e2 = subs(e2, xt, :([$(p.x)[$k, $j] for $k in 1:($(p.dim_x))]))
            e2 = subs2(e2, ut, p.u, j)
            e2 = subs(e2, ut, :([$(p.u)[$k, $j] for $k in 1:($(p.dim_u))]))
            e2 = subs(e2, p.t, :($(p.t0) + $j * $(p.dt)))
            quote
                $(_bound_length_check(e1, e3, nothing, p.lnum, p.line))
                if length($e1) == 1
                    ($p_ocp, _) = $pref.add_con(
                        $p_ocp, $e2 for $j in 0:grid_size; lcon=($e1[1]), ucon=($e3[1])
                    ) # todo: add _denull
                else
                    for $l in 1:length($e1)
                        ($p_ocp, _) = $pref.add_con(
                            $p_ocp,
                            $e2[$l] for $j in 0:grid_size;
                            lcon=($e1[$l]),
                            ucon=($e3[$l]),
                        ) # todo: add _denull
                    end
                end
            end
        end
        _ => return __throw("bad constraint declaration", p.lnum, p.line)
    end
    return __wrap(code, p.lnum, p.line)
end

function p_dynamics!(
    p, p_ocp, x, t, e, label=nothing; log=false, backend=__default_parsing_backend()
)
    log && println("dynamics: ∂($(__as_user(x)))($t) == $(__as_user(e))")
    isnothing(label) || return __throw("dynamics cannot be labelled", p.lnum, p.line)
    isnothing(p.x) && return __throw("state not yet declared", p.lnum, p.line)
    # isnothing(p.u) && return __throw("control not yet declared", p.lnum, p.line)
    isnothing(p.t) && return __throw("time not yet declared", p.lnum, p.line)
    x ≠ p.x && return __throw("wrong state $x for dynamics", p.lnum, p.line)
    t ≠ p.t && return __throw("wrong time $t for dynamics", p.lnum, p.line)
    p.is_global_dyn && return __throw("dynamics already defined", p.lnum, p.line)
    p.is_coord_dyn && return __throw("dynamics already partially defined", p.lnum, p.line)
    stray = __stray_error(p, e)
    isnothing(stray) || return stray
    p.is_global_dyn = true
    xut = __symgen(:xut)
    ee = replace_call(e, [p.x, p.u], p.t, [xut, xut])
    has(ee, p.t) && (p.is_autonomous = false)
    return parsing(:dynamics, backend)(p, p_ocp, x, t, e)
end

function p_dynamics_fun!(p, p_ocp, x, t, e)
    pref = FUN
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e = replace_call(e, [p.x, p.u], p.t, [xt, ut])
    fun = __symgen(:dynamics!)
    r = __symgen(:r)
    args = [r, p.t, xt, ut, p.v]
    code = quote
        function $fun($(args...))
            $(__fill(r, e))
            return nothing
        end
        $pref.dynamics!($p_ocp, $fun)
    end
    return __wrap(code, p.lnum, p.line)
end

function p_dynamics_exa!(p, p_ocp, x, t, e)
    pref = EXA
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e = replace_call(e, [p.x, p.u], p.t, [xt, ut])
    j1 = __symgen(:j)
    j2 = :($j1 + 1)
    j12 = :($j1 + 0.5)
    k = __symgen(:k)
    ej1 = subs2(e, xt, p.x, j1)
    ej1 = subs(ej1, xt, :([$(p.x)[$k, $j1] for $k in 1:($(p.dim_x))]))
    ej1 = subs2(ej1, ut, p.u, j1)
    ej1 = subs(ej1, ut, :([$(p.u)[$k, $j1] for $k in 1:($(p.dim_u))]))
    ej1 = subs(ej1, p.t, :($(p.t0) + $j1 * $(p.dt)))
    ej2 = subs2(e, xt, p.x, j2)
    ej2 = subs(ej2, xt, :([$(p.x)[$k, $j2] for $k in 1:($(p.dim_x))]))
    ej2 = subs2(ej2, ut, p.u, j2)
    ej2 = subs(ej2, ut, :([$(p.u)[$k, $j2] for $k in 1:($(p.dim_u))]))
    ej2 = subs(ej2, p.t, :($(p.t0) + $j2 * $(p.dt)))
    ej12 = subs2m(e, xt, p.x, j1)
    ej12 = subs(
        ej12,
        xt,
        :([(($(p.x)[$k, $j1] + $(p.x)[$k, $j1 + 1]) / 2) for $k in 1:($(p.dim_x))]),
    )
    ej12 = subs2(ej12, ut, p.u, j1)
    ej12 = subs(ej12, ut, :([$(p.u)[$k, $j1] for $k in 1:($(p.dim_u))]))
    ej12 = subs(ej12, p.t, :($(p.t0) + $j12 * $(p.dt)))
    dxj = :([$(p.x)[$k, $j2] - $(p.x)[$k, $j1] for $k in 1:($(p.dim_x))])
    i = __symgen(:i)
    code = quote
        for $i in 1:($(p.dim_x))
            # each branch returns add_con's (core, constraint) pair, so the core is
            # rebound on every loop iteration alongside the constraint handle
            ($p_ocp, $(p.dyn_con)[$i]) = if scheme == :euler # dyn_con already defined outside try catch
                $pref.add_con(
                    $p_ocp,
                    $dxj[$i] - $(p.dt) * $ej1[$i] for $j1 in 0:(grid_size - 1)
                ) # todo: add _denull
            elseif scheme == :euler_implicit
                $pref.add_con(
                    $p_ocp,
                    $dxj[$i] - $(p.dt) * $ej2[$i] for $j1 in 0:(grid_size - 1)
                ) # todo: add _denull
            elseif scheme == :midpoint
                $pref.add_con(
                    $p_ocp,
                    $dxj[$i] - $(p.dt) * $ej12[$i] for $j1 in 0:(grid_size - 1)
                ) # todo: add _denull
            elseif scheme == :trapeze
                $pref.add_con(
                    $p_ocp,
                    $dxj[$i] - $(p.dt) * ($ej1[$i] + $ej2[$i]) / 2 for
                    $j1 in 0:(grid_size - 1) # todo: add _denull
                )
            else
                $(_unknown_scheme_error())
            end
        end
    end
    return __wrap(code, p.lnum, p.line)
end

function p_dynamics_coord!(
    p, p_ocp, x, i, t, e, label=nothing; log=false, backend=__default_parsing_backend()
)
    log && println("dynamics: ∂($(__as_user(:($x[$i]))))($t) == $(__as_user(e))")
    isnothing(label) || return __throw("dynamics cannot be labelled", p.lnum, p.line)
    isnothing(p.x) && return __throw("state not yet declared", p.lnum, p.line)
    # isnothing(p.u) && return __throw("control not yet declared", p.lnum, p.line)
    isnothing(p.t) && return __throw("time not yet declared", p.lnum, p.line)
    x ≠ p.x && return __throw("wrong state $x for dynamics", p.lnum, p.line)
    t ≠ p.t && return __throw("wrong time $t for dynamics", p.lnum, p.line)
    p.is_global_dyn && return __throw("dynamics already defined", p.lnum, p.line)
    stray = __stray_error(p, e)
    isnothing(stray) || return stray
    p.is_coord_dyn = true
    xut = __symgen(:xut)
    ee = replace_call(e, [p.x, p.u], p.t, [xut, xut])
    has(ee, p.t) && (p.is_autonomous = false)
    return parsing(:dynamics_coord, backend)(p, p_ocp, x, i, t, e)
end

function p_dynamics_coord_fun!(p, p_ocp, x, i, t, e)
    pref = FUN
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e = replace_call(e, [p.x, p.u], p.t, [xt, ut])
    fun = __symgen(:dynamics!)
    r = __symgen(:r)
    args = [r, p.t, xt, ut, p.v]
    code = quote
        function $fun($(args...))
            $(__fill(r, e)) # note that i can be a full range for :fun, still todo for :exa
            return nothing
        end
        $pref.dynamics!($p_ocp, $i, $fun)
    end
    return __wrap(code, p.lnum, p.line)
end

function p_dynamics_coord_exa!(p, p_ocp, x, i, t, e)
    return __throw("dynamics coordinate $i should be an integer", p.lnum, p.line)
end

function p_dynamics_coord_exa!(p, p_ocp, x, i::Integer, t, e) # todo: also also add coord = range for :exa
    pref = EXA
    i ∈ p.dyn_coords &&
        return __throw("dynamics coordinate $i already defined", p.lnum, p.line)
    append!(p.dyn_coords, i)
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e = replace_call(e, [p.x, p.u], p.t, [xt, ut])
    j1 = __symgen(:j)
    j2 = :($j1 + 1)
    j12 = :($j1 + 0.5)
    k = __symgen(:k)
    ej1 = subs2(e, xt, p.x, j1)
    ej1 = subs(ej1, xt, :([$(p.x)[$k, $j1] for $k in 1:($(p.dim_x))]))
    ej1 = subs2(ej1, ut, p.u, j1)
    ej1 = subs(ej1, ut, :([$(p.u)[$k, $j1] for $k in 1:($(p.dim_u))]))
    ej1 = subs(ej1, p.t, :($(p.t0) + $j1 * $(p.dt)))
    ej2 = subs2(e, xt, p.x, j2)
    ej2 = subs(ej2, xt, :([$(p.x)[$k, $j2] for $k in 1:($(p.dim_x))]))
    ej2 = subs2(ej2, ut, p.u, j2)
    ej2 = subs(ej2, ut, :([$(p.u)[$k, $j2] for $k in 1:($(p.dim_u))]))
    ej2 = subs(ej2, p.t, :($(p.t0) + $j2 * $(p.dt)))
    ej12 = subs2m(e, xt, p.x, j1)
    ej12 = subs(
        ej12,
        xt,
        :([(($(p.x)[$k, $j1] + $(p.x)[$k, $j1 + 1]) / 2) for $k in 1:($(p.dim_x))]),
    )
    ej12 = subs2(ej12, ut, p.u, j1)
    ej12 = subs(ej12, ut, :([$(p.u)[$k, $j1] for $k in 1:($(p.dim_u))]))
    ej12 = subs(ej12, p.t, :($(p.t0) + $j12 * $(p.dt)))
    dxij = :($(p.x)[$i, $j2] - $(p.x)[$i, $j1])
    code = quote
        # each branch returns add_con's (core, constraint) pair, so the core is rebound
        # alongside the constraint handle
        ($p_ocp, $(p.dyn_con)[$i]) = if scheme == :euler # dyn_con already defined outside try catch
            $pref.add_con($p_ocp, $dxij - $(p.dt) * $ej1 for $j1 in 0:(grid_size - 1)) # todo: add _denull
        elseif scheme == :euler_implicit
            $pref.add_con($p_ocp, $dxij - $(p.dt) * $ej2 for $j1 in 0:(grid_size - 1)) # todo: add _denull
        elseif scheme == :midpoint
            $pref.add_con($p_ocp, $dxij - $(p.dt) * $ej12 for $j1 in 0:(grid_size - 1)) # todo: add _denull
        elseif scheme == :trapeze
            $pref.add_con(
                $p_ocp,
                $dxij - $(p.dt) * ($ej1 + $ej2) / 2 for $j1 in 0:(grid_size - 1) # todo: add _denull
            )
        else
            $(_unknown_scheme_error())
        end
    end
    return __wrap(code, p.lnum, p.line)
end

function p_lagrange!(p, p_ocp, e, type; log=false, backend=__default_parsing_backend())
    log && println("objective (Lagrange): ∫($(__as_user(e))) → $type")
    isnothing(p.x) && return __throw("state not yet declared", p.lnum, p.line)
    # isnothing(p.u) && return __throw("control not yet declared", p.lnum, p.line)
    isnothing(p.t) && return __throw("time not yet declared", p.lnum, p.line)
    stray = __stray_error(p, e)
    isnothing(stray) || return stray
    xut = __symgen(:xut)
    ee = replace_call(e, [p.x, p.u], p.t, [xut, xut])
    has(ee, p.t) && (p.is_autonomous = false)
    p.criterion = type
    return parsing(:lagrange, backend)(p, p_ocp, e, type)
end

function p_lagrange_fun!(p, p_ocp, e, type)
    pref = FUN
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e = replace_call(e, [p.x, p.u], p.t, [xt, ut])
    ttype = QuoteNode(type)
    fun = __symgen(:lagrange)
    args = [p.t, xt, ut, p.v]
    code = quote
        function $fun($(args...))
            return @views $e
        end
        $pref.objective!($p_ocp, $ttype; lagrange=($fun))
    end
    return __wrap(code, p.lnum, p.line)
end

function p_lagrange_exa!(p, p_ocp, e, type)
    pref = EXA
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e = replace_call(e, [p.x, p.u], p.t, [xt, ut])
    j1 = __symgen(:j)
    j2 = :($j1 + 1)
    j12 = :($j1 + 0.5)
    k = __symgen(:k)
    ej1 = subs2(e, xt, p.x, j1)
    ej1 = subs(ej1, xt, :([$(p.x)[$k, $j1] for $k in 1:($(p.dim_x))]))
    ej1 = subs2(ej1, ut, p.u, j1)
    ej1 = subs(ej1, ut, :([$(p.u)[$k, $j1] for $k in 1:($(p.dim_u))]))
    ej1 = subs(ej1, p.t, :($(p.t0) + $j1 * $(p.dt)))
    ej12 = subs2m(e, xt, p.x, j1)
    ej12 = subs(
        ej12,
        xt,
        :([(($(p.x)[$k, $j1] + $(p.x)[$k, $j1 + 1]) / 2) for $k in 1:($(p.dim_x))]),
    )
    ej12 = subs2(ej12, ut, p.u, j1)
    ej12 = subs(ej12, ut, :([$(p.u)[$k, $j1] for $k in 1:($(p.dim_u))]))
    ej12 = subs(ej12, p.t, :($(p.t0) + $j12 * $(p.dt)))
    code = quote
        # the rebinding sits inside each branch, not around the `if`: the trapeze branch
        # adds two objectives, and the `if`'s own value is unused here
        if scheme == :euler
            ($p_ocp, _) = $pref.add_obj($p_ocp, $(p.dt) * $ej1 for $j1 in 0:(grid_size - 1)) # todo: add _denull
        elseif scheme == :euler_implicit
            ($p_ocp, _) = $pref.add_obj($p_ocp, $(p.dt) * $ej1 for $j1 in 1:grid_size) # todo: add _denull
        elseif scheme == :midpoint
            ($p_ocp, _) = $pref.add_obj($p_ocp, $(p.dt) * $ej12 for $j1 in 0:(grid_size - 1)) # todo: add _denull
        elseif scheme == :trapeze
            ($p_ocp, _) = $pref.add_obj($p_ocp, $(p.dt) * $ej1 / 2 for $j1 in (0, grid_size)) # todo: add _denull
            ($p_ocp, _) = $pref.add_obj($p_ocp, $(p.dt) * $ej1 for $j1 in 1:(grid_size - 1)) # todo: add _denull
        else
            $(_unknown_scheme_error())
        end
    end
    return __wrap(code, p.lnum, p.line)
end

function p_mayer!(p, p_ocp, e, type; log=false, backend=__default_parsing_backend())
    log && println("objective (Mayer): $(__as_user(e)) → $type")
    isnothing(p.x) && return __throw("state not yet declared", p.lnum, p.line)
    isnothing(p.t0) && return __throw("time not yet declared", p.lnum, p.line)
    isnothing(p.tf) && return __throw("time not yet declared", p.lnum, p.line)
    has(e, :∫) && return __throw(
        "bad objective declaration resulting in a Mayer term with trailing ∫",
        p.lnum,
        p.line,
    )
    stray = __stray_error(p, e)
    isnothing(stray) || return stray
    p.criterion = type
    return parsing(:mayer, backend)(p, p_ocp, e, type)
end

function p_mayer_fun!(p, p_ocp, e, type)
    pref = FUN
    fun = __symgen(:mayer)
    x0 = __symgen(:x0)
    xf = __symgen(:xf)
    e = replace_call(e, p.x, p.t0, x0)
    e = replace_call(e, p.x, p.tf, xf)
    ttype = QuoteNode(type)
    args = [x0, xf, p.v]
    code = quote
        function $fun($(args...))
            return @views $e
        end
        $pref.objective!($p_ocp, $ttype; mayer=($fun))
    end
    return __wrap(code, p.lnum, p.line)
end

# `type` (`:min` or `:max`) is not read by `p_mayer_exa!`, `p_lagrange_exa!` and
# `p_bolza_exa!`: it is part of the signature shared with the `:fun` backend, and the sense
# of the objective is fixed once, by `ExaCore(...; minimize=(p.criterion == :min))`, from
# `p.criterion`, which `p_mayer!`, `p_lagrange!` and `p_bolza!` set before dispatching.
function p_mayer_exa!(p, p_ocp, e, type)
    pref = EXA
    x0 = __symgen(:x0)
    xf = __symgen(:xf)
    k = __symgen(:k)
    e = replace_call(e, p.x, p.t0, x0)
    e = replace_call(e, p.x, p.tf, xf)
    e = subs2(e, x0, p.x, 0)
    e = subs(e, x0, :([$(p.x)[$k, 0] for $k in 1:($(p.dim_x))]))
    e = subs2(e, xf, p.x, :grid_size)
    e = subs(e, xf, :([$(p.x)[$k, grid_size] for $k in 1:($(p.dim_x))]))
    # now, x[i](t0) has been replaced by x[i, 0] and x[i](tf) by x[i, grid_size]
    code = :(($p_ocp, _) = $pref.add_obj($p_ocp, $e)) # todo: add _denull
    return __wrap(code, p.lnum, p.line)
end

function p_bolza!(p, p_ocp, e1, e2, type; log=false, backend=__default_parsing_backend())
    log && println("objective (Bolza): $(__as_user(e1)) + ∫($(__as_user(e2))) → $type")
    isnothing(p.x) && return __throw("state not yet declared", p.lnum, p.line)
    isnothing(p.t0) && return __throw("time not yet declared", p.lnum, p.line)
    isnothing(p.tf) && return __throw("time not yet declared", p.lnum, p.line)
    # isnothing(p.u) && return __throw("control not yet declared", p.lnum, p.line)
    isnothing(p.t) && return __throw("time not yet declared", p.lnum, p.line)
    stray = __stray_error(p, e1)
    isnothing(stray) || return stray
    stray = __stray_error(p, e2)
    isnothing(stray) || return stray
    xut = __symgen(:xut)
    ee2 = replace_call(e2, [p.x, p.u], p.t, [xut, xut])
    has(ee2, p.t) && (p.is_autonomous = false)
    p.criterion = type
    return parsing(:bolza, backend)(p, p_ocp, e1, e2, type)
end

function p_bolza_fun!(p, p_ocp, e1, e2, type)
    pref = FUN
    fun1 = __symgen(:mayer)
    x0 = __symgen(:x0)
    xf = __symgen(:xf)
    e1 = replace_call(e1, p.x, p.t0, x0)
    e1 = replace_call(e1, p.x, p.tf, xf)
    args1 = [x0, xf, p.v]
    fun2 = __symgen(:lagrange)
    xt = __symgen(:xt)
    ut = __symgen(:ut)
    e2 = replace_call(e2, [p.x, p.u], p.t, [xt, ut])
    args2 = [p.t, xt, ut, p.v]
    ttype = QuoteNode(type)
    code = quote
        function $fun1($(args1...))
            return @views $e1
        end
        function $fun2($(args2...))
            return @views $e2
        end
        $pref.objective!($p_ocp, $ttype; mayer=($fun1), lagrange=($fun2))
    end
    return __wrap(code, p.lnum, p.line)
end

function p_bolza_exa!(p, p_ocp, e1, e2, type)
    code1 = p_mayer_exa!(p, p_ocp, e1, type)
    code2 = p_lagrange_exa!(p, p_ocp, e2, type) # in ExaModels, several objectives means sum
    return concat(code1, code2)
end

# Summary of available parsing subfunctions (:fun backend)

const PARSING_FUN = OrderedDict{Symbol,Function}()
PARSING_FUN[:pragma] = p_pragma_fun!
PARSING_FUN[:alias] = p_alias_fun!
PARSING_FUN[:variable] = p_variable_fun!
PARSING_FUN[:time] = p_time_fun!
PARSING_FUN[:state] = p_state_fun!
PARSING_FUN[:control] = p_control_fun!
PARSING_FUN[:constraint] = p_constraint_fun!
PARSING_FUN[:dynamics] = p_dynamics_fun!
PARSING_FUN[:dynamics_coord] = p_dynamics_coord_fun!
PARSING_FUN[:lagrange] = p_lagrange_fun!
PARSING_FUN[:mayer] = p_mayer_fun!
PARSING_FUN[:bolza] = p_bolza_fun!

# Summary of available parsing subfunctions (:exa backend)

const PARSING_EXA = OrderedDict{Symbol,Function}()
PARSING_EXA[:pragma] = p_pragma_exa!
PARSING_EXA[:alias] = p_alias_exa!
PARSING_EXA[:variable] = p_variable_exa!
PARSING_EXA[:time] = p_time_exa!
PARSING_EXA[:state] = p_state_exa!
PARSING_EXA[:control] = p_control_exa!
PARSING_EXA[:constraint] = p_constraint_exa!
PARSING_EXA[:dynamics] = p_dynamics_exa!
PARSING_EXA[:dynamics_coord] = p_dynamics_coord_exa!
PARSING_EXA[:lagrange] = p_lagrange_exa!
PARSING_EXA[:mayer] = p_mayer_exa!
PARSING_EXA[:bolza] = p_bolza_exa!

const PARSING_BACKENDS = (:fun, :exa) # known parsing backends

const PARSING_DIR = OrderedDict{Symbol,OrderedDict{Symbol,Function}}()
PARSING_DIR[:fun] = PARSING_FUN
PARSING_DIR[:exa] = PARSING_EXA

const ACTIVE_PARSING_BACKENDS = OrderedDict{Symbol,Bool}()
ACTIVE_PARSING_BACKENDS[:fun] = true
ACTIVE_PARSING_BACKENDS[:exa] = true # default is both :fun and :exa active

"""
$(TYPEDSIGNATURES)

Throw an `IncorrectArgument` unless `backend` is one of the known `PARSING_BACKENDS`.
"""
function _check_parsing_backend(backend)
    backend ∈ PARSING_BACKENDS || throw(
        CTBase.IncorrectArgument(
            "unknown parsing backend";
            got=string(backend),
            expected=_or_list(PARSING_BACKENDS),
            suggestion="use one of the known parsing backends",
            context="parsing backend selection",
        ),
    )
    return nothing
end

"""
$(TYPEDSIGNATURES)

Throw unless `backend` is a known parsing backend that can be (de)activated: an unknown
name is an `IncorrectArgument`, and `:fun`, which is always active, a `PreconditionError`.
"""
function _check_toggleable_backend(backend)
    _check_parsing_backend(backend)
    backend == :fun && throw(
        CTBase.PreconditionError(
            "backend :fun cannot be activated or deactivated";
            reason=":fun is the default parsing backend and is always active",
            suggestion="only an optional backend such as :exa can be toggled",
            context="parsing backend activation",
        ),
    )
    return nothing
end

"""
$(TYPEDSIGNATURES)

Activate parsing backend. Possible choices: `:exa`.
"""
function activate_backend(backend)
    _check_toggleable_backend(backend)
    ACTIVE_PARSING_BACKENDS[backend] = true
    return nothing
end

"""
$(TYPEDSIGNATURES)

Deactivate parsing backend. Possible choices: `:exa`.
"""
function deactivate_backend(backend)
    _check_toggleable_backend(backend)
    ACTIVE_PARSING_BACKENDS[backend] = false
    return nothing
end

"""
$(TYPEDSIGNATURES)

Check whether backend is active or not.
"""
function is_active_backend(backend)
    _check_parsing_backend(backend)
    return ACTIVE_PARSING_BACKENDS[backend]
end

"""
$(TYPEDSIGNATURES)

Call the primitive associated with symbol s (:alias, etc.) for the associated backend.
"""
function parsing(s, backend)
    _check_parsing_backend(backend)
    return PARSING_DIR[backend][s]
end

"""
$(TYPEDSIGNATURES)

Define an optimal control problem. One pass parsing of the definition. Can be used writing either
`ocp = @def begin ... end` or `@def ocp begin ... end`. In the second case, setting `log` to `true`
will display the parsing steps.

# Example
```julia
ocp = @def begin
    tf ∈ R, variable
    t ∈ [ 0, tf ], time
    x ∈ R², state
    u ∈ R, control
    tf ≥ 0
    -1 ≤ u(t) ≤ 1
    q = x₁
    v = x₂
    q(0) == 1
    v(0) == 2
    q(tf) == 0
    v(tf) == 0
    0 ≤ q(t) ≤ 5,       (1)
    -2 ≤ v(t) ≤ 3,      (2)
    ẋ(t) == [ v(t), u(t) ]
    tf → min
end

@def ocp begin
    tf ∈ R, variable
    t ∈ [ 0, tf ], time
    x ∈ R², state
    u ∈ R, control
    tf ≥ 0
    -1 ≤ u(t) ≤ 1
    q = x₁
    v = x₂
    q(0) == 1
    v(0) == 2
    q(tf) == 0
    v(tf) == 0
    0 ≤ q(t) ≤ 5,       (1)
    -2 ≤ v(t) ≤ 3,      (2)
    ẋ(t) == [ v(t), u(t) ]
    tf → min
end true # final boolean to show parsing log
```
"""
macro def(e)
    try
        code = def_fun(e)
        return esc(code)
    catch ex
        :(throw($ex)) # can be caught by user
    end
end

macro def(ocp, e, log=false) # old syntax with ocp name in arguments for compatibility
    try
        code = def_fun(e; log=log)
        code = :($ocp = $code)
        return esc(code)
    catch ex
        :(throw($ex)) # can be caught by user
    end
end

# only used internally to test errors that are otherwise captured by :fun before being captured by :exa parsing
macro def_exa(e)
    try
        code = def_exa_code(e)
        return esc(code)
    catch ex
        :(throw($ex)) # can be caught by user
    end
end

"""
$(TYPEDSIGNATURES)

Core computation of `@def` macro, parsing an expression towards a CTModels.Model.
"""
function def_fun(e; log=false)
    pref = FUN
    p_ocp = __symgen(:p_ocp)
    p = ParsingInfo()
    ee = QuoteNode(e)
    code = parse!(p, p_ocp, e; log=log, backend=:fun)
    code = quote
        $p_ocp = $pref.PreModel()
        $code
        $pref.definition!($p_ocp, $ee)
        $pref.time_dependence!($p_ocp; autonomous=$p.is_autonomous) # not $(p.xxxx) as this info is known statically
    end

    if is_active_backend(:exa)
        # log=false: the :fun pass above already emitted the trace; a second one here
        # would print the whole parsed model twice (#344)
        build_exa = def_exa_code(e; log=false)
        code = concat(code, :($pref.build($p_ocp; build_examodel=($build_exa))))
    else
        code = concat(code, :($pref.build($p_ocp)))
    end
    return code
end

"""
$(TYPEDSIGNATURES)

Core computation used to discretise, parsing an expression towards an ExaModels.ExaModel.

It is the counterpart of `def_fun`, and is called by the `@def_exa` macro and by `def_fun`
when the `:exa` backend is active. It does not share its name with the macro, so that the
function can be found and renamed on its own.
"""
function def_exa_code(e; log=false)
    pref = EXA
    e_pref = ERR
    p_ocp = __symgen(:p_ocp) # ExaModel name (this is the pre OCP, here)
    p = ParsingInfo()
    code = parse!(p, p_ocp, e; log=log, backend=:exa)
    dyn_check = quote
        !$p.is_global_dyn &&
            !$p.is_coord_dyn &&
            throw($e_pref.ParsingError("dynamics not defined")) # not $(p.xxxx) as these infos are known statically
        if $p.is_coord_dyn # same: also known statically
            sort($(p.dyn_coords)) == 1:($(p.dim_x)) ||
                throw($e_pref.ParsingError("some coordinates of dynamics undefined"))
        end
    end
    default_scheme = QuoteNode(__default_scheme_exa())
    default_grid_size = __default_grid_size_exa()
    default_backend = __default_backend_exa()
    default_init = __default_init_exa()
    default_base_type = __default_base_type_exa()

    getter = quote
        function (sol; val)
            res = if val == :state # if as @match is not exported from CTParser or OptimalControl
                $pref.solution(sol, $(p.x))
            elseif val == :control
                isnothing($(p.dim_u)) ? base_type[] : $pref.solution(sol, $(p.u))
            elseif val == :variable
                isnothing($(p.dim_v)) ? base_type[] : $pref.solution(sol, $(p.v))
            elseif val == :costate
                px = zeros(base_type, $(p.dim_x), grid_size)
                for i in 1:($(p.dim_x))
                    px[i, :] = Array($pref.multipliers(sol, $(p.dyn_con)[i])) # Array to copy from GPU
                end
                px
            elseif val == :state_l
                $pref.multipliers_L(sol, $(p.x))
            elseif val == :state_u
                $pref.multipliers_U(sol, $(p.x))
            elseif val == :control_l
                if isnothing($(p.dim_u))
                    base_type[]
                else
                    $pref.multipliers_L(sol, $(p.u))
                end
            elseif val == :control_u
                if isnothing($(p.dim_u))
                    base_type[]
                else
                    $pref.multipliers_U(sol, $(p.u))
                end
            elseif val == :variable_l
                if isnothing($(p.dim_v))
                    base_type[]
                else
                    $pref.multipliers_L(sol, $(p.v))
                end
            elseif val == :variable_u
                if isnothing($(p.dim_v))
                    base_type[]
                else
                    $pref.multipliers_U(sol, $(p.v))
                end
            else
                throw(
                    $e_pref.IncorrectArgument(
                        "unknown value for kwarg val";
                        got=string(val),
                        expected=":state, :control, :variable, :costate, :state_l, :state_u, :control_l, :control_u, :variable_l or :variable_u",
                        suggestion="pass one of the supported values as the val keyword",
                        context="solution getter of the :exa model",
                    ),
                )
            end
            return Array(res) # conversion to Array for GPU
        end
    end

    code = quote
        function (;
            scheme=($default_scheme),
            grid_size=($default_grid_size),
            backend=($default_backend),
            init=($default_init),
            base_type=($default_base_type),
        )
            scheme = scheme isa Symbol ? get($EXA_SCHEME_ALIASES, scheme, scheme) : scheme
            $(p.box_x) # lvar and uvar for state
            $(p.box_u) # lvar and uvar for control
            $(p.box_v) # lvar and uvar for variable (after x and u for compatibility with CTDirect)
            $p_ocp = $pref.ExaCore(
                base_type;
                backend=backend,
                minimize=($p.criterion == :min), # not $(p.xxxx) as this info is known statically
            )
            # _denull(e) = e # todo
            # _denull(e::$pref.Null{T}) where {T<:Real} = e.value # todo: Null must be imported by OC.jl
            $code
            $dyn_check
            return $pref.ExaModel($p_ocp), $getter
        end
    end
    return code
end
