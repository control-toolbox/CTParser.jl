# test_initial_guess

function test_initial_guess() # debug
    # Problem definitions
    ocp_fixed = @def begin
        t ∈ [0, 1], time
        x = (q, v) ∈ R², state
        u ∈ R, control
        x(0) == [-1, 0]
        x(1) == [0, 0]
        ẋ(t) == [v(t), u(t)]
        ∫(0.5u(t)^2) → min
    end

    ocp_var = @def begin
        tf ∈ R, variable
        t ∈ [0, tf], time
        x = (q, v) ∈ R², state
        u ∈ R, control
        -1 ≤ u(t) ≤ 1
        q(0) == -1
        v(0) == 0
        q(tf) == 0
        v(tf) == 0
        ẋ(t) == [v(t), u(t)]
        tf → min
    end

    ocp_var2 = @def begin
        w = (tf, a) ∈ R², variable
        t ∈ [0, 1], time
        x ∈ R, state
        u ∈ R, control
        ẋ(t) == u(t)
        (tf + a) → min
    end

    @testset "minimal control function on fixed-horizon OCP" begin
        ig = @init ocp_fixed begin
            u(t) := t
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        ufun = CTModels.control(ig)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "empty and alias-only blocks delegate to defaults" begin
        # Empty block: should behave like a plain call to build_initial_guess(ocp, ())
        ig_empty = @init ocp_fixed begin end
        @test ig_empty isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig_empty)

        # Alias-only block: aliases are executed, but no init specs should still
        # delegate to build_initial_guess(ocp, ()).
        ig_alias_only = @init ocp_fixed begin
            c = 1.0
        end
        @test ig_alias_only isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig_alias_only)
    end

    @testset "simple alias constant on fixed-horizon OCP" begin
        ig = @init ocp_fixed begin
            a = 1.0
            v(t) := a
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        x0 = xfun(0.0)
        x1 = xfun(1.0)

        @test x0[2] ≈ 1.0
        @test x1[2] ≈ 1.0
    end

    @testset "simple alias for variable on variable-horizon OCP" begin
        ig = @init ocp_var begin
            a = 1.0
            tf := a
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var, ig)
    end

    @testset "2D variable block and components" begin
        # Full variable block
        ig_block = @init ocp_var2 begin
            w := [1.0, 2.0]
        end
        @test ig_block isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var2, ig_block)
        v_block = CTModels.variable(ig_block)
        @test length(v_block) == 2
        @test v_block[1] ≈ 1.0
        @test v_block[2] ≈ 2.0

        # Only the tf component
        ig_tf = @init ocp_var2 begin
            tf := 1.0
        end
        @test ig_tf isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var2, ig_tf)
        v_tf = CTModels.variable(ig_tf)
        @test length(v_tf) == 2
        @test v_tf[1] ≈ 1.0
        @test v_tf[2] ≈ 0.1

        # Only the a component
        ig_a = @init ocp_var2 begin
            a := 0.5
        end
        @test ig_a isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var2, ig_a)
        v_a = CTModels.variable(ig_a)
        @test length(v_a) == 2
        @test v_a[1] ≈ 0.1
        @test v_a[2] ≈ 0.5

        # Both components
        ig_both = @init ocp_var2 begin
            tf := 1.0
            a := 0.5
        end
        @test ig_both isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var2, ig_both)
        v_both = CTModels.variable(ig_both)
        @test length(v_both) == 2
        @test v_both[1] ≈ 1.0
        @test v_both[2] ≈ 0.5
    end

    @testset "per-component functions on fixed-horizon OCP" begin
        ig = @init ocp_fixed begin
            q(t) := sin(t)
            v(t) := 1.0
            u(t) := t
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ sin(0.0)
        @test x1[1] ≈ sin(1.0)
        @test x0[2] ≈ 1.0
        @test x1[2] ≈ 1.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "state block function on fixed-horizon OCP" begin
        ig = @init ocp_fixed begin
            x(t) := [sin(t), 1.0]
            u(t) := t
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ sin(0.0)
        @test x1[1] ≈ sin(1.0)
        @test x0[2] ≈ 1.0
        @test x1[2] ≈ 1.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "block time-grid init on fixed-horizon OCP" begin
        T = [0.0, 0.5, 1.0]
        X = [[-1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]
        U = [0.0, 0.0, 1.0]

        ig = @init ocp_fixed begin
            x(T) := X
            u(T) := U
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x0[2] ≈ 0.0
        @test x1[1] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "block matrix time-grid init on fixed-horizon OCP" begin
        T = [0.0, 0.5, 1.0]
        Xmat = [
            -1.0 0.0;
            0.0 0.5;
            0.0 0.0
        ]
        U = [0.0, 0.0, 1.0]

        ig = @init ocp_fixed begin
            x(T) := Xmat
            u(T) := U
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x0[2] ≈ 0.0
        @test x1[1] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "block (T, nothing) init on fixed-horizon OCP" begin
        T = [0.0, 0.5, 1.0]

        ig = @init ocp_fixed begin
            x(T) := nothing
            u(T) := nothing
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)
    end

    @testset "component time-grid init on fixed-horizon OCP" begin
        Tq = [0.0, 0.5, 1.0]
        Dq = [-1.0, -0.5, 0.0]
        Tv = [0.0, 1.0]
        Dv = [0.0, 0.0]
        Tu = [0.0, 1.0]
        Du = [0.0, 1.0]

        ig = @init ocp_fixed begin
            q(Tq) := Dq
            v(Tv) := Dv
            u(Tu) := Du
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x1[1] ≈ 0.0
        @test x0[2] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "partial init on fixed-horizon OCP" begin
        ig = @init ocp_fixed begin
            q(t) := sin(t)
            v(t) := 1.0
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)
    end

    @testset "constant init on fixed-horizon OCP" begin
        ig = @init ocp_fixed begin
            q := -1.0
            v := 0.0
            u := 0.1
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)
    end

    @testset "variable-only init on variable-horizon OCP" begin
        ig = @init ocp_var begin
            tf := 1.0
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var, ig)
    end

    @testset "logging option does not change semantics" begin
        # Reference without logging
        ig_plain = @init ocp_fixed begin
            u(t) := t
        end
        @test ig_plain isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig_plain)

        # Same DSL but with log = true, while redirecting stdout to avoid polluting test logs
        ig_log = Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                u(t) := t
            end log = true
        end
        @test ig_log isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig_log)

        # Compare behaviour at a few sample points
        ufun_plain = CTModels.control(ig_plain)
        ufun_log = CTModels.control(ig_log)
        for τ in (0.0, 0.5, 1.0)
            @test ufun_plain(τ) ≈ ufun_log(τ)
        end
    end

    @testset "per-component functions on variable-horizon OCP" begin
        ig = @init ocp_var begin
            tf := 1.0
            q(t) := sin(t)
            v(t) := 1.0
            u(t) := t
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ sin(0.0)
        @test x1[1] ≈ sin(1.0)
        @test x0[2] ≈ 1.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "(T, nothing) init on variable-horizon OCP" begin
        T = [0.0, 0.5, 1.0]

        ig = @init ocp_var begin
            tf := 1.0
            x(T) := nothing
            u(T) := nothing
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var, ig)
    end

    @testset "block time-grid init on variable-horizon OCP" begin
        T = [0.0, 0.5, 1.0]
        X = [[-1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]
        U = [0.0, 0.0, 1.0]

        ig = @init ocp_var begin
            tf := 1.0
            x(T) := X
            u(T) := U
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x0[2] ≈ 0.0
        @test x1[1] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "component time-grid init on variable-horizon OCP" begin
        Tq = [0.0, 0.5, 1.0]
        Dq = [-1.0, -0.5, 0.0]
        Tv = [0.0, 1.0]
        Dv = [0.0, 0.0]
        Tu = [0.0, 1.0]
        Du = [0.0, 1.0]

        ig = @init ocp_var begin
            tf := 1.0
            q(Tq) := Dq
            v(Tv) := Dv
            u(Tu) := Du
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x1[1] ≈ 0.0
        @test x0[2] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "invalid component vector without time (fixed horizon)" begin
        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                q := [0.0, 1.0]
            end
        end
    end

    @testset "time-grid length mismatch on component (fixed horizon)" begin
        T = [0.0, 0.5, 1.0]
        Dq_bad = [-1.0, 0.0]

        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                q(T) := Dq_bad
            end
        end
    end

    @testset "mixing state block and component (fixed horizon)" begin
        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                x(t) := [sin(t), 1.0]
                q(t) := 0.0
            end
        end
    end

    @testset "unknown component name (fixed horizon)" begin
        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                z(t) := 1.0
            end
        end
    end

    @testset "invalid variable dimension (variable horizon)" begin
        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_var begin
                tf := [1.0, 2.0]
            end
        end
    end

    @testset "time-grid length mismatch on component (variable horizon)" begin
        Tq = [0.0, 0.5, 1.0]
        Dq_bad = [-1.0, 0.0]

        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_var begin
                tf := 1.0
                q(Tq) := Dq_bad
            end
        end
    end

    @testset "invalid DSL left-hand side" begin
        # Non-symbol lhs in constant form should be rejected at macro level
        @test_throws CTBase.ParsingError Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                (q + v) := 1.0
            end
        end

        # Non-symbol lhs in time-dependent form should also be rejected
        @test_throws CTBase.ParsingError Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                (q + v)(t) := 1.0
            end
        end
    end

    # ============================================================================
    # Indexed left-hand sides (#434): parsing
    # ============================================================================

    @testset "indexed lhs: collected keys" begin
        collect_keys(ex) = first(CTParser._collect_init_specs(ex, 0, ""))

        @test collect_keys(:(x[1](t) := -1 + t)) == [(:x, 1)]
        @test collect_keys(:(x[2] := 0.5)) == [(:x, 2)]
        @test collect_keys(:(x[1](T) := X1)) == [(:x, 1)]
        @test collect_keys(:(x[1:2](t) := [t, 1 - t])) == [(:x, 1:2)]
        @test collect_keys(:(w[2] := 1.5)) == [(:w, 2)]

        # aliases are substituted before the index is read
        ex = quote
            i = 2
            r = 1:2
            x[i](t) := t
            u[r] := [0.0, 1.0]
        end
        @test collect_keys(ex) == [(:x, 2), (:u, 1:2)]

        # symbols and indexed keys side by side
        ex = quote
            x[1](t) := t
            u(t) := 0.0
        end
        @test collect_keys(ex) == [(:x, 1), :u]
    end

    @testset "indexed lhs: cross-spec references are syntactic" begin
        ex = quote
            x[1](t) := sin(t)
            x[2](t) := 1 + x[1](t)
            c := 2.0
            u[1] := c
        end
        _, specs = CTParser._collect_init_specs(ex, 0, "")
        @test specs[2][3] == :(1 + sin(t))
        @test specs[4][2] == 2.0

        # x₁(t) and x[1](t) are not identified at expansion time
        ex = quote
            x₁(t) := sin(t)
            x[2](t) := 1 + x[1](t)
        end
        _, specs = CTParser._collect_init_specs(ex, 0, "")
        @test specs[2][3] == :(1 + x[1](t))
    end

    @testset "indexed lhs: log string" begin
        @test CTParser.__log_spec((:x, 1), (:constant, 0.5)) == "x[1] = 0.5"
        @test CTParser.__log_spec((:x, 1:2), (:temporal, :t, :t, true)) == "x[1:2] = t -> t"
    end

    @testset "indexed lhs: unsupported indices" begin
        for ex in (
            :(x[i](t) := t),         # not an alias
            :(x[end](t) := t),
            :(x[1:2:3](t) := t),
            :(x[2:1] := 0.0),        # empty range
            :(x[1, 2] := 0.0),
            :(x[1.0] := 0.0),
            :(x[1][2] := 0.0),
        )
            @test_throws CTBase.ParsingError CTParser._collect_init_specs(ex, 0, "")
        end
        # @init re-emits the ParsingError with the line of the block and its suggestion
        err = try
            @init ocp_fixed begin
                x[end](t) := t
            end
        catch e
            e
        end
        @test err isa CTBase.ParsingError
        @test occursin("Unsupported index in @init", err.msg)
        @test startswith(err.msg, "Line ")
        @test occursin("integer literal", err.suggestion)
    end

    @testset "duplicate left-hand sides rejected at expansion time" begin
        for ex in (
            quote
                x[1](t) := t
                x[1] := 0.0
            end,
            quote
                q(t) := t
                q := 0.0
            end,
        )
            @test_throws CTBase.ParsingError CTParser._collect_init_specs(ex, 0, "")
        end
        @test_throws CTBase.ParsingError Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                q(t) := t
                q(t) := 2t
            end
        end
    end

    # ============================================================================
    # Indexed left-hand sides (#434): resolution and generated code
    # ============================================================================

    ocp_labels = @def begin
        t ∈ [0, 1], time
        x ∈ R², state
        u ∈ R, control
        x(0) == [-1, 0]
        x(1) == [0, 0]
        ẋ(t) == [x[2](t), u(t)]
        0.5∫(u(t)^2) → min
    end

    @testset "indexed lhs: same initial guess as with labels (issue example)" begin
        ig_idx = @init ocp_labels begin
            x[1](t) := -1 + t
            x[2] := 0.5
        end
        ig_lab = @init ocp_labels begin
            x₁(t) := -1 + t
            x₂ := 0.5
        end
        for τ in (0.0, 0.5, 1.0)
            @test CTModels.state(ig_idx)(τ) ≈ CTModels.state(ig_lab)(τ)
        end
    end

    @testset "indexed lhs: named components" begin
        # x = (q, v): x[1] is q, x[2] is v
        ig = @init ocp_fixed begin
            x[1](t) := sin(t)
            x[2](t) := 1 + x[1](t)
        end
        xfun = CTModels.state(ig)
        for τ in (0.0, 0.5, 1.0)
            @test xfun(τ) ≈ [sin(τ), 1 + sin(τ)]
        end
    end

    @testset "indexed lhs: time grid on one component" begin
        T = [0.0, 0.5, 1.0]
        D = [0.0, 0.5, 1.0]
        ig = @init ocp_fixed begin
            x[1](T) := D
        end
        @test CTModels.state(ig)(0.5)[1] ≈ 0.5
    end

    @testset "indexed lhs: ranges" begin
        ig = @init ocp_fixed begin
            x[1:2](t) := [t, 2t]
        end
        @test CTModels.state(ig)(0.5) ≈ [0.5, 1.0]

        ig = @init ocp_fixed begin
            x[1:2] := [1.0, 2.0]
        end
        @test CTModels.state(ig)(0.5) ≈ [1.0, 2.0]

        ig = @init ocp_fixed begin
            k = 1:2
            x[k](t) := [t, -t]
        end
        @test CTModels.state(ig)(1.0) ≈ [1.0, -1.0]
    end

    @testset "indexed lhs: variable and one-dimensional components" begin
        # w = (tf, a): w[2] is a; x and u are scalars, x[1] and u[1] are the blocks
        ig = @init ocp_var2 begin
            w[2] := 1.5
            x[1](t) := t
            u[1] := 0.2
        end
        @test CTModels.variable(ig)[2] ≈ 1.5
        @test CTModels.state(ig)(0.5) ≈ 0.5
        @test CTModels.control(ig)(0.5) ≈ 0.2

        ig = @init ocp_var2 begin
            w[1:2] := [2.0, 3.0]
        end
        @test CTModels.variable(ig) ≈ [2.0, 3.0]
    end

    @testset "indexed lhs: log string" begin
        out = mktemp() do path, io
            redirect_stdout(io) do
                @init ocp_fixed begin
                    x[1](t) := t
                end log = true
            end
            close(io)
            read(path, String)
        end
        @test occursin("x[1] = t -> t", out)
    end

    @testset "indexed lhs: run-time errors" begin
        # out of range
        @test_throws CTBase.IncorrectArgument @init ocp_fixed begin
            x[3](t) := t
        end
        @test_throws CTBase.IncorrectArgument @init ocp_fixed begin
            x[2:3] := [0.0, 0.0]
        end

        # not the state, control or variable name (q is a label)
        @test_throws CTBase.IncorrectArgument @init ocp_fixed begin
            q[1](t) := t
        end

        # same component written in two ways (relational: PreconditionError, EXC1)
        err = try
            @init ocp_fixed begin
                x[1](t) := t
                q(t) := t
            end
        catch e
            e
        end
        @test err isa CTBase.PreconditionError
        @test occursin("x[1] and q", err.reason)
        @test_throws CTBase.PreconditionError @init ocp_fixed begin
            x[1:2](t) := [t, t]
            x[2] := 0.0
        end

        # indexed component together with the whole block (detected by CTModels)
        @test_throws CTBase.IncorrectArgument @init ocp_fixed begin
            x(t) := [t, t]
            x[1] := 0.0
        end

        # time grid on a range
        T = [0.0, 1.0]
        X = [0.0 0.0; 1.0 1.0]
        @test_throws CTBase.PreconditionError @init ocp_fixed begin
            x[1:2](T) := X
        end

        # constant of the wrong length on a range
        @test_throws CTBase.IncorrectArgument @init ocp_fixed begin
            x[1:2] := [1.0]
        end
    end

    # ============================================================================
    # Tests for custom time names (time_name != "t")
    # ============================================================================

    @testset "custom time name: s instead of t" begin
        # Define an OCP with time variable named 's'
        ocp_s = @def begin
            s ∈ [0, 1], time
            x = (q, v) ∈ R², state
            u ∈ R, control
            x(0) == [-1, 0]
            x(1) == [0, 0]
            ẋ(s) == [v(s), u(s)]
            ∫(0.5u(s)^2) → min
        end

        @test CTModels.time_name(ocp_s) == "s"

        # Test 1: Valid - using s(s) := s
        ig1 = @init ocp_s begin
            u(s) := s
        end
        @test ig1 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_s, ig1)
        ufun = CTModels.control(ig1)
        @test ufun(0.0) ≈ 0.0
        @test ufun(1.0) ≈ 1.0

        # Test 2: Valid - using s for all components
        ig2 = @init ocp_s begin
            q(s) := sin(s)
            v(s) := 1.0
            u(s) := s
        end
        @test ig2 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_s, ig2)
        xfun = CTModels.state(ig2)
        x0 = xfun(0.0)
        x1 = xfun(1.0)
        @test x0[1] ≈ sin(0.0)
        @test x1[1] ≈ sin(1.0)
        @test x0[2] ≈ 1.0

        # Test 3: Invalid - using t instead of s should fail
        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_s begin
                u(t) := t
            end
        end

        # Test 4: Valid - time grids can use any name except 's'
        T = [0.0, 0.5, 1.0]
        X = [[-1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]
        U = [0.0, 0.0, 1.0]
        ig4 = @init ocp_s begin
            x(T) := X
            u(T) := U
        end
        @test ig4 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_s, ig4)

        # Test 5: Valid - mixing time functions and grids
        ig5 = @init ocp_s begin
            q(s) := sin(s)
            v(T) := [0.0, 0.5, 0.0]
            u(s) := s
        end
        @test ig5 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_s, ig5)
    end

    @testset "custom time name: tau" begin
        # Define an OCP with time variable named 'tau' (multi-character)
        ocp_tau = @def begin
            tau ∈ [0, 2], time
            x ∈ R, state
            u ∈ R, control
            ẋ(tau) == u(tau)
            x(0) == 0
            x(2) == 1
            ∫(0.5u(tau)^2) → min
        end

        @test CTModels.time_name(ocp_tau) == "tau"

        # Time-dependent function with multi-character time name
        ig1 = @init ocp_tau begin
            u(tau) := tau
        end
        @test ig1 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_tau, ig1)
        ufun = CTModels.control(ig1)
        @test ufun(0.0) ≈ 0.0
        @test ufun(1.0) ≈ 1.0

        # Constant time function with multi-character time name
        ig2 = @init ocp_tau begin
            x(tau) := 0.5
            u(tau) := 0.1
        end
        @test ig2 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_tau, ig2)
        xfun = CTModels.state(ig2)
        @test xfun(0.0) ≈ 0.5
        @test xfun(1.0) ≈ 0.5
        ufun2 = CTModels.control(ig2)
        @test ufun2(0.0) ≈ 0.1
        @test ufun2(1.0) ≈ 0.1

        # Time grids should work
        T = [0.0, 1.0, 2.0]
        X = [0.0, 0.5, 1.0]
        U = [0.5, 0.5, 0.5]
        ig3 = @init ocp_tau begin
            x(T) := X
            u(T) := U
        end
        @test ig3 isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_tau, ig3)

        # Error: wrong time variable name
        @test_throws CTBase.IncorrectArgument Base.redirect_stdout(Base.devnull) do
            @init ocp_tau begin
                u(t) := t
            end
        end
    end

    @testset "error messages for wrong time variable" begin
        ocp_s = @def begin
            s ∈ [0, 1], time
            x ∈ R, state
            u ∈ R, control
            ẋ(s) == u(s)
            ∫(u(s)^2) → min
        end

        # Capture error message when using wrong time variable
        err = nothing
        try
            Base.redirect_stdout(Base.devnull) do
                @init ocp_s begin
                    u(t) := t
                end
            end
        catch e
            err = e
        end

        @test err isa CTBase.IncorrectArgument
        @test occursin("Incorrect time variable", err.msg)
        @test err.got == "t"
        @test startswith(err.expected, "s")
        @test occursin("Use s instead of t", err.suggestion)
    end

    @testset "time-dependent alias (phi = 2pi * t)" begin
        ocp_circle = @def begin
            t ∈ [0, 1], time
            x ∈ R², state
            u ∈ R², control
            x(0) == [0, 0]
            x(1) == [1, 1]
            ẋ(t) == u(t)
            ∫(u(t)' * u(t)) → min
        end

        ig = @init ocp_circle begin
            phi = 2π * t  # Alias depending on time variable
            u(t) := [cos(phi), sin(phi)]
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_circle, ig)

        ufun = CTModels.control(ig)
        u0 = ufun(0.0)
        u1 = ufun(0.5)

        @test u0[1] ≈ cos(0.0)
        @test u0[2] ≈ sin(0.0)
        @test u1[1] ≈ cos(π)
        @test u1[2] ≈ sin(π) atol = 1e-10
    end

    @testset "time variable substitution (s = t)" begin
        ocp_circle = @def begin
            t ∈ [0, 1], time
            x ∈ R², state
            u ∈ R², control
            x(0) == [0, 0]
            x(1) == [1, 1]
            ẋ(t) == u(t)
            ∫(u(t)' * u(t)) → min
        end

        ig = @init ocp_circle begin
            s = t  # Alias for time variable
            u(s) := [cos(s), sin(s)]
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_circle, ig)

        ufun = CTModels.control(ig)
        u0 = ufun(0.0)
        u1 = ufun(0.5)

        @test u0[1] ≈ cos(0.0)
        @test u0[2] ≈ sin(0.0)
        @test u1[1] ≈ cos(0.5)
        @test u1[2] ≈ sin(0.5)
    end

    @testset "grid aliases (T, X, U as local variables)" begin
        ig = @init ocp_fixed begin
            T = [0.0, 0.5, 1.0]
            X = [[-1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]
            U = [0.0, 0.0, 1.0]
            x(T) := X
            u(T) := U
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x0[2] ≈ 0.0
        @test x1[1] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "accumulated aliases (a = t, s = a)" begin
        ocp_circle = @def begin
            t ∈ [0, 1], time
            x ∈ R², state
            u ∈ R², control
            x(0) == [0, 0]
            x(1) == [1, 1]
            ẋ(t) == u(t)
            ∫(u(t)' * u(t)) → min
        end

        ig = @init ocp_circle begin
            a = t
            s = a
            u(s) := [cos(s), sin(s)]
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_circle, ig)

        ufun = CTModels.control(ig)
        u0 = ufun(0.0)
        u1 = ufun(0.5)

        @test u0[1] ≈ cos(0.0)
        @test u0[2] ≈ sin(0.0)
        @test u1[1] ≈ cos(0.5)
        @test u1[2] ≈ sin(0.5)
    end

    @testset "grid aliases with literal arrays" begin
        ig = @init ocp_fixed begin
            X = [[-1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]
            U = [0.0, 0.0, 1.0]
            x([0.0, 0.5, 1.0]) := X
            u([0.0, 0.5, 1.0]) := U
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)

        x0 = xfun(0.0)
        x1 = xfun(1.0)
        u0 = ufun(0.0)
        u1 = ufun(1.0)

        @test x0[1] ≈ -1.0
        @test x0[2] ≈ 0.0
        @test x1[1] ≈ 0.0
        @test x1[2] ≈ 0.0
        @test u0 ≈ 0.0
        @test u1 ≈ 1.0
    end

    @testset "strict mode: unrecognized statement error" begin
        @test_throws CTBase.ParsingError Base.redirect_stdout(Base.devnull) do
            @init ocp_fixed begin
                println("This should fail")
            end
        end
    end

    # ============================================================================
    # Tests for cross-spec substitution
    # ============================================================================

    @testset "cross-spec: temporal → temporal (basic)" begin
        ig = @init ocp_fixed begin
            q(t) := sin(t)
            v(t) := 1.0 + q(t)
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        for τ in (0.0, 0.5, 1.0)
            x = xfun(τ)
            @test x[1] ≈ sin(τ)
            @test x[2] ≈ 1.0 + sin(τ)
        end
    end

    @testset "cross-spec: temporal → temporal → temporal (transitive chain)" begin
        ig = @init ocp_fixed begin
            q(t) := sin(t)
            v(t) := 1.0 + q(t)
            u(t) := t + v(t)^2
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)
        for τ in (0.0, 0.5, 1.0)
            x = xfun(τ)
            u = ufun(τ)
            @test x[1] ≈ sin(τ)
            @test x[2] ≈ 1.0 + sin(τ)
            @test u ≈ τ + (1.0 + sin(τ))^2
        end
    end

    @testset "cross-spec: constant → temporal" begin
        ig = @init ocp_fixed begin
            q := -1.0
            v(t) := q + sin(t)
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        for τ in (0.0, 0.5, 1.0)
            x = xfun(τ)
            @test x[2] ≈ -1.0 + sin(τ)
        end
    end

    @testset "cross-spec: constant → constant" begin
        ig = @init ocp_var2 begin
            tf := 1.0
            a := tf + 0.5
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_var2, ig)

        v = CTModels.variable(ig)
        @test v[1] ≈ 1.0
        @test v[2] ≈ 1.5
    end

    @testset "cross-spec: mixed aliases and cross-spec refs" begin
        ig = @init ocp_fixed begin
            A = 2.0
            q(t) := A * sin(t)
            v(t) := q(t) + 1.0
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)

        xfun = CTModels.state(ig)
        for τ in (0.0, 0.5, 1.0)
            x = xfun(τ)
            @test x[1] ≈ 2.0 * sin(τ)
            @test x[2] ≈ 2.0 * sin(τ) + 1.0
        end
    end

    @testset "cross-spec: custom time name s" begin
        ocp_s = @def begin
            s ∈ [0, 1], time
            x = (q, v) ∈ R², state
            u ∈ R, control
            x(0) == [-1, 0]
            x(1) == [0, 0]
            ẋ(s) == [v(s), u(s)]
            ∫(0.5u(s)^2) → min
        end

        ig = @init ocp_s begin
            q(s) := sin(s)
            v(s) := 1.0 + q(s)
            u(s) := s + v(s)
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_s, ig)

        xfun = CTModels.state(ig)
        ufun = CTModels.control(ig)
        for τ in (0.0, 0.5, 1.0)
            x = xfun(τ)
            u = ufun(τ)
            @test x[1] ≈ sin(τ)
            @test x[2] ≈ 1.0 + sin(τ)
            @test u ≈ τ + 1.0 + sin(τ)
        end
    end

    @testset "cross-spec: no substitution across different args (grid spec)" begin
        T = [0.0, 0.5, 1.0]
        Dq = [0.0, 0.5, 1.0]

        ig = @init ocp_fixed begin
            q(T) := Dq
            v(t) := 1.0
        end

        @test ig isa CTModels.AbstractInitialGuess
        CTModels.validate_initial_guess(ocp_fixed, ig)
    end
end
