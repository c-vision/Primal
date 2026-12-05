# jump.jl — PrimalSolver.Optimizer through JuMP, on small problems with known answers.
#
#     julia --project=julia/test julia/test/jump.jl

module TestPrimalJuMP

using Test
using JuMP
import PrimalSolver

const TOL = 1e-6

function runtests()
    @testset "JuMP" begin
        @testset "solver attributes" begin
            m = Model(PrimalSolver.Optimizer)
            @test solver_name(m) == "PrimalSolver"
            @test PrimalSolver.version() >= v"0.1.8"
            set_silent(m)
            set_time_limit_sec(m, 10.0)
            @test time_limit_sec(m) == 10.0
        end

        @testset "LP" begin
            # max 3x + 2y  s.t.  x + y <= 4, x + 3y <= 6, x <= 3.5, x, y >= 0: optimum
            # (3.5, 0.5) with c1 and the bound on x active, c2 slack (unique duals)
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, 0 <= x <= 3.5)
            @variable(m, y >= 0)
            @constraint(m, c1, x + y <= 4)
            @constraint(m, c2, x + 3y <= 6)
            @objective(m, Max, 3x + 2y)
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test primal_status(m) == FEASIBLE_POINT
            @test dual_status(m) == FEASIBLE_POINT
            @test objective_value(m) ≈ 11.5 atol = TOL
            @test value(x) ≈ 3.5 atol = TOL
            @test value(y) ≈ 0.5 atol = TOL
            @test shadow_price(c1) ≈ 2 atol = TOL
            @test shadow_price(c2) ≈ 0 atol = TOL
            @test reduced_cost(x) ≈ 1 atol = TOL
        end

        @testset "MILP" begin
            # knapsack: max 5a + 4b + 3c  s.t.  2a + 3b + c <= 5, binary
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, z[1:3], Bin)
            @constraint(m, 2z[1] + 3z[2] + z[3] <= 5)
            @objective(m, Max, 5z[1] + 4z[2] + 3z[3])
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test objective_value(m) ≈ 9 atol = TOL
            @test round.(Int, value.(z)) == [1, 1, 0]
            @test dual_status(m) == NO_SOLUTION
        end

        @testset "QP" begin
            # min (x-1)^2 + (y-2)^2  s.t.  x + y == 1
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, x); @variable(m, y)
            @constraint(m, c, x + y == 1)
            @objective(m, Min, (x - 1)^2 + (y - 2)^2)
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test value(x) ≈ 0 atol = 1e-5
            @test value(y) ≈ 1 atol = 1e-5
            @test objective_value(m) ≈ 2 atol = 1e-5
        end

        @testset "SOC" begin
            # min t  s.t.  ||(x - 1, y - 2)|| <= t, x + y == 0
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, t); @variable(m, x); @variable(m, y)
            @constraint(m, [t; x - 1; y - 2] in SecondOrderCone())
            @constraint(m, x + y == 0)
            @objective(m, Min, t)
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test objective_value(m) ≈ 3 / sqrt(2) atol = 1e-5
            @test value(x) ≈ -0.5 atol = 1e-5
            @test value(y) ≈ 0.5 atol = 1e-5
        end

        @testset "exponential cone" begin
            # max x  s.t.  exp(x) <= 2   i.e. (x, 1, 2) in ExponentialCone
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, x)
            @constraint(m, [x, 1, 2] in MOI.ExponentialCone())
            @objective(m, Max, x)
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test value(x) ≈ log(2) atol = 1e-5
        end

        @testset "exponential loss with a quadratic penalty" begin
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, x)
            @variable(m, r)
            @variable(m, t[1:2])
            c1 = @constraint(m, [x, 1, t[1]] in MOI.ExponentialCone())
            c2 = @constraint(m, [-x, 1, t[2]] in MOI.ExponentialCone())
            c3 = @constraint(m, [r, 1, x] in RotatedSecondOrderCone())
            @objective(m, Min, sum(t) + r)
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test abs(objective_value(m) - 2) <= 1e-8
            xx, rr, tt = value(x), value(r), value.(t)
            @test maximum((exp(xx) - tt[1], exp(-xx) - tt[2], xx^2 - 2rr, -rr)) <= 1e-8
            p, q, d = dual(c1), dual(c2), dual(c3)
            @test maximum(abs, (p[1] - q[1] + d[3], d[1] - 1, p[3] - 1, q[3] - 1)) <= 1e-8
            for (multiplier, point) in ((p, [xx, 1, tt[1]]), (q, [-xx, 1, tt[2]]))
                u, v, w = multiplier
                @test u < 0 && -u * exp(v / u) <= exp(1) * w + 1e-8
                @test abs(sum(multiplier .* point)) <= 1e-8
            end
            @test maximum((-d[1], -d[2], d[3]^2 - 2d[1]*d[2])) <= 1e-8
            @test abs(sum(d .* [rr, 1, xx])) <= 1e-8
            @test abs(objective_value(m) - dual_objective_value(m)) <= 1e-8
        end

        @testset "semidefinite cone" begin
            m = Model(PrimalSolver.Optimizer)
            @variable(m, t)
            block = @constraint(m, [t 2 -1; 2 1 0; -1 0 1] in PSDCone())
            @objective(m, Min, t)
            optimize!(m)
            @test termination_status(m) == MOI.OPTIMAL
            @test value(t) ≈ 5 atol=1e-8
            normal = [1, -2, 1]
            @test dual(block) ≈ normal * normal' atol=1e-8
        end

        @testset "infeasible LP" begin
            m = Model(PrimalSolver.Optimizer); set_silent(m)
            @variable(m, x >= 1)
            @constraint(m, x <= 0)
            @objective(m, Min, x)
            optimize!(m)
            @test termination_status(m) in (INFEASIBLE, INFEASIBLE_OR_UNBOUNDED)
            @test primal_status(m) != FEASIBLE_POINT
        end
    end
end

end  # module

TestPrimalJuMP.runtests()
