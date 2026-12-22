using Test
using TestItemRunner
using TestItems
import ConstraintLearning as CL

@testset "Package tests: ConstraintLearning" begin
    @testset "QUBO gradient by central differences" begin
        Q = [0.1 0.2 0.3; 0.4 0.5 0.6; 0.7 0.8 0.9]
        h = 1e-5
        η = 0.05
        for x in (Bool[1, 0, 1], [1.5, -0.5, 2.0]), target in (0.75, 10.0)
            updated = CL._gradient_step!(copy(Q), x, target, η)
            for k in CartesianIndices(Q)
                plus, minus = copy(Q), copy(Q)
                plus[k] += h
                minus[k] -= h
                numerical = (CL.loss(x, target, plus) - CL.loss(x, target, minus)) / (2h)
                @test (Q[k] - updated[k]) / η≈numerical atol=1e-8 rtol=1e-8
            end
        end
    end
    @testset "Reusable QUBO feature storage" begin
        Q = [0.1 0.2 0.3; 0.4 0.5 0.6; 0.7 0.8 0.9]
        features = zeros(3)
        bytes(Q, x, v) = @allocated CL._gradient_step!(Q, x, 0.75, 0.05, v)
        for x in (Bool[1, 0, 1], falses(3), trues(3), Bool[0, 1, 0])
            expected = CL._gradient_step!(copy(Q), x, 0.75, 0.05)
            @test CL._gradient_step!(Q, x, 0.75, 0.05, features) ≈ expected
            @test features == x
            bytes(Q, x, features)
            @test bytes(Q, x, features) == 0
        end
        @test_throws DimensionMismatch CL._gradient_step!(Q, trues(2), 0.75, 0.05, features)
    end
    include("penalty_library.jl")
    include("moi_affine_grammar.jl")
    include("Aqua.jl")
    include("TestItemRunner.jl")
end
