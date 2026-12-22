@testset "Aqua.jl" begin
    import Aqua
    import ConstraintLearning

    Aqua.test_all(ConstraintLearning)
end
