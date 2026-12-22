# ConstraintLearning

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaConstraints.github.io/ConstraintLearning.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaConstraints.github.io/ConstraintLearning.jl/dev)
[![Build Status](https://github.com/JuliaConstraints/ConstraintLearning.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaConstraints/ConstraintLearning.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaConstraints/ConstraintLearning.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaConstraints/ConstraintLearning.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/invenia/BlueStyle)
[![ColPrac: Contributor's Guide on Collaborative Practices for Community Packages](https://img.shields.io/badge/ColPrac-Contributor's%20Guide-blueviolet)](https://github.com/SciML/ColPrac)
[![PkgEval](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/C/ConstraintLearning.svg)](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/report.html)

ConstraintLearning learns penalty functions from examples. Use `icn` to fit
a compositional network or `qubo` to fit a quadratic penalty matrix.

## Learn a quadratic penalty

For two binary variables, assign a penalty of one when both are set and
zero otherwise. Each row is one training example.

```julia
using ConstraintLearning

rows = [[0, 0], [0, 1], [1, 0], [1, 1]]
penalty(x) = Float64(x[1] * x[2])
optimizer = QUBOGradientOptimizer(binarization = :none, η = 0.1, precision = 10)
Q = qubo(rows, penalty; optimizer, penalty_space = :source)
@assert size(Q) == (2, 2)
scores = [x' * Q * x for x in rows]
```

The scores are fitted values. Compare them with the target penalties before
using the matrix. For nonbinary variables, choose `:one_hot` or `:domain_wall`
and keep `penalty_space = :source` if the callback expects original values.
The default `:encoded` passes binary features to the callback instead.

For a feature vector `x` and target `y`, the gradient of the squared error
with respect to `Q` is `2 * (x' * Q * x - y) * x * x'`. Only the quadratic
model is differentiated, so the penalty callback can use discrete logic.

## Citing

See [`CITATION.bib`](CITATION.bib) for the relevant reference(s).
