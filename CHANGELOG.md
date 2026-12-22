# Changelog

## 1.0.0

Train reusable penalty functions and validate them on held-out assignments.
Use the analytical QUBO gradient without Flux.

Port the affine bridge grammar to the optional `ConstraintLearningMOIExt`
(weak dependency on MathOptInterface), preserving `learn_bridge_composition`,
the three generators, evaluation and conversion. ConstraintProgrammingExtensions
becomes a test-only dependency on the public 0.8.0 line from General.

## 0.1.15

Support Julia 1.12 in the package, documentation and performance environments.

## 0.1.14

Allow the XCSP3 extension to load with XCSP3 0.0.6.

## 0.1.13

Validate learned penalties against held-out assignments and register them in a
reusable library with a semantic version and an explicit scope.

## 0.1.12

Use an analytical gradient for quadratic training and check it against
central finite differences. Reuse conversion storage for Boolean samples.
Load Metaheuristics integration through an optional extension.
