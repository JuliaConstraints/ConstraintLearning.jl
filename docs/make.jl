using Documenter, ConstraintLearning
makedocs(;
    root = @__DIR__,
    modules = [ConstraintLearning],
    sitename = "ConstraintLearning.jl",
    remotes = nothing,
    format = Documenter.HTML(prettyurls = false, edit_link = nothing, repolink = nothing),
    pages = ["Learning a penalty" => "index.md", "API" => "api.md"]
)
