using Test
include(joinpath(@__DIR__, "..", "scripts", "render_paper_energetics.jl"))

@testset "Immutable Figure 11 archive" begin
    path = joinpath(REPO_ROOT, "reference", "temperature_energetics", "00050.h5")
    cache = paper_energetics_cache(path)
    @test cache["metadata"]["run"] == "1024_eta8e-4"
    @test cache["metadata"]["snapshot"] == 50
    @test cache["metadata"]["time"] == 5.0
    mktemp() do altered, io
        write(io, read(path))
        write(io, UInt8(0))
        close(io)
        @test_throws r"checksum mismatch" paper_energetics_cache(altered)
    end
end
