# Convert native FFT shell products to densities before interpolation.
if !@isdefined(compensated_shell_densities)

"""
    compensated_shell_densities(spectra, L; magnetic_only=false) → (kn, Ek, Mk) or (kn, Mk)

Return the compensated energy per unit angular wavenumber for each native shell.
`kn` is the dimensionless bin centre kL/(2π), while k and Δk in the ordinate
k^(5/3) S/Δk use inverse code length. New reductions store shell energies S and
explicit k edges. Legacy reductions stored k^(5/3) S at the same geometric bin
centres, along with spline samples which do not enter the conversion. A
magnetic-only reduction needs no kinetic field when `magnetic_only=true`.
"""
function compensated_shell_densities(spectra, L::Real; magnetic_only::Bool=false)
    isfinite(L) && L > 0 || throw(ArgumentError("box length L must be finite and positive"))
    hasproperty(spectra, :kn) || throw(ArgumentError("missing native spectrum centres kn"))
    kn = spectra.kn
    kn isa AbstractVector && !isempty(kn) &&
        all(x -> isfinite(x) && x > 0, kn) && all(>(0), diff(kn)) ||
        throw(ArgumentError("native spectrum centres must be finite, positive and increasing"))
    k = kn .* (2π / L)
    new_fields = (:k_edges, :kinetic_shell_energy, :magnetic_shell_energy)
    if any(f -> hasproperty(spectra, f), new_fields)
        hasproperty(spectra, :k_edges) && hasproperty(spectra, :magnetic_shell_energy) ||
            throw(ArgumentError("missing explicit shell edges or shell energies"))
        any(f -> hasproperty(spectra, f), (:Ek, :Mk, :kn_s, :Ek_s, :Mk_s)) &&
            throw(ArgumentError("cache mixes explicit and legacy spectrum products"))
        edges = spectra.k_edges
        edges isa AbstractVector && length(edges) == length(k) + 1 &&
            all(x -> isfinite(x) && x > 0, edges) && all(>(0), diff(edges)) ||
            throw(ArgumentError("expected one more positive increasing angular edge than centres"))
        centres = sqrt.(edges[1:end-1] .* edges[2:end])
        all(isapprox.(k, centres; rtol = 1e-10)) ||
            throw(ArgumentError("kL/(2π) centres disagree with angular spectrum edges and L"))
        factor = k .^ (5 / 3) ./ diff(edges)
        magnetic_key, kinetic_key = :magnetic_shell_energy, :kinetic_shell_energy
    else
        length(k) >= 2 ||
            throw(ArgumentError("cannot recover a legacy single shell width from its centre alone"))
        # For uniformly spaced log edges and geometric centres, adjacent centres
        # have log separation h and Δk_i = k_i [exp(h/2) − exp(−h/2)].
        log_kn = log.(kn)
        h = (last(log_kn) - first(log_kn)) / (length(kn) - 1)
        all(isapprox.(diff(log_kn), h; rtol = 1e-10)) ||
            throw(ArgumentError("legacy native centres do not form the expected uniform log grid"))
        factor = 1 ./ (k .* (2sinh(h / 2)))
        magnetic_key, kinetic_key = :Mk, :Ek
    end
    function scaled_energy(key)
        hasproperty(spectra, key) || throw(ArgumentError("missing native spectrum field $key"))
        channel = getproperty(spectra, key)
        channel isa AbstractVector && length(channel) == length(k) &&
            all(x -> isfinite(x) && x >= 0, channel) ||
            throw(ArgumentError("spectral energies must be finite, nonnegative and match the centres"))
        return channel .* factor
    end
    Mk = scaled_energy(magnetic_key)
    magnetic_only && return (kn = kn, Mk = Mk)
    return (kn = kn, Ek = scaled_energy(kinetic_key), Mk = Mk)
end

end # include guard
