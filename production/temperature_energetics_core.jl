"""Additive, volume-aware temperature energetics from physical cell quantities.

No snapshot reader, smoothing, source evaluator, or plotting dependency lives here.
Inputs are cgs (K, g cm^-3, cm^3, erg cm^-3 s^-1); synthetic tests may use
any mutually consistent units. Positive finite density, temperature, and cell
volume and finite nonnegative source rates are required for every cell.
"""
module TemperatureEnergetics

export reduce_cells, init_accumulator, update_cells!, merge_accumulators!,
       finalize_accumulator, ADDITIVE_KEYS, safe_ratio

const ADDITIVE_KEYS = ("count", "V", "M", "Q_eta", "Q_nu", "Q_tot", "L", "G")
const SUM_KEYS = ADDITIVE_KEYS[2:end]
const CHANNELS = ("eta", "nu", "tot")

"""Ordinary IEEE division: keep true zeros, NaN for 0/0, Inf for positive/0."""
safe_ratio(a::Real, b::Real) = Float64(a) / Float64(b)

mutable struct Accumulator
    edges::Vector{Float64}
    temperature_edges::Vector{Float64}
    T0::Float64
    counts::Vector{Int64}
    sums::Matrix{Float64}
    corrections::Matrix{Float64}
end

function init_accumulator(; edges = collect(range(-3.0, 2.0; length = 129)), T0 = 1e6)
    e = Float64.(collect(edges))
    length(e) >= 2 || throw(ArgumentError("at least two temperature edges are required"))
    all(isfinite, e) && all(>(0), diff(e)) || throw(ArgumentError("edges must be finite and strictly increasing"))
    t = Float64(T0)
    isfinite(t) && t > 0 || throw(ArgumentError("T0 must be finite and positive"))
    # Round physical thresholds only once; ordinary Float64 exponentiation can
    # turn the exact 10^4 K boundary into 10000.000000000002 K.
    te = [Float64(BigFloat(t) * BigFloat(10)^BigFloat(x)) for x in e]
    all(isfinite, te) && all(>(0), te) && all(>(0), diff(te)) || throw(ArgumentError("physical temperature edges must be finite, positive, and distinct"))
    # Extra slots are independently accumulated whole box, underflow, overflow,
    # exact inclusive 8000--30000 K window, and zero-cooling cells.
    slots = length(e) - 1 + 5
    Accumulator(e, te, t, zeros(Int64, slots), zeros(7, slots), zeros(7, slots))
end

# Neumaier compensation retains small positive contributions without an
# arbitrary floor. Compensated whole-box sums are independent of binned sums.
@inline function add_number!(a::Accumulator, row::Int, slot::Int, value::Float64)
    previous = a.sums[row, slot]
    total = previous + value
    a.corrections[row, slot] += abs(previous) >= abs(value) ?
        (previous - total) + value : (value - total) + previous
    a.sums[row, slot] = total
    nothing
end

@inline function add_cell!(a::Accumulator, slot::Int, values::NTuple{7,Float64})
    a.counts[slot] += 1
    for row in 1:7
        add_number!(a, row, slot, values[row])
    end
    nothing
end

@inline cell_volume(dV::Real, i::Int) = Float64(dV)
@inline cell_volume(dV, i::Int) = Float64(dV[i])

"""Validate and append a block of cells, counting each supplied cell once.

The caller must supply active physical cells only. Bins use physical thresholds
T0*10^edges, equivalent to x=log10(T/T0); this avoids round-trip logarithm
ambiguity for cells exactly on a stored edge. Every interval is [left,right),
except the final interval which includes its right endpoint. Invalid data cause
an error before any cell in that block is accumulated; no cells are excluded.
"""
function update_cells!(a::Accumulator, T, rho, dV, ohm, visc, cooling, bg)
    n = length(T)
    for (name, field) in (("density", rho), ("Ohmic", ohm), ("viscous", visc), ("cooling", cooling), ("background", bg))
        length(field) == n || throw(DimensionMismatch("$name has $(length(field)) cells; temperature has $n"))
    end
    dV isa Real || length(dV) == n || throw(DimensionMismatch("cell volumes do not match temperature"))
    # Validation is a separate pass so a bad block cannot partly modify a cache.
    for i in 1:n
        t, r, v = Float64(T[i]), Float64(rho[i]), cell_volume(dV, i)
        isfinite(t) && t > 0 || throw(ArgumentError("invalid temperature at supplied cell $i: $t"))
        isfinite(r) && r > 0 || throw(ArgumentError("invalid density at supplied cell $i: $r"))
        isfinite(v) && v > 0 || throw(ArgumentError("invalid cell volume at supplied cell $i: $v"))
        isfinite(r*v) || throw(ArgumentError("mass overflow at supplied cell $i"))
        for (name, field) in (("Ohmic", ohm), ("viscous", visc), ("cooling", cooling), ("background", bg))
            rate = Float64(field[i])
            isfinite(rate) && rate >= 0 || throw(ArgumentError("invalid $name rate at supplied cell $i: $rate"))
            isfinite(rate*v) || throw(ArgumentError("integrated $name overflow at supplied cell $i"))
        end
        isfinite((Float64(ohm[i]) + Float64(visc[i]))*v) || throw(ArgumentError("total heating overflow at supplied cell $i"))
    end
    nb = length(a.edges) - 1
    for i in 1:n
        t, r, v = Float64(T[i]), Float64(rho[i]), cell_volume(dV, i)
        hη, hν, c, g = Float64(ohm[i]), Float64(visc[i]), Float64(cooling[i]), Float64(bg[i])
        values = (v, r*v, hη*v, hν*v, (hη+hν)*v, c*v, g*v)
        add_cell!(a, nb+1, values)
        slot = if t < a.temperature_edges[1]
            nb+2
        elseif t > a.temperature_edges[end]
            nb+3
        else
            min(searchsortedlast(a.temperature_edges, t), nb)
        end
        add_cell!(a, slot, values)
        8000.0 <= t <= 30000.0 && add_cell!(a, nb+4, values)
        c == 0.0 && add_cell!(a, nb+5, values)
    end
    a
end

"""Merge only additive accumulators with exactly matching bins and T0."""
function merge_accumulators!(a::Accumulator, b::Accumulator)
    a.edges == b.edges && a.T0 == b.T0 || throw(ArgumentError("cannot merge different temperature bins or T0"))
    a === b && throw(ArgumentError("cannot merge an accumulator into itself"))
    a.counts .+= b.counts
    for slot in axes(a.sums, 2), row in axes(a.sums, 1)
        add_number!(a, row, slot, b.sums[row, slot])
        add_number!(a, row, slot, b.corrections[row, slot])
    end
    a
end

function finalize_accumulator(a::Accumulator)
    nb = length(a.edges) - 1
    sums = a.sums .+ a.corrections
    all(isfinite, sums) || error("nonfinite accumulated quantities; scientific result rejected")
    bins = Dict{String,Any}("count" => copy(a.counts[1:nb]))
    for (row, name) in enumerate(SUM_KEYS)
        bins[name] = copy(sums[row, 1:nb])
    end
    function totals(slot)
        d = Dict{String,Any}("count" => a.counts[slot])
        for (row, name) in enumerate(SUM_KEYS)
            d[name] = sums[row, slot]
        end
        d
    end
    whole, under, over, window, zero_cooling = (totals(nb+k) for k in 1:5)
    dx = diff(a.edges)
    derived = Dict{String,Any}()
    baseline = Dict{String,Any}()
    for (label, key) in (("eta", "Q_eta"), ("nu", "Q_nu"), ("tot", "Q_tot"), ("rad", "L"), ("bg", "G"))
        derived["P_"*label] = bins[key] ./ dx
    end
    for channel in CHANNELS
        q = "Q_"*channel
        baseline["s_"*channel] = safe_ratio(whole[q], whole["M"])
        baseline["h_"*channel] = safe_ratio(whole[q], whole["V"])
        derived["R_"*channel] = bins[q] ./ bins["L"]
        derived["s_"*channel] = bins[q] ./ bins["M"]
        derived["h_"*channel] = bins[q] ./ bins["V"]
        derived["E_M_"*channel] = derived["s_"*channel] ./ baseline["s_"*channel]
        derived["E_V_"*channel] = derived["h_"*channel] ./ baseline["h_"*channel]
    end
    derived["p_V"] = bins["V"] ./ (whole["V"] .* dx)
    derived["p_M"] = bins["M"] ./ (whole["M"] .* dx)
    derived["p_Q"] = bins["Q_tot"] ./ (whole["Q_tot"] .* dx)
    derived["mean_cooling_V"] = bins["L"] ./ bins["V"]
    derived["mean_density_V"] = bins["M"] ./ bins["V"]
    fractions = Dict{String,Any}("f_V" => safe_ratio(window["V"], whole["V"]), "f_M" => safe_ratio(window["M"], whole["M"]))
    for channel in CHANNELS
        f = safe_ratio(window["Q_"*channel], whole["Q_"*channel])
        fractions["f_Q_"*channel] = f
        fractions["E_M_"*channel] = safe_ratio(f, fractions["f_M"])
        fractions["E_V_"*channel] = safe_ratio(f, fractions["f_V"])
    end
    # Absolute and dimensionless residuals are both retained. A zero reference
    # and zero residual produce an explicitly exact zero in this diagnostic.
    residuals = Dict{String,Any}()
    for key in ADDITIVE_KEYS
        recovered = sum(bins[key]) + under[key] + over[key]
        delta = recovered - whole[key]
        residuals[key*"_absolute"] = delta
        residuals[key*"_relative"] = whole[key] == 0 ? (delta == 0 ? 0.0 : Inf) : abs(delta)/abs(whole[key])
    end
    units = Dict("count" => "cell", "V" => "cm^3", "M" => "g", "Q_eta" => "erg s^-1", "Q_nu" => "erg s^-1", "Q_tot" => "erg s^-1", "L" => "erg s^-1", "G" => "erg s^-1", "P" => "erg s^-1 dex^-1", "s" => "erg g^-1 s^-1", "h" => "erg cm^-3 s^-1", "temperature" => "K", "ratio" => "dimensionless")
    Dict{String,Any}("edges" => copy(a.edges), "temperature_edges_K" => copy(a.temperature_edges), "T0" => a.T0, "bins" => bins,
        "whole" => whole, "underflow" => under, "overflow" => over, "window" => window,
        "zero_cooling" => zero_cooling, "derived" => derived, "box_baselines" => baseline,
        "window_fractions" => fractions, "partition_residuals" => residuals, "units" => units,
        "invalid_cell_policy" => "fail before accumulation of a block; no exclusions",
        "inclusion_rule" => "left-inclusive right-exclusive; final right edge inclusive",
        "window_K" => [8000.0, 30000.0], "summation" => "Float64 Neumaier compensated; whole box accumulated independently")
end

function reduce_cells(T, rho, dV, ohm, visc, cooling, bg; kwargs...)
    a = init_accumulator(; kwargs...)
    update_cells!(a, T, rho, dV, ohm, visc, cooling, bg)
    finalize_accumulator(a)
end

end # module
