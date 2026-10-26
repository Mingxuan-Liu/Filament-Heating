# Generate emissivity tables through Python, deriving the cold ionization fraction
# from schure_curve.jl. Run: julia --project=. tools/make_emissivity_tables.jl
using TOML

const REPO = normpath(joinpath(@__DIR__, ".."))
cd(REPO)

if !@isdefined(_SCHURE_CURVE_LOADED)
    include(joinpath(REPO, "schure_curve.jl"))   # guarded: defines, does not run
    const _SCHURE_CURVE_LOADED = true
end

"""
    schure_cold_ionfrac(; T_split = 1.0e4, table3, table2) -> (f_i, provenance)

The cold-branch ionisation fraction `f_i = n_e/n_H` used below `T_split`,
obtained by the construction `generate_schure_curve` uses: invert Schure+09
Table 3 (Dalgarno & McCray 1972) in `f_i` at `T_split` until its `Lambda_hd`
equals the Table-2 CIE `Lambda_hd` there.  Returns the value together with a
one-line provenance string that is stamped into every generated table header.
"""
function schure_cold_ionfrac(; T_split::Real = 1.0e4,
                              table3::AbstractString = joinpath(REPO, "setups", "schure_dm72_lowT_table3.txt"),
                              table2::AbstractString = joinpath(REPO, "setups", "schure_cie_table2.txt"))
    tab3 = read_schure_table(table3)
    cie  = read_cie_table(table2)
    logLhd_split_cie = _interp1(log10(T_split), cie.logT, cie.logLhd)
    logfi = find_logfi(tab3, log10(T_split), logLhd_split_cie)
    fi = 10.0^logfi
    prov = "schure_curve.jl::find_logfi(Table3, log10($(T_split)), Table2 CIE log10(Lambda_hd)=" *
           "$(round(logLhd_split_cie, digits = 4))) => log10(f_i) = $(round(logfi, digits = 4))"
    return fi, prov
end

function main()
    cfg_path = joinpath(REPO, "emission_config.toml")
    cfg = TOML.parsefile(cfg_path)

    fi, prov = schure_cold_ionfrac()
    println("Cold-branch ionisation fraction extracted from schure_curve.jl:")
    println("  f_i = ", fi)
    println("  ", prov)

    venv_py = joinpath(REPO, "tools", ".venv-atomdb", "bin", "python")
    isfile(venv_py) || error("""
        AtomDB venv missing: $venv_py
        Create it once with:
            python3 -m venv tools/.venv-atomdb
            tools/.venv-atomdb/bin/python -m pip install pyatomdb
            tools/.venv-atomdb/bin/python tools/setup_atomdb.py""")

    atomdb_root = get(ENV, "ATOMDB", joinpath(homedir(), "atomdb"))
    isdir(atomdb_root) || error("AtomDB data not found at $atomdb_root; run tools/setup_atomdb.py")

    outdir = joinpath(REPO, "setups", "emissivity_tables")
    mkpath(outdir)

    # Fold atomic coefficients into the solver's fixed-composition convention.
    ne_nh_fixed = MU_H / MU_E
    println("  (n_e/n_H)_FI = ", ne_nh_fixed, "   (MU_H/MU_E from parameters.jl; ",
            "its reciprocal is schure_curve.jl's conv = ", MU_E / MU_H, ")")

    cmd = Cmd(`$venv_py $(joinpath(REPO, "tools", "make_emissivity_tables.py"))
               --config $cfg_path
               --fi-cold $fi
               --fi-source $prov
               --ne-nh-fixed $ne_nh_fixed
               --outdir $outdir`)
    cmd = setenv(cmd, merge(ENV, Dict("ATOMDB" => atomdb_root)))
    println("\nRunning generator …\n")
    run(cmd)

    println("\nTables in $outdir:")
    for f in sort(readdir(outdir))
        println("  ", f)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
