# Summarize exact native-cell sums in the paper's inclusive temperature window.
function paper_measurement_values(cache)
    m=cache["metadata"]; r=cache["primary"]
    r["window_K"] == [8000.0,30000.0] || error("Expected the 8000 to 30000 K window")
    whole, window=r["whole"],r["window"]
    for key in ("V","M","Q_eta","Q_nu","Q_tot","L")
        isfinite(whole[key]) && whole[key]>0 && isfinite(window[key]) &&
            0<=window[key]<=whole[key]*(1+2e-10) || error("Invalid $key budget")
    end
    for scope in (whole,window)
        isapprox(scope["Q_eta"]+scope["Q_nu"],scope["Q_tot"];rtol=2e-10) ||
            error("Heating channels do not sum to total heating")
    end
    window["Q_tot"]>0 && window["Q_eta"]>0 || error("Window heating is zero")
    fractions=Dict(key=>window[key]/whole[key] for key in ("V","M","Q_eta","Q_nu","Q_tot"))
    for (key,stored) in (("V","f_V"),("M","f_M"),("Q_eta","f_Q_eta"),
                         ("Q_nu","f_Q_nu"),("Q_tot","f_Q_tot"))
        isapprox(fractions[key],r["window_fractions"][stored];rtol=2e-10,atol=0) ||
            error("Stored $stored disagrees with additive sums")
    end
    injection=m["dedt_code"]*m["unit_pressure_cgs"]*m["unit_length_cgs"]^3/m["unit_time_cgs"]
    isfinite(injection) && injection>=0 || error("Invalid turbulent injection power")
    return Dict{String,Any}(
        "volume_fraction"=>fractions["V"], "mass_fraction"=>fractions["M"],
        "ohmic_heating_fraction"=>fractions["Q_eta"],
        "viscous_heating_fraction"=>fractions["Q_nu"],
        "total_heating_fraction"=>fractions["Q_tot"],
        "heating_per_volume_enhancement"=>fractions["Q_tot"]/fractions["V"],
        "heating_per_mass_enhancement"=>fractions["Q_tot"]/fractions["M"],
        "ohmic_share_of_window_heating"=>window["Q_eta"]/window["Q_tot"],
        "viscous_share_of_window_heating"=>window["Q_nu"]/window["Q_tot"],
        "window_viscous_to_ohmic"=>window["Q_nu"]/window["Q_eta"],
        "injection_power_erg_s"=>injection,
        "domain_cooling_power_erg_s"=>whole["L"],
        "injection_to_domain_cooling"=>injection/whole["L"])
end

function write_paper_measurements(cache; output_dir=nothing)
    m=cache["metadata"]; values=paper_measurement_values(cache)
    dir=isnothing(output_dir) ? joinpath(REPO_ROOT,"results","paper_measurements",m["run"]) : output_dir
    mkpath(dir)
    report=Dict("run"=>m["run"],"snapshot"=>m["snapshot"],"time_code"=>m["time"],
        "time_eddy"=>m["time_eddy"],"grid"=>m["grid"],"temperature_window_K"=>[8000.0,30000.0],
        "temporal_averaging"=>false,"reduction_code_sha256"=>m["code_sha256"],
        "measurements"=>values,"whole_domain"=>cache["primary"]["whole"],
        "temperature_window"=>cache["primary"]["window"])
    path=joinpath(dir,"measurements.toml")
    open(io->TOML.print(io,report;sorted=true),path,"w")
    open(joinpath(dir,"measurements.md"),"w") do io
        println(io,"# Cold-gas fractions and heating budget\n")
        println(io,"Run `",m["run"],"`, snapshot `",lpad(string(m["snapshot"]),5,'0'),
                "`, code time ",m["time"]," (",m["time_eddy"]," eddy times).")
        println(io,"\nThese are instantaneous measurements in the inclusive 8000 to 30000 K window.\n")
        println(io,"| Measurement | Value |\n|---|---:|")
        for (label,key) in (("Fraction of domain volume","volume_fraction"),
            ("Fraction of domain mass","mass_fraction"),
            ("Fraction of total Ohmic heating","ohmic_heating_fraction"),
            ("Fraction of total viscous heating","viscous_heating_fraction"),
            ("Fraction of total dissipative heating","total_heating_fraction"),
            ("Heating per volume relative to the domain mean","heating_per_volume_enhancement"),
            ("Heating per mass relative to the domain mean","heating_per_mass_enhancement"),
            ("Ohmic share of heating within the window","ohmic_share_of_window_heating"),
            ("Viscous share of heating within the window","viscous_share_of_window_heating"),
            ("Viscous/Ohmic heating within the window","window_viscous_to_ohmic"),
            ("Turbulent injection power / domain radiative cooling","injection_to_domain_cooling"))
            println(io,"| ",label," | ",values[key]," |")
        end
        println(io,"\n`measurements.toml` contains the corresponding powers and additive totals.")
    end
    return path
end
