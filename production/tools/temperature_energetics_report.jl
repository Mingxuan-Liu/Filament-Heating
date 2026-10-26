# Write exact additive measurements and normalization checks.
function write_temperature_energetics_measurements(caches,run)
    dir=joinpath(REPO_ROOT,"results","temperature_energetics",run);mkpath(dir)
    open(joinpath(dir,"measurements.md"),"w") do io
        println(io,"# Temperature energetics measurements\n\nRun `",run,"`. Each row is an individual snapshot; no time aggregate or confidence interval is computed.")
        println(io,"\nThe main figure and primary statistics use only snapshot ",last(caches)["metadata"]["snapshot"],". Earlier snapshots test temporal fluctuations and are never pooled with the final state.")
        println(io,"\n## Exact inclusive 8000 to 30000 K window\n")
        println(io,"| Snapshot | Code time | Eddy time | fV | fM | fQ eta | fQ nu | fQ total | EM eta | EM nu | EM total | EV eta | EV nu | EV total |")
        println(io,"|"*join(fill("---",14),"|")*"|")
        for c in caches
            m=c["metadata"];w=c["primary"]["window_fractions"]
            a=[m["snapshot"],m["time"],m["time_eddy"],[w[k] for k in ("f_V","f_M","f_Q_eta","f_Q_nu","f_Q_tot","E_M_eta","E_M_nu","E_M_tot","E_V_eta","E_V_nu","E_V_tot")]...]
            println(io,"| ",join(a," | ")," |")
        end
        println(io,"\n## Independently located cold peaks and bin sensitivity\n")
        println(io,"| Snapshot | Binning | Cold bin K | Count | V/Vbox | L/Lbox | Qtot erg/s | Reta | Rnu | Rtot | seta | snu | stot | EM eta | EM nu | EM total |")
        println(io,"|"*join(fill("---",16),"|")*"|")
        for c in caches, name in ("primary","double","shifted")
            r=c[name];k=te_peak(r)
            if k===nothing
                println(io,"\nNo distinct cold mode: snapshot ",c["metadata"]["snapshot"]," ",name,".\n");continue
            end
            b=r["bins"];d=r["derived"];T=r["temperature_edges_K"]
            a=Any[c["metadata"]["snapshot"],name,"$(T[k]) to $(T[k+1])",b["count"][k],b["V"][k]/r["whole"]["V"],b["L"][k]/r["whole"]["L"],b["Q_tot"][k]]
            append!(a,[d[key][k] for key in ("R_eta","R_nu","R_tot","s_eta","s_nu","s_tot","E_M_eta","E_M_nu","E_M_tot")])
            println(io,"| ",join(a," | ")," |")
            for key in TemperatureEnergetics.ADDITIVE_KEYS
                r["window"][key]==c["primary"]["window"][key] || error("Exact-window changed with binning: $key")
            end
        end
        println(io,"\nExact-window additive values agree exactly among all three binnings in each snapshot.")
        println(io,"\n## Primary snapshot peak neighborhood\n")
        c=last(caches);r=c["primary"];k=te_peak(r);b=r["bins"];d=r["derived"]
        if k!==nothing
            println(io,"| Bin | K boundaries | Count | V cm3 | M g | Qeta erg/s | Qnu erg/s | L erg/s | Reta | Rnu | Rtot | seta | snu | stot | EM eta | EM nu | EM tot | EV eta | EV nu | EV tot |")
            println(io,"|"*join(fill("---",20),"|")*"|")
            occupied=findall(>(0),b["count"]);pos=findfirst(==(k),occupied)
            for j in occupied[max(1,pos-2):min(length(occupied),pos+2)]
                a=Any[j,"$(r["temperature_edges_K"][j]) to $(r["temperature_edges_K"][j+1])"]
                append!(a,[b[key][j] for key in ("count","V","M","Q_eta","Q_nu","L")])
                append!(a,[d[key][j] for key in ("R_eta","R_nu","R_tot","s_eta","s_nu","s_tot","E_M_eta","E_M_nu","E_M_tot","E_V_eta","E_V_nu","E_V_tot")])
                println(io,"| ",join(a," | ")," |")
            end
        end
        println(io,"\n## Whole-box normalization and omitted display range\n")
        for c in caches
            r=c["primary"]
            println(io,"\nSnapshot ",c["metadata"]["snapshot"],"\n")
            println(io,"| Measure | Whole | Underflow | Overflow | Zero-cooling cells |")
            println(io,"|---|---|---|---|---|")
            for key in TemperatureEnergetics.ADDITIVE_KEYS
                println(io,"| ",key," | ",join([r[s][key] for s in ("whole","underflow","overflow","zero_cooling")]," | ")," |")
            end
            println(io,"\nBox specific baselines erg/g/s: ",Dict(k=>v for (k,v) in r["box_baselines"] if startswith(k,"s_")),"\n")
            println(io,"Box volumetric baselines erg/cm3/s: ",Dict(k=>v for (k,v) in r["box_baselines"] if startswith(k,"h_")),"\n")
            println(io,"History check: ",c["validation"]["history"],"\n")
            println(io,"Independent sum relative residuals: ",c["validation"]["independent_relative_residuals"],"\n")
            println(io,"Power display limits: ",ENERGETICS_STYLE.power_ylim," erg/s/dex. Below/above-limit powers remain in cache.\n")
            for (label,key) in (("eta","Q_eta"),("nu","Q_nu"),("tot","Q_tot"),("rad","L"),("bg","G"))
                p=r["derived"]["P_"*label];low,high=ENERGETICS_STYLE.power_ylim
                outside=(p.<low).|(p.>high)
                println(io,label,": fraction of represented power outside vertical display = ",sum(r["bins"][key][outside])/sum(r["bins"][key]),"\n")
            end
            println(io,"Ratio display limits: ",ENERGETICS_STYLE.ratio_ylim,". Clipped bins still contribute to all budgets; clipping can include appreciable hot-phase radiation.\n")
            for channel in ("eta","nu","tot")
                ratio=r["derived"]["R_"*channel];low,high=ENERGETICS_STYLE.ratio_ylim
                outside=isfinite.(ratio).&((ratio.<low).|(ratio.>high))
                println(io,channel,": ",count(outside)," finite bins outside ratio display; represented channel power fraction = ",sum(r["bins"]["Q_"*channel][outside])/sum(r["bins"]["Q_"*channel]),
                    "; represented radiation fraction = ",sum(r["bins"]["L"][outside])/sum(r["bins"]["L"]),"\n")
            end
        end
    end
end
