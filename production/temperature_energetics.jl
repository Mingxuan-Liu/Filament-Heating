# Cache-only presentation and CLI for temperature-resolved additive energetics.
# Raw snapshot IO is confined to temperature_energetics_reduce.jl.
include(joinpath(@__DIR__, "temperature_energetics_reduce.jl"))
const TEMPERATURE_ENERGETICS_FIGURE = "temperature_resolved_energetics"

"""Mask only for display, retaining gaps (including physical zeros) on log axes."""
te_log_values(y) = [isfinite(v) && v > 0 ? Float64(v) : NaN for v in y]
te_linear_values(y) = [isfinite(v) ? Float64(v) : NaN for v in y]
te_centers(d) = 10.0 .^ ((d["edges"][1:end-1] .+ d["edges"][2:end]) ./ 2)
function te_peak(d)
    peaks, _ = _pdf_peaks(te_centers(d), d["derived"]["p_V"])
    return length(peaks) >= 2 ? first(peaks) : nothing
end

function te_marks!(ax, d; cold=false, label=false)
    vspan!(ax, 8000/d["T0"], 30000/d["T0"]; color=ENERGETICS_STYLE.window)
    k = te_peak(d)
    k === nothing || vlines!(ax, [te_centers(d)[k]]; ENERGETICS_STYLE.peak...)
    xlims!(ax, (cold ? ENERGETICS_STYLE.cold_xlim_K ./ d["T0"] : ENERGETICS_STYLE.xlims)...)
    if label
        lo,hi=d["window_K"] ./ d["T0"]
        xmin,xmax=ENERGETICS_STYLE.xlims
        xrel=(log10(sqrt(lo*hi))-log10(xmin))/log10(xmax/xmin)
        annot!(ax,(xrel,ENERGETICS_STYLE.halpha_label_y),LBL.halpha;
               ENERGETICS_STYLE.halpha_label...)
    end
    if cold
        ticks=ENERGETICS_STYLE.cold_ticks_K ./ d["T0"]
        ax.xticks=(ticks,[@sprintf("%.3g",t) for t in ticks])
    end
end

function te_channel_lines!(ax,d,prefix; logarithmic=true, label_channels=true)
    for (key,label,color,style) in ENERGETICS_STYLE.channels
        y = d["derived"][prefix*key]
        lines!(ax, te_centers(d), logarithmic ? te_log_values(y) : te_linear_values(y);
               color=color, linestyle=style, label=label_channels ? label : nothing)
    end
end

"""Render temperature-resolved energetics from additive cache data."""
function plot_temperature_energetics(cache; name=TEMPERATURE_ENERGETICS_FIGURE)
    d=cache["primary"]
    with_theme(APJ_THEME) do
        fig=apj_figure(:single; height=ENERGETICS_STYLE.height,padding=ENERGETICS_STYLE.padding)
        gl=fig[1,1]=GridLayout()
        axs=stack_axes!(gl,3; panel_h=ENERGETICS_STYLE.panel_height,
            ylabels=ENERGETICS_STYLE.labels,xlabel=ENERGETICS_STYLE.xlabel,
            axis=loglog())
        for (i,(ax,prefix)) in enumerate(zip(axs,("P_","R_","s_")))
            te_marks!(ax,d;label=i==1)
            te_channel_lines!(ax,d,prefix;label_channels=i==2)
        end
        for (key,label,color,style) in ENERGETICS_STYLE.extra_power
            lines!(axs[1],te_centers(d),te_log_values(d["derived"]["P_"*key]);
                color=color,linestyle=style,label=label)
        end
        ylims!(axs[1],ENERGETICS_STYLE.power_ylim...)
        ylims!(axs[2],ENERGETICS_STYLE.ratio_ylim...)
        hlines!(axs[2],[1.0];ENERGETICS_STYLE.reference...)
        axislegend(axs[1];ENERGETICS_STYLE.power_legend...)
        axislegend(axs[2];ENERGETICS_STYLE.ratio_legend...)
        axs[1].yticks=stacked_yticks(ENERGETICS_STYLE.power_ylim;panel_h=ENERGETICS_STYLE.panel_height)
        axs[2].yticks=stacked_yticks(ENERGETICS_STYLE.ratio_ylim;panel_h=ENERGETICS_STYLE.panel_height)
        align_ylabels!(axs)
        # Fit fixed panel boxes to the shared publication column width.
        for ax in axs; ax.width=COL_W-55; end
        fit_width!(fig,axs,COL_W)
        h_final=cap_height!(fig,axs)
        axs[1].yticks=stacked_yticks(ENERGETICS_STYLE.power_ylim;panel_h=h_final)
        axs[2].yticks=stacked_yticks(ENERGETICS_STYLE.ratio_ylim;panel_h=h_final)
        resize_to_layout!(fig)
        emit(fig,name)
    end
end

include(joinpath(@__DIR__,"tools","temperature_energetics_diagnostics.jl"))
include(joinpath(@__DIR__,"tools","temperature_energetics_report.jl"))

function temperature_energetics_main(args=ARGS)
    run=TEST_RUN; stage="all"; force=false; snapshot=nothing; snapshots=nothing; allow_other_run=false
    i=1
    while i<=length(args)
        a=args[i]
        if a in ("--run","--stage","--snapshot","--snapshots")
            i+=1; i<=length(args) || error("Missing value for $a")
            if a=="--run"; run=args[i]
            elseif a=="--stage"; stage=args[i]
            elseif a=="--snapshot"; snapshot=parse(Int,args[i])
            else; snapshots=parse.(Int,split(args[i],','))
            end
        elseif a=="--force"; force=true
        elseif a=="--allow-production-run"; allow_other_run=true
        else; error("Unknown option $a")
        end
        i+=1
    end
    stage in ("all","reduce","plot") || error("--stage must be all, reduce or plot")
    snapshot===nothing || snapshots===nothing || error("Choose --snapshot or --snapshots")
    if stage!="plot"
        selected=snapshot===nothing ? snapshots : [snapshot]
        reduce_temperature_energetics(run;force=force,snapshots=selected,allow_other_run=allow_other_run)
    end
    if stage!="reduce"
        files=energetics_cache_paths(run;snapshot=snapshot,allow_other_run=allow_other_run)
        snapshots===nothing || (files=[te_cache_path(run,n) for n in snapshots])
        isempty(files) && error("No selected energetics caches for $run")
        caches=load_temperature_energetics.(files)
        sort!(caches;by=c->c["metadata"]["time"])
        stem=TEMPERATURE_ENERGETICS_FIGURE
        plot_temperature_energetics(last(caches);name=stem)
        plot_temperature_energetics_diagnostics(caches,run)
        write_temperature_energetics_measurements(caches,run)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && temperature_energetics_main()
