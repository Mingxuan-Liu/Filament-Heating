# Diagnostic companions using the shared publication style.
function te_save_diagnostic(fig,name,run)
    dir=joinpath(REPO_ROOT,"results","temperature_energetics",run)
    mkpath(dir)
    save_apj(fig,name;dir=dir)
    save(joinpath(dir,name*".png"),fig;px_per_unit=200/72)
end

function te_diagnostic_axes(n; labels=ENERGETICS_STYLE.labels,logarithmic=true)
    h=n==1 ? ENERGETICS_STYLE.single_height : ENERGETICS_STYLE.height
    fig=apj_figure(:double;height=h,padding=ENERGETICS_STYLE.padding)
    gl=fig[1,1]=GridLayout()
    axs=stack_axes!(gl,n;panel_h=ENERGETICS_STYLE.panel_height,
        ylabels=labels,xlabel=ENERGETICS_STYLE.xlabel,
        axis=energetics_axis(logarithmic))
    for ax in axs; ax.width=TEXT_W-55; end
    return fig,axs,gl
end

function te_finish_diagnostic!(fig,axs)
    align_ylabels!(axs)
    fit_width!(fig,axs,TEXT_W)
    cap_height!(fig,axs)
end

function plot_temperature_energetics_diagnostics(caches,run)
    latest=last(caches);d=latest["primary"]
    with_theme(APJ_THEME) do
        fig,axs,gl=te_diagnostic_axes(1;labels=[ENERGETICS_STYLE.distribution_label])
        for (key,label,color,_) in (("p_V","Volume",C_COOL,LS_DATA),("p_M","Mass",C_VISC,LS_DATA),("p_Q","Explicit power",C_TOTAL,LS_DATA))
            lines!(axs[1],te_centers(d),te_log_values(d["derived"][key]);color=color,label=label)
        end
        te_marks!(axs[1],d)
        Legend(gl[2,1],axs[1];nbanks=3,ENERGETICS_STYLE.legend...)
        rowgap!(gl,ENERGETICS_STYLE.legend_gap)
        te_finish_diagnostic!(fig,axs);te_save_diagnostic(fig,"distributions",run)

        fig,axs,gl=te_diagnostic_axes(1;labels=[ENERGETICS_STYLE.labels[2]],logarithmic=false)
        te_marks!(axs[1],d;cold=true);te_channel_lines!(axs[1],d,"R_";logarithmic=false)
        hlines!(axs[1],[1.0];ENERGETICS_STYLE.reference...)
        ylims!(axs[1],ENERGETICS_STYLE.cold_ratio_ylim...)
        Legend(gl[2,1],axs[1];nbanks=3,ENERGETICS_STYLE.legend...)
        rowgap!(gl,ENERGETICS_STYLE.legend_gap)
        te_finish_diagnostic!(fig,axs);te_save_diagnostic(fig,"cold_ratio_zoom",run)

        fig,axs,gl=te_diagnostic_axes(3)
        for (j,key) in enumerate(("primary","double","shifted"))
            x=latest[key]
            for (ax,prefix) in zip(axs,("P_","R_","s_"))
                lines!(ax,te_centers(x),te_log_values(x["derived"][prefix*"tot"]);
                    color=C_TOTAL,linestyle=ENERGETICS_STYLE.bin_styles[j],label=key)
            end
        end
        for ax in axs;te_marks!(ax,d;cold=true);end
        hlines!(axs[2],[1.0];ENERGETICS_STYLE.reference...)
        Legend(gl[4,1],axs[1],ENERGETICS_STYLE.total_legend_title;nbanks=3,ENERGETICS_STYLE.legend...)
        rowgap!(gl,ENERGETICS_STYLE.legend_gap)
        te_finish_diagnostic!(fig,axs);te_save_diagnostic(fig,"bin_sensitivity",run)

        fig,axs,gl=te_diagnostic_axes(3)
        for (c,color) in zip(caches,series_colors(length(caches)))
            x=c["primary"]; label=t_label(c["metadata"]["time_eddy"])
            for (ax,prefix) in zip(axs,("P_","R_","s_"))
                lines!(ax,te_centers(x),te_log_values(x["derived"][prefix*"tot"]);color=color,label=label)
            end
        end
        for ax in axs;te_marks!(ax,d);end
        hlines!(axs[2],[1.0];ENERGETICS_STYLE.reference...)
        Legend(gl[4,1],axs[1],ENERGETICS_STYLE.total_legend_title;nbanks=2,ENERGETICS_STYLE.legend...)
        rowgap!(gl,ENERGETICS_STYLE.legend_gap)
        te_finish_diagnostic!(fig,axs);te_save_diagnostic(fig,"temporal_comparison",run)
    end
end
