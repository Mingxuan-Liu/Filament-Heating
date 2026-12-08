# Independent physical-normalization and existing-kernel checks.
# Run: julia --project=. -t 2 test/temperature_energetics_physics.jl [--data]
using Test, Printf, Statistics
include(joinpath(@__DIR__,"..","production","temperature_energetics_reduce.jl"))
const TE_PHYSICS_RTOL=3e-13  # independent powers/logs and Float64 arithmetic, not raw solver agreement
const TE_KERNEL_RTOL=2e-11  # ordinary sums over <=32768 serialized cells vs compensated sums
maxrel(a,b)=maximum(abs(x-y)/max(abs(x),abs(y),floatmin(Float64)) for (x,y) in zip(a,b))

# Independent power-law interpolation in linear coordinates. The production
# implementation interpolates log10(quantity) in log10(temperature).
function independent_lambda(T,temps,lambdas)
    T<=first(temps) && return first(lambdas)
    T>=last(temps) && return last(lambdas)
    j=findfirst(t->t>T,temps)-1
    exponent=log(lambdas[j+1]/lambdas[j])/log(temps[j+1]/temps[j])
    lambdas[j]*(T/temps[j])^exponent
end

@testset "F: table, source, and physical normalization" begin
    for run in ("128_eta5e-3", "256_eta5e-3_kappa0")
        p=run_params(run);ct=cool_table_for(run);hp=heat_params(run);tt=ct["T"];ll=ct["Lambda"]
        queries=vcat(tt,sqrt.(tt[1:end-1].*tt[2:end]),
            [99.0,100.0,1e4*(1-1e-8),1e4,1e4*(1+1e-8),1.5591e7*(1-1e-8),1.5591e7,1.5591e7*(1+1e-8),last(tt),last(tt)*2])
        predicted=[independent_lambda(t,tt,ll) for t in queries]
        actual=[interp_cool_table(ct,t) for t in queries]
        residual=maxrel(predicted,actual)
        @test residual<=TE_PHYSICS_RTOL
        @test all(isapprox(interp_cool_table(ct,t),l;rtol=TE_PHYSICS_RTOL) for (t,l) in zip(tt,ll))
        rho=fill(1.02502665e-24,length(queries))
        C,G=te_source_rates(queries,rho,p,ct,hp,10.0,0.0)
        # Independent composition via electron/hydrogen mass, never n_tot^2.
        expectedC=[(r/(1.6605e-24*(2/1.7)))*(r/(1.6605e-24/0.7))*lam for (r,lam) in zip(rho,predicted)]
        @test maxrel(C,expectedC)<=TE_PHYSICS_RTOL
        # Scalar dimensional anchors independently computed from kB, m_u,
        # composition, and 1 kpc. They are not a cgs/code round-trip.
        u=p.units
        @test isapprox(u.rho_cgs,1.02502665e-24;rtol=3e-15)
        @test isapprox(u.pres_cgs,1.380648e-10;rtol=3e-15)
        @test isapprox(u.time_cgs,265902252373627.66;rtol=3e-15)
        @test isapprox(u.pres_cgs/u.time_cgs,5.192314046516642e-25;rtol=3e-15)
        @test isapprox(u.pres_cgs*u.length_cgs^3/u.time_cgs,1.5259795626665646e40;rtol=3e-15)
        @test isapprox(u.rho_cgs*u.length_cgs^3,3.012471327958149e40;rtol=3e-15)
        @test isapprox(u.pres_cgs/(u.rho_cgs*u.time_cgs),0.5065540536450093;rtol=3e-15)
        @test isapprox(hp.dedt_heat_cgs*HEATING_APPLIED_FACTOR,2.3073165333405207e-23;rtol=3e-15)
        # Separate amplitude, midpoint and cold/hot asymptotes. Production tanh
        # is compared with the mathematically independent logistic form.
        tx=[0.001,0.49,0.5,0.51,1.0].*p.temp0_cgs
        _,heat=te_source_rates(tx,fill(u.rho_cgs,5),p,ct,hp,10.0,0.0)
        expectedH=[2.3073165333405207e-23/(1+exp(2*(0.5-t/p.temp0_cgs)/0.01)) for t in tx]
        @test maximum(abs.(heat.-expectedH))/maximum(expectedH)<=3e-15
        @test heat[1]==0.0  # exact tanh cold limit is legitimate, not a floor
        @test isapprox(heat[3],2.3073165333405207e-23/2;rtol=3e-15)
        @test isapprox(heat[end],2.3073165333405207e-23;rtol=3e-15)
        for time in (-1.0,0.0)
            offC,offH=te_source_rates(tx,fill(u.rho_cgs,5),p,ct,hp,time,0.0)
            @test all(iszero,offC)&&all(iszero,offH)
        end
        activeC,activeH=te_source_rates(tx,fill(u.rho_cgs,5),p,ct,hp,nextfloat(0.0),0.0)
        @test all(>(0),activeC)&&activeH[end]>0
        # An arbitrary heterogeneous code-unit budget retains Q/L after conversion.
        heatcode=[1.0,7.0,3.0];coolcode=[2.0,3.0,11.0];volcode=[2.0,1.0,4.0]
        pf=u.pres_cgs/u.time_cgs*u.length_cgs^3
        @test isapprox(sum(heatcode.*volcode)/sum(coolcode.*volcode),sum(heatcode.*volcode.*pf)/sum(coolcode.*volcode.*pf);rtol=3e-15)
        @printf("F %s: %d table/node/branch/boundary samples; max Lambda residual %.6e; cooling composition %.6e; pass\n",run,length(queries),residual,maxrel(C,expectedC))
    end
end

# Deliberately reuse an independent established physical kernel, not a second
# alias of the new accumulator. A fixed first active MeshBlock is selected by
# storage order before examining its energetics; this is a validation subset.
function independent_saved_sample(run)
    p=run_params(run);source=joinpath(resolve_job_dir(run),run*".out2.00010.athdf")
    field=h5open(source,"r") do f
        vn=String.(read_attribute(f,"VariableNames"));off=0;d=Dict{String,Any}()
        for (ds,nv) in zip(read_attribute(f,"DatasetNames"),read_attribute(f,"NumVariables"))
            for j=1:nv
                name=vn[off+j];name in TE_REQUIRED || continue
                d[name]=Float64.(f[String(ds)][:,:,:,1,j])
            end
            off+=nv
        end
        d
    end
    p,field
end

if "--data" in ARGS
    @testset "H: real-state independent kernels and history" begin
        for run in ("128_eta5e-3", "256_eta5e-3_kappa0")
            p,data=independent_saved_sample(run);ct=cool_table_for(run);hp=heat_params(run);u=p.units
            T=data["press"]./data["rho"].*u.temp_cgs;rho=data["rho"].*u.rho_cgs
            O=data["ohmic_heating"].*(u.pres_cgs/u.time_cgs);N=data["viscous_heating"].*(u.pres_cgs/u.time_cgs)
            C,G=te_source_rates(T,rho,p,ct,hp,10.0,0.0)
            dV=p.dx1*p.dx2*p.dx3*u.length_cgs^3
            r=TemperatureEnergetics.reduce_cells(T,rho,dV,O,N,C,G;edges=collect(range(-3.,2.;length=129)),T0=p.temp0_cgs)
            _,oldO,_,_=avg_ohm(p,data,1e-3*p.T0,1e2*p.T0;num_bins=128)
            _,oldN,_,_=avg_visc_heat(p,data,1e-3*p.T0,1e2*p.T0;num_bins=128)
            _,oldR,_,_=avg_heat_cool_frac(p,data,1e-3*p.T0,1e2*p.T0,ct;num_bins=128,mode=:ratio_of_means,channel=:total,scatter=false)
            valid=r["bins"]["count"].>0
            ro=maxrel(oldO[valid],r["derived"]["h_eta"][valid]);rn=maxrel(oldN[valid],r["derived"]["h_nu"][valid]);rr=maxrel(oldR[valid],r["derived"]["R_tot"][valid])
            @test ro<=TE_KERNEL_RTOL
            @test rn<=TE_KERNEL_RTOL
            @test rr<=TE_KERNEL_RTOL
            # Independent arithmetic means and weighted-per-cell identities in
            # each bin. This uses Boolean slices and Statistics.mean, no reducer.
            residuals=Float64[]
            edges=p.temp0_cgs.*10.0.^r["edges"]
            for b in findall(valid)
                sel=(T.>=edges[b]).&(b==128 ? T.<=edges[b+1] : T.<edges[b+1])
                H=O[sel].+N[sel];cool=C[sel];dens=rho[sel]
                @test all(>(0),cool)
                ratios=[mean(H)/mean(cool),sum(cool.*(H./cool))/sum(cool)]
                specifics=[sum(dens.*(H./dens))/sum(dens),mean(H)/mean(dens)]
                append!(residuals,[abs(v-r["derived"]["R_tot"][b])/r["derived"]["R_tot"][b] for v in ratios])
                append!(residuals,[abs(v-r["derived"]["s_tot"][b])/r["derived"]["s_tot"][b] for v in specifics])
            end
            @test maximum(residuals)<=TE_KERNEL_RTOL
            @test r["zero_cooling"]["count"]==0
            cache=load_temperature_energetics(te_cache_path(run,10))
            @test cache["validation"]["history"]["status"]=="pass"
            hist=cache["validation"]["history"]["relative_residuals"]
            @printf("H %s: %d native cells, %d populated bins; old-kernel max residuals Ohmic %.6e, viscous %.6e, ratio %.6e; independent weighting identities %.6e; history max %.6e over %d totals; pass\n",run,length(T),count(valid),ro,rn,rr,maximum(residuals),maximum(values(hist)),length(hist))
        end
    end
else
    println("H skipped: use --data after latest-snapshot reductions to compare native blocks, saved caches and matching histories.")
end
