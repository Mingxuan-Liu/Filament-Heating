#!/usr/bin/env python
"""Generate the emission tables used by emissivity.jl.

Run through tools/make_emissivity_tables.jl, which derives the cold hydrogen
ionization fraction from the Schure cooling curve. Tables use the fixed
fully ionized n_e n_H prefactor in parameters.jl; temperature-dependent
ionization is folded into the tabulated coefficients.

Outputs are APEC 0.5-2 keV emissivity, fiducial schure_fi H-alpha, an ionized-floor
sensitivity table, and a Case-A APEC H-alpha check. H-alpha combines Case-B
recombination with electron-impact excitation and radiative cascade probabilities.
The recombination fit is extrapolated above 30000 K. No dust, self-absorption,
non-equilibrium ionization, or density-dependent de-excitation is modeled.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import sys

import numpy as np

# Physical constants (cgs).  Only what this generator needs; the runtime
# pipeline gets its constants from parameters.jl, never from here.
KEV_ERG = 1.602176634e-9        # erg per keV
K_PER_KEV = 1.0 / 8.617333262e-8  # K per keV  (1/k_B in keV/K)


# Minimal TOML reader shim (Python 3.11+ has tomllib in the stdlib)
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - only on <3.11
    import tomli as tomllib  # type: ignore


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# H I atomic structure: Case-B H-alpha cascade probabilities
def halpha_case_b_branching(lvdat, ladat):
    """
    P_Halpha[u] = probability that an H atom in level `u` (1-based AtomDB level
    index) emits an H-alpha photon somewhere on its radiative cascade, under
    Case B.

    Case B is imposed by DELETING every radiative transition down to n = 1: in
    an optically thick Lyman continuum those photons are immediately
    re-absorbed, so on average they do not remove the atom from the n >= 2
    system.  What is left is a strictly downward cascade among n >= 2 levels,
    which terminates at n = 2.

    Recursion (levels processed in order of increasing energy, so every target
    is already solved):

        P(u) = sum_{l : E_l < E_u, n_l >= 2}  b_{u->l} * ( [n_u = 3 and n_l = 2]
                                                           + P(l) )
        b_{u->l} = A_{u->l} / sum_{l'} A_{u->l'}     (over the same allowed set)

    P = 0 for every n <= 2 level.  P = 1 for every n = 3 level (the only
    permitted route out of n = 3 is 3 -> 2, which *is* H-alpha).
    """
    lv = lvdat[1].data
    la = ladat[1].data

    energy = np.asarray(lv.field("Energy"), dtype=float)
    n_quan = np.asarray(lv.field("N_Quan"), dtype=int)
    nlev = len(energy)

    up = np.asarray(la.field("Upper_Lev"), dtype=int)
    lo = np.asarray(la.field("Lower_Lev"), dtype=int)
    aval = np.asarray(la.field("Einstein_A"), dtype=float)

    # Case B: drop everything that lands on n = 1.
    keep = n_quan[lo - 1] >= 2
    up, lo, aval = up[keep], lo[keep], aval[keep]

    order = np.argsort(energy)            # ascending energy -> solve bottom-up
    P = np.zeros(nlev)
    for u in order:                       # u is a 0-based level index
        if n_quan[u] <= 2:
            continue
        sel = up == (u + 1)
        atot = aval[sel].sum()
        if atot <= 0.0:
            continue                      # metastable with no Case-B exit
        targets = lo[sel] - 1
        branch = aval[sel] / atot
        emits_halpha = ((n_quan[u] == 3) & (n_quan[targets] == 2)).astype(float)
        P[u] = float(np.sum(branch * (emits_halpha + P[targets])))
    return P


def _maxwell_rate_safe(atomdb, ec, i, dE_keV, T_K, degl, degu, uplev, lvdat, ladat):
    """
    `atomdb._calc_maxwell_rates` for a temperature array that may straddle the
    validity range of the tabulated effective collision strengths.

    WORKAROUND for a pyatomdb 1.2.1 bug (atomdb.py:1646):

        it = numpy.where((T >= min(Tarr)) & (T <= max(Tarr)))[0]
        ...
        upsilon[it] = numpy.exp(c(numpy.log(T)))       # <-- should be T[it]

    The right-hand side is evaluated on the FULL T array, so the assignment
    raises a shape mismatch whenever some (but not all) temperatures fall
    outside the tabulated range.  Both pure cases are fine: all-inside takes
    it == all indices, and all-outside leaves `it` empty and falls through to
    pyatomdb's own Burgess-Tully extrapolation.  So we simply split the array
    and make two clean calls.  No pyatomdb source is modified.
    """
    T_K = np.asarray(T_K, dtype=float)
    lo, hi = float(ec.field("Min_Temp")[i]), float(ec.field("Max_Temp")[i])
    inside = (T_K >= lo) & (T_K <= hi)
    out = np.zeros_like(T_K)
    for mask in (inside, ~inside):
        if not mask.any():
            continue
        exc, _dex, _extrap = atomdb._calc_maxwell_rates(
            ec.field("Coeff_Type")[i], lo, hi,
            ec.field("Temperature")[i], ec.field("EffCollStrPar")[i],
            dE_keV, T_K[mask], 1, degl, degu,
            force_extrap=True, levdat=lvdat, ladat=ladat, lolev=1, uplev=uplev,
        )
        out[mask] = np.asarray(exc, dtype=float)
    return out


def halpha_collisional_rate(T_K, dc):
    """
    q_Halpha^eff(T) [cm^3 s^-1], per n_e n_HI: the Case-B effective rate
    coefficient for producing an H-alpha photon by electron-impact excitation
    out of the 1s ground state.

    Every 1s -> u excitation with n_u >= 3 is taken from AtomDB's H I EC data
    and weighted by its Case-B H-alpha branching probability.
    """
    from pyatomdb import atomdb

    ecdat = atomdb.get_data(1, 1, "EC", datacache=dc)
    lvdat = atomdb.get_data(1, 1, "LV", datacache=dc)
    ladat = atomdb.get_data(1, 1, "LA", datacache=dc)

    lv = lvdat[1].data
    ec = ecdat[1].data
    P = halpha_case_b_branching(lvdat, ladat)

    energy = np.asarray(lv.field("Energy"), dtype=float)   # eV
    deg = np.asarray(lv.field("Lev_Deg"), dtype=float)
    n_quan = np.asarray(lv.field("N_Quan"), dtype=int)

    lower = np.asarray(ec.field("Lower_Lev"), dtype=int)
    upper = np.asarray(ec.field("Upper_Lev"), dtype=int)

    T_K = np.atleast_1d(np.asarray(T_K, dtype=float))
    q = np.zeros_like(T_K)
    contributions = {}
    for i in np.where(lower == 1)[0]:
        u = upper[i]
        if n_quan[u - 1] < 3 or P[u - 1] <= 0.0:
            continue
        # pyatomdb wants the transition energy in keV (see apec.py:2686, which
        # passes lvdat ENERGY[eV]/1e3); handing it eV silently returns zeros.
        dE_keV = (energy[u - 1] - energy[0]) / 1.0e3
        exc = _maxwell_rate_safe(atomdb, ec, i, dE_keV, T_K,
                                 deg[0], deg[u - 1], u, lvdat, ladat)
        q = q + exc * P[u - 1]
        contributions[int(n_quan[u - 1])] = contributions.get(int(n_quan[u - 1]), 0.0) + 1
    return q, P, contributions


def _atomdb_lv(dc):
    """AtomDB H I level data (cached in `dc`)."""
    from pyatomdb import atomdb
    return atomdb.get_data(1, 1, "LV", datacache=dc)


def alpha_halpha_case_b(T_K):
    """
    Case-B effective H-alpha recombination coefficient [cm^3 s^-1].
    Draine (2011) eq. 14.8, fitted for 5e3 <= T <= 3e4 K at n_e = 1e2 cm^-3.
    """
    T4 = np.asarray(T_K, dtype=float) / 1.0e4
    return 1.17e-13 * T4 ** (-0.942 - 0.031 * np.log(T4))


# APEC: soft-band emissivity, wide-band total, H-alpha multiplet, ion balance
def build_apec_session(abundset, metallicity):
    from pyatomdb import spectrum

    sess = spectrum.CIESession()
    sess.set_abundset(abundset)
    # Z applies to metals only; H and He stay at the abundance-set values,
    # exactly as in the SPEX/Schure solar-metallicity cooling curve.
    sess.set_abund(list(range(3, 31)), float(metallicity))
    return sess


def apec_band_and_total(sess, T_K, band_lo_keV, band_hi_keV):
    """
    (Lambda_band, Lambda_total) [erg cm^3 s^-1] per n_e n_H, on the grid T_K.

    `return_spectrum(..., raw response)` gives photons cm^3 s^-1 per bin per
    n_e n_H (verified against Schure's Lambda_N: APEC's wide-band total at
    1.16e7 K is 2.80e-23 vs Schure 2.4e-23, a normal cross-database offset).
    Multiplying each bin by its mean photon energy and summing gives the power.

    The energy grid forces exact bin edges at the band boundaries, so the band
    integral is exact rather than edge-interpolated.
    """
    # Split the 0.5-2 keV band at its geometric midpoint, 1 keV.
    e_mid_band = 1.0
    wide = np.logspace(-5.0, 2.0, 6001)             # 0.01 eV .. 100 keV
    ebins = np.unique(np.concatenate([wide, [band_lo_keV, e_mid_band, band_hi_keV]]))
    sess.set_response(ebins, raw=True)
    emid = 0.5 * (ebins[1:] + ebins[:-1])
    inband = (emid > band_lo_keV) & (emid < band_hi_keV)
    insoft = (emid > band_lo_keV) & (emid < e_mid_band)
    inhard = (emid > e_mid_band) & (emid < band_hi_keV)

    lam_band = np.zeros(len(T_K))
    lam_tot = np.zeros(len(T_K))
    lam_soft = np.zeros(len(T_K))
    lam_hard = np.zeros(len(T_K))
    for i, T in enumerate(T_K):
        sp = sess.return_spectrum(float(T), teunit="K")
        lam_tot[i] = float(np.sum(sp * emid)) * KEV_ERG
        lam_band[i] = float(np.sum(sp[inband] * emid[inband])) * KEV_ERG
        lam_soft[i] = float(np.sum(sp[insoft] * emid[insoft])) * KEV_ERG
        lam_hard[i] = float(np.sum(sp[inhard] * emid[inhard])) * KEV_ERG
        if (i + 1) % 25 == 0:
            print(f"    APEC spectrum {i + 1}/{len(T_K)}  (T = {T:.3e} K)", flush=True)
    return lam_band, lam_tot, lam_soft, lam_hard


def apec_halpha(sess, T_K, E_halpha_erg, lam_center=6564.6, lam_halfwidth=15.0):
    """
    APEC's own CIE H-alpha emissivity [erg cm^3 s^-1] per n_e n_H: the sum of
    every H I line within `lam_halfwidth` A of the 3 -> 2 multiplet, times
    E_Halpha.  Case A and strictly CIE -- a cross-check, never the fiducial.
    """
    out = np.zeros(len(T_K))
    for i, T in enumerate(T_K):
        lines = sess.return_linelist(float(T), teunit="K",
                                     specrange=[lam_center - lam_halfwidth,
                                                lam_center + lam_halfwidth],
                                     specunit="A")
        if lines is None or len(lines) == 0:
            continue
        sel = (lines["Element"] == 1) & (lines["Ion"] == 1)
        out[i] = float(np.sum(lines["Epsilon"][sel])) * E_halpha_erg
    return out


def cie_electron_per_H(T_K, abundset, metallicity, dc, schure_table2=None):
    """
    chi(T) = n_e / n_H in collisional ionisation equilibrium, from the AtomDB ion
    balance summed over the same abundance set the emissivities were computed
    with:

        chi = sum_Z (n_Z/n_H) * <charge>_Z(T)

    This is the factor that converts an atomic-physics emissivity (which is per
    the TRUE n_e n_H) into the convention this pipeline needs (per the FIXED
    fully-ionised n_e n_H the Athena++ solver applies). See `ionisation_fold`.

    Cross-checked against Schure+09 Table 2's own `ne_nH` column where that table
    overlaps the grid; the residual is an abundance-set difference (the mu set
    behind the solver implies He/H = 0.10, Lodders+09 gives 0.084), not an error.
    """
    from pyatomdb import atomdb, apec

    ab = atomdb.get_abundance(abundset=abundset)
    # Match `CIESession.set_abund(range(3, 31), Z)`: metals scale, H and He do not.
    ab = {Z: (a * metallicity if Z >= 3 else a) for Z, a in ab.items()}

    T = np.asarray(T_K, dtype=float)
    chi = np.zeros_like(T)
    for i, Ti in enumerate(T):
        tot = 0.0
        for Z in sorted(ab):
            f = apec.return_ionbal(Z, float(Ti), teunit="K", datacache=dc)
            f = np.asarray(f, dtype=float)
            ssum = f.sum()
            if ssum <= 0:
                continue
            tot += ab[Z] * float(np.sum(np.arange(len(f)) * f) / ssum)
        chi[i] = tot / ab[1]

    if schure_table2 is not None:
        sT, sne = schure_table2
        m = (T >= sT.min()) & (T <= sT.max())
        if m.any():
            ref = np.interp(np.log10(T[m]), np.log10(sT), sne)
            ok = ref > 1.0e-3
            if ok.any():
                d = np.abs(chi[m][ok] / ref[ok] - 1.0)
                j = int(np.argmax(d))
                print(f"  chi = n_e/n_H (AtomDB/{abundset}) vs Schure+09 Table 2 ne_nH: "
                      f"worst {d[j]:.3f} at T = {T[m][ok][j]:.3e} K; "
                      f"high-T plateau {chi[-1]:.4f} vs {ref[-1]:.4f} "
                      f"({abs(chi[-1]/ref[-1]-1)*100:.1f}%, an abundance-set difference). "
                      f"A large residual in 1e4-2e4 K is expected and not an error: chi "
                      f"climbs ~3 decades across that ramp, so a small offset in where the "
                      f"two codes put the hydrogen ionisation threshold is a big ratio.")
    return chi


def read_schure_ne_nH(path):
    """(T[K], n_e/n_H) from Schure+09 Table 2, for the cross-check above."""
    if not os.path.exists(path):
        return None
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    T = np.array([float(r[1]) for r in rows])
    ne = np.array([float(r[4]) for r in rows])
    return T, ne


def cie_hydrogen_ionfrac(T_K, dc):
    """
    (x_HII, x_HI) for hydrogen in collisional ionisation equilibrium, from the
    AtomDB ionisation and recombination RATE COEFFICIENTS:

        n_HI / n_HII = alpha_rec(T) / S_ion(T)   ->   x_HI = 1 / (1 + S/alpha)

    For hydrogen this is not an approximation -- there are only two ionisation
    stages, so CIE is exactly this ratio.

    WHY NOT `apec.return_ionbal`: that routine reads the pre-computed eigenvector
    files, which are stored in FLOAT32. The neutral fraction it returns is
    therefore quantised in steps of 2^-24 above ~1e5 K and underflows to EXACTLY
    ZERO above ~6e6 K, which puts a visible staircase (and then a cliff) into the
    collisional H-alpha channel. The rate-coefficient route is float64
    throughout, and the two agree to < 0.1% everywhere float32 can still resolve
    the neutral fraction -- checked at generation time, printed below.

    `x_HI` is returned explicitly rather than left to a `1 - x_HII` subtraction
    downstream: once x_HII is ~1 - 1e-9, that subtraction is exactly where the
    precision goes.
    """
    from pyatomdb import atomdb, apec

    T = np.asarray(T_K, dtype=float)
    S_ion, alpha_rec = atomdb.get_ionrec_rate(T, Z=1, z1=1, datacache=dc)
    S_ion = np.asarray(S_ion, dtype=float)
    alpha_rec = np.asarray(alpha_rec, dtype=float)
    x_HI = 1.0 / (1.0 + S_ion / alpha_rec)
    x_HII = 1.0 - x_HI

    # Cross-check against AtomDB's tabulated ion balance where float32 still has
    # resolution (neutral fraction above ~1e-6).
    worst = 0.0
    worst_T = np.nan
    for i, Ti in enumerate(T):
        bal = apec.return_ionbal(1, float(Ti), teunit="K", datacache=dc)
        ref = float(bal[0] / bal.sum())
        # 2^-24 ~ 6e-8 is the float32 quantum of the tabulated fraction, so a
        # reference value of 1e-6 carries only ~6% resolution. Compare only where
        # the tabulated number has >= ~3 significant digits.
        if ref > 1.0e-4:
            d = abs(x_HI[i] / ref - 1.0)
            if d > worst:
                worst, worst_T = d, Ti
    print(f"  CIE x_HI from rates vs return_ionbal: worst disagreement "
          f"{worst:.2e} at T = {worst_T:.3e} K (x_HI > 1e-4 only)")
    if worst > 5.0e-3:
        raise RuntimeError(
            f"CIE hydrogen ionisation balance from rate coefficients disagrees with "
            f"AtomDB's tabulated ion balance by {worst:.3e} at T = {worst_T:.3e} K. "
            f"That is far beyond the float32 quantisation the rate route exists to avoid.")
    return x_HII, x_HI


# Table writing
def write_table(path, header_lines, colnames, columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = [np.asarray(c, dtype=float) for c in columns]
    n = len(cols[0])
    with open(path, "w") as fh:
        for line in header_lines:
            fh.write("# " + line.rstrip() + "\n")
        hdr = "".join(f"{c:>22s}" for c in colnames)
        fh.write("#" + hdr[1:] + "\n")   # keep the header aligned with the data columns
        for i in range(n):
            fh.write("".join(f"{c[i]:22.9e}" for c in cols) + "\n")
    print(f"  wrote {path}  ({n} rows)")


def provenance_header(cfg, cfg_hash, cfg_path, extra):
    import pyatomdb
    atomdb_ver = open(os.path.expandvars("$ATOMDB/VERSION")).read().strip()
    tb = cfg["tables"]
    lines = [
        "GENERATED FILE -- do not edit by hand.",
        f"generator      : tools/make_emissivity_tables.py (via tools/make_emissivity_tables.jl)",
        f"date_utc       : {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}",
        f"python         : {sys.version.split()[0]}",
        f"pyatomdb       : {pyatomdb.__version__}",
        f"atomdb_data    : v{atomdb_ver}   (pinned; Olivares et al. 2025 used v3.0.9)",
        f"numpy          : {np.__version__}",
        f"config         : {cfg_path}",
        f"config_hash    : {cfg_hash}",
        f"grid           : {tb['n_points']} points, log-spaced, "
        f"{tb['T_min_K']:.3e} K .. {tb['T_max_K']:.3e} K",
        "convention     : value is PER n_e n_H  ->  eps[erg cm^-3 s^-1] = n_e n_H * value",
        "mu set         : mu = 0.6173, mu_e = 2/(1+X) = 1.17647, mu_H = 1/X = 1.42857, X = 0.70",
        "                 (fixed fully-ionised, matching the Athena++ Townsend solver; the true",
        "                  ionisation state is folded into the table VALUE, not the prefactor)",
    ]
    return lines + list(extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="emission_config.toml")
    ap.add_argument("--fi-cold", type=float, required=True,
                    help="Cold-branch hydrogen ionisation fraction f_i, extracted from "
                         "schure_curve.jl by the Julia driver. Never hardcode this.")
    ap.add_argument("--fi-source", default="(unspecified)",
                    help="Provenance string for --fi-cold, recorded in the table header.")
    ap.add_argument("--ne-nh-fixed", type=float, required=True,
                    help="(n_e/n_H) at the FIXED fully-ionised composition the solver uses, "
                         "= MU_H/MU_E from parameters.jl. Supplied by the Julia driver so this "
                         "generator never re-derives a composition constant.")
    ap.add_argument("--T-split", type=float, default=1.0e4,
                    help="Below this T the prescription sets x_HII; above it, AtomDB CIE.")
    ap.add_argument("--outdir", default="setups/emissivity_tables")
    args = ap.parse_args()

    with open(args.config, "rb") as fh:
        cfg = tomllib.load(fh)
    cfg_hash = sha256_file(args.config)

    tb, xr, ha = cfg["tables"], cfg["xray"], cfg["halpha"]
    T = np.logspace(np.log10(tb["T_min_K"]), np.log10(tb["T_max_K"]), int(tb["n_points"]))
    E_HA = float(ha["E_Halpha_erg"])

    print("== AtomDB / APEC session ==", flush=True)
    sess = build_apec_session(xr["abundset"], xr["metallicity"])
    dc = {}

    # ---------------- the ionisation fold ----------------
    # Atomic-physics emissivities (APEC's Lambda, and the H-alpha channel formulae
    # below) are per the TRUE n_e n_H. The pipeline multiplies them by the FIXED
    # fully-ionised n_e n_H, because that is what the Athena++ Townsend solver
    # applies and what parameters.jl::cooling_rate_cgs computes. Converting
    # between the two is a single factor,
    #
    #     fold(T) = chi(T) / (n_e/n_H)_FI ,     chi = true n_e/n_H in CIE,
    #
    # which is EXACTLY the construction schure_curve.jl uses for the cooling
    # table (Lambda_table = conv * Lambda_hd = conv * chi * Lambda_N, with
    # conv = 1/(n_e/n_H)_FI = 2X/(1+X)); verified against Schure Table 2, whose
    # own columns satisfy Lambda_hd = chi * Lambda_N to 1.2e-4.
    #
    # Getting this wrong is not cosmetic: at the 1e4 K floor chi ~ 1.9e-3 while
    # (n_e/n_H)_FI = 1.214, so omitting the fold over-states the emissivity of
    # the coldest gas by ~700x. At T > 1e5 K the fold is ~0.97 and nothing
    # changes materially.
    print("== CIE ionisation fold ==", flush=True)
    schure_ne = read_schure_ne_nH(os.path.join(os.path.dirname(args.config),
                                               "setups", "schure_cie_table2.txt"))
    chi = cie_electron_per_H(T, xr["abundset"], xr["metallicity"], dc,
                             schure_table2=schure_ne)
    NE_NH_FI = float(args.ne_nh_fixed)
    fold = chi / NE_NH_FI
    print(f"  (n_e/n_H)_FI = {NE_NH_FI:.6f} (from parameters.jl)   "
          f"fold(1e4 K) = {np.interp(4.0, np.log10(T), fold):.4e}   "
          f"fold(1e7 K) = {np.interp(7.0, np.log10(T), fold):.4f}")

    # ---------------- soft X-ray band ----------------
    print("== soft X-ray band emissivity ==", flush=True)
    lam_band_raw, lam_tot_raw, lam_soft_raw, lam_hard_raw = apec_band_and_total(
        sess, T, xr["band_lo_keV"], xr["band_hi_keV"])
    lam_band = lam_band_raw * fold
    lam_tot = lam_tot_raw * fold
    lam_soft = lam_soft_raw * fold
    lam_hard = lam_hard_raw * fold
    # The band FRACTION is a ratio of two folded quantities, so the fold cancels;
    # it stays a pure atomic-physics number.
    frac = np.where(lam_tot_raw > 0, lam_band_raw / np.maximum(lam_tot_raw, 1e-300), 0.0)

    xray_path = os.path.join(args.outdir, os.path.basename(xr["table"]))
    write_table(
        xray_path,
        provenance_header(cfg, cfg_hash, args.config, [
            f"quantity       : Lambda_X, {xr['band_lo_keV']} - {xr['band_hi_keV']} keV "
            f"(Chandra soft band; Olivares+25, Sun+21)",
            f"abundance set  : {xr['abundset']} (AtomDB); metals scaled by Z = {xr['metallicity']} Zsun",
            "                 Lodd09 = Lodders & Palme (2009) proto-solar, the closest AtomDB match",
            "                 to the Lodders proto-solar set behind the Schure+09 SPEX curve that",
            "                 the simulation itself was run with.",
            "Lambda_total   : APEC's own emitted power integrated over 1e-5 - 100 keV.  It is NOT",
            "                 a true bolometric value below ~1e5 K (sub-0.01 eV IR is excluded);",
            "                 use it only for the band-fraction diagnostic, and compare against",
            "                 the Schure table for a real bolometric reference.",
            f"ionisation fold: values are MULTIPLIED by chi(T)/(n_e/n_H)_FI = "
            f"chi(T)/{NE_NH_FI:.6f}, so that",
            "                 eps = (fixed fully-ionised n_e n_H) x value  reproduces the TRUE",
            "                 n_e,true n_H Lambda. Same construction as schure_curve.jl's",
            "                 Lambda_table = conv x Lambda_hd. chi is tabulated as `ne_per_nH`.",
            "band_fraction  : ratio of the two UNFOLDED emissivities (the fold cancels).",
            "Lambda_soft/hard: the band split at 1 keV (0.5-1.0 and 1.0-2.0 keV), folded like",
            "                 Lambda_band. Two channels are the minimum that can separate a",
            "                 cool from a hot component, which is what §F2's pGMCA stand-in",
            "                 needs; Lambda_soft + Lambda_hard == Lambda_band by construction.",
            "Lambda_*_atomic: the UNFOLDED APEC values, per the TRUE n_e n_H. Kept so the fold",
            "                 itself is checkable: Lambda_band == Lambda_band_atomic * ne_per_nH",
            "                 / (n_e/n_H)_FI, asserted in test/test_emissivity.jl. Do NOT feed",
            "                 these to the pipeline -- they are in the wrong convention for it.",
            "PROVENANCE     : apec",
        ]),
        ["T_K", "Lambda_band", "Lambda_total", "band_fraction", "ne_per_nH",
         "Lambda_band_atomic", "Lambda_total_atomic", "Lambda_soft", "Lambda_hard"],
        [T, lam_band, lam_tot, frac, chi, lam_band_raw, lam_tot_raw, lam_soft, lam_hard],
    )

    # ---------------- H-alpha ingredients ----------------
    print("== H-alpha channels ==", flush=True)
    q_col, P_branch, contrib = halpha_collisional_rate(T, dc)
    alpha_B = alpha_halpha_case_b(T)
    x_cie, xHI_cie = cie_hydrogen_ionfrac(T, dc)

    n_by_shell = ", ".join(f"n={k}: {v} levels" for k, v in sorted(contrib.items()))
    print(f"  Case-B cascade included excitations to {n_by_shell}")

    # AtomDB H I is FINE-STRUCTURE resolved (100 levels, n up to 10), so P_branch
    # is indexed by sublevel, not by shell. Report statistical-weight-averaged
    # shell values, and assert the actual Case-B invariant over EVERY n = 3
    # sublevel rather than spot-checking 3s: the only radiative exit from n = 3
    # once the Lyman transitions are dropped is 3 -> 2, which IS H-alpha, so
    # P must be exactly 1 for all of 3s, 3p_1/2, 3p_3/2, 3d_3/2, 3d_5/2.
    # Checking only 3s would not notice a broken Case-B filter, because 3s has no
    # dipole-allowed decay to 1s in the first place -- it is 3p that collapses
    # (A(3p->1s) = 1.6e8 vs A(3p->2s) = 2.2e7, so P(3p) -> 0.118).
    lvdat_chk = _atomdb_lv(dc)
    n_quan = np.asarray(lvdat_chk[1].data.field("N_Quan"), dtype=int)
    deg = np.asarray(lvdat_chk[1].data.field("Lev_Deg"), dtype=float)
    shell_P = {}
    for n in range(3, int(n_quan.max()) + 1):
        m = n_quan == n
        if m.any():
            shell_P[n] = float(np.sum(deg[m] * P_branch[m]) / np.sum(deg[m]))
    print("  Case-B P_Halpha by shell (g-weighted): " +
          ", ".join(f"n={n}: {v:.4f}" for n, v in sorted(shell_P.items())))
    bad = np.where((n_quan == 3) & (np.abs(P_branch - 1.0) > 1e-12))[0]
    if len(bad):
        raise RuntimeError(
            f"Case-B cascade is broken: P_Halpha != 1 for n = 3 sublevel(s) "
            f"{[int(b) + 1 for b in bad]} (values {P_branch[bad]}). Under Case B the "
            f"only exit from n = 3 is 3 -> 2, so every n = 3 level must have P = 1. "
            f"Check the `keep = n_quan[lo - 1] >= 2` Lyman filter in "
            f"halpha_case_b_branching.")
    print(f"  Case-B invariant OK: P_Halpha == 1 for all {int((n_quan == 3).sum())} "
          f"n = 3 sublevels")

    def halpha_table(x_HII, x_HI, chi_p, name, prescription_lines, path):
        # gamma_rec / gamma_col below are per the TRUE n_e n_H; `chi_p / NE_NH_FI`
        # folds them into the fixed fully-ionised convention (see above).
        # `chi_p` is the prescription's OWN electron-per-hydrogen ratio: for the
        # ionised bracket the floor gas is fully ionised, so its chi is the
        # high-T plateau value, not the CIE value at 1e4 K.
        fold_p = chi_p / NE_NH_FI
        g_rec = x_HII * alpha_B * E_HA * fold_p
        g_col = x_HI * q_col * E_HA * fold_p
        write_table(
            path,
            provenance_header(cfg, cfg_hash, args.config, [
                f"quantity       : gamma_Halpha ({name}) = gamma_rec + gamma_col",
                f"E_Halpha       : {E_HA:.5e} erg  (hc / 6562.8 A)",
                "recombination  : Case B, alpha_eff = 1.17e-13 T4^(-0.942-0.031 ln T4) cm^3/s",
                "                 Draine (2011) eq. 14.8; anchored to Osterbrock & Ferland (2006)",
                "                 Table 4.4 (alpha_Hbeta^eff = 3.03e-14, Halpha/Hbeta = 2.86 at 1e4 K).",
                "                 Fit range 5e3-3e4 K; EXTRAPOLATED above 3e4 K, where the channel",
                "                 is negligible.",
                "collisional    : q_eff = sum_u q_(1s->u) * P_Halpha(u) over n_u >= 3, with",
                "                 q from AtomDB H I EC (Anderson, Ballance, Badnell & Summers 2002,",
                "                 JPhB 35, 1613) via pyatomdb's Maxwellian integrator, and Case-B",
                "                 cascade probabilities P_Halpha computed from AtomDB H I LA rates",
                "                 with every n->1 transition dropped.",
                f"                 P_Halpha(n=3) = {P_branch[4]:.4f} (must be 1), "
                f"P_Halpha(n=4) = {P_branch[9]:.4f}",
                f"ionisation fold: gamma is MULTIPLIED by chi(T)/{NE_NH_FI:.6f} so that",
                "                 eps = (fixed fully-ionised n_e n_H) x gamma is the TRUE rate.",
                "                 chi = n_e/n_H is tabulated as `ne_per_nH`.",
            ] + prescription_lines),
            ["T_K", "gamma_total", "gamma_rec", "gamma_col", "x_HII", "x_HI", "ne_per_nH"],
            [T, g_rec + g_col, g_rec, g_col, x_HII, x_HI, chi_p],
        )
        return g_rec + g_col

    # FIDUCIAL: Schure continuity f_i below T_split, AtomDB CIE above.
    # Below T_split the Schure continuity value f_i IS n_e/n_H (that is what
    # Schure Table 3 parameterises), so it serves as both x_HII and chi there.
    # This prescription uses one number for both; it
    # neglects the metal-donated electrons that dominate n_e in the true
    # Dalgarno & McCray low-T branch.
    x_fid = np.where(T <= args.T_split, args.fi_cold, x_cie)
    xHI_fid = np.where(T <= args.T_split, 1.0 - args.fi_cold, xHI_cie)
    chi_fid = np.where(T <= args.T_split, args.fi_cold, chi)
    g_fid = halpha_table(
        x_fid, xHI_fid, chi_fid, "FIDUCIAL: schure_fi",
        [f"ionisation     : T > {args.T_split:.3e} K -> AtomDB CIE ion balance for H;",
         f"                 T <= {args.T_split:.3e} K -> f_i = {args.fi_cold:.6e} (constant)",
         f"                 f_i provenance: {args.fi_source}",
         "PRESCRIPTION   : schure_fi"],
        os.path.join(args.outdir, os.path.basename(ha["table_fiducial"])),
    )

    # BRACKET: fully ionised floor.
    T_ion = float(ha["bracket_T_ionized_K"])
    # "Fully ionised floor" means the floor gas is ionised, so BOTH x_HII -> 1
    # and chi -> the fully-ionised plateau value (chi at the top of the grid).
    chi_FI = float(chi[-1])
    x_brk = np.where(T <= T_ion, 1.0, x_cie)
    xHI_brk = np.where(T <= T_ion, 0.0, xHI_cie)
    chi_brk = np.where(T <= T_ion, chi_FI, chi)
    g_brk = halpha_table(
        x_brk, xHI_brk, chi_brk, "BRACKET: ionized floor",
        [f"ionisation     : x_HII = 1 for T <= {T_ion:.3e} K, AtomDB CIE above.",
         f"                 chi = {chi_FI:.4f} there (fully-ionised plateau).",
         "                 SENSITIVITY BRACKET ONLY (task.md §D4) -- not the science default.",
         "PRESCRIPTION   : ionized"],
        os.path.join(args.outdir, os.path.basename(ha["table_bracket"])),
    )

    # VALIDATION overlay: APEC's own CIE H-alpha.
    print("== APEC H-alpha cross-check ==", flush=True)
    g_apec = apec_halpha(sess, T, E_HA) * fold
    write_table(
        os.path.join(args.outdir, os.path.basename(ha["table_apec_check"])),
        provenance_header(cfg, cfg_hash, args.config, [
            "quantity       : gamma_Halpha from APEC's own 6564.6 A H I multiplet (Case A, CIE).",
            "CROSS-CHECK ONLY.  Case A (not B) and locked to CIE, so it cannot describe the",
            "sub-1e4 K floor gas that carries our filament H-alpha.  Use it to verify the",
            "hand-assembled model where both are valid (roughly 1e4 - 1e5 K), nothing else.",
            f"ionisation fold: MULTIPLIED by chi(T)/{NE_NH_FI:.6f}, as the other tables.",
            "PROVENANCE     : apec-crosscheck",
        ]),
        ["T_K", "gamma_apec"],
        [T, g_apec],
    )

    # Numerical anchors for checking generated tables.
    def at(Tq, arr):
        return float(np.interp(np.log10(Tq), np.log10(T), arr))

    print("\n" + "=" * 74)
    print("  Anchors (task.md §A2 rubric)")
    print("=" * 74)
    print(f"  Lambda_X,band(1e7 K)      = {at(1e7, lam_band):.4e} erg cm^3 s^-1  "
          f"(target: within x2 of 3e-23  -> ratio {3e-23 / at(1e7, lam_band):.2f})")
    print(f"  band fraction  @ 1e7 K    = {at(1e7, frac):.4f}")
    print(f"  band fraction  @ 3e6 K    = {at(3e6, frac):.4f}")
    print(f"  band fraction  @ 1e6 K    = {at(1e6, frac):.5f}   (must fall below ~3e6 K)")
    print(f"  gamma_Halpha bracket(1e4) = {at(1e4, g_brk):.4e}  "
          f"(target: within x2 of 4e-25 -> ratio {4e-25 / at(1e4, g_brk):.2f})")
    print(f"  gamma_Halpha fiducial(1e4)= {at(1e4, g_fid):.4e}  "
          f"(lower by the ionisation suppression; reported, not gated)")
    ipk = int(np.argmax(g_fid[T <= 1e5]))
    print(f"  fiducial gamma peak at T  = {T[T <= 1e5][ipk]:.4e} K "
          f"(rubric expects the CIE collisional peak in 1.5e4 - 3e4 K)")
    print(f"  APEC H-alpha  @ 1e4 K     = {at(1e4, g_apec):.4e}   "
          f"(model/APEC = {at(1e4, g_fid) / max(at(1e4, g_apec), 1e-300):.2f})")
    print(f"  APEC H-alpha  @ 2e4 K     = {at(2e4, g_apec):.4e}   "
          f"(model/APEC = {at(2e4, g_fid) / max(at(2e4, g_apec), 1e-300):.2f})")
    print("=" * 74)

    # Estimate the effect of clamping coefficients below T_min_K.
    # Restricted to 3e3-9e3 K: the Case-B alpha_eff fit is quoted for T >= 5e3 K,
    # so anything much colder is a meaningless extrapolation of the recombination
    # term rather than a physical statement about the gas.
    T_sub = np.array([3.0e3, 5.0e3, 8.0e3, 9.5e3])
    x_sub = np.full_like(T_sub, args.fi_cold)
    q_sub, _, _ = halpha_collisional_rate(T_sub, dc)
    fold_sub = args.fi_cold / NE_NH_FI          # same fold as the fiducial floor
    g_sub = (x_sub * alpha_halpha_case_b(T_sub) * E_HA
             + (1.0 - x_sub) * q_sub * E_HA) * fold_sub
    print("\n  CLAMP DIAGNOSTIC -- physical fiducial gamma_Halpha below the table floor:")
    for Ts, gs in zip(T_sub, g_sub):
        print(f"    T = {Ts:8.1f} K : gamma = {gs:.4e}  "
              f"({gs / at(1e4, g_fid):.3e} x the clamped 1e4 K value)")
    print("  The pipeline CLAMPS to the 1e4 K value below 1e4 K, per task.md §A2. That is a")
    print("  modelling choice ('H-alpha traces the 1e4 K floor'), NOT a physical continuation:")
    print("  it over-states H-alpha from the coldest cells. Flagged in PROGRESS.md.")


if __name__ == "__main__":
    main()
