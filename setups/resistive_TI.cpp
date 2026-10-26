//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file turb.cpp
//! \brief Problem generator for turbulence driver
//!
//! DIAGNOSTIC OUTPUT LAYOUT (see InitUserMeshBlockData / UserWorkBeforeOutput /
//! InitUserMeshData for the authoritative tables):
//!
//!   user_out_var  0..7   (8 slots): force_x, force_y, force_z, cooling,
//!                        current_density, ohmic_heating, viscous_heating,
//!                        conductive_heating
//!   .hst user cols 0..12 (13 columns, i.e. the .hst file now carries THIRTEEN
//!                        user columns after the built-in ones): Mean Ms, Mean Ma,
//!                        Mean Ekin, Mean Emag, Mean p_b, Edot cool, T min,
//!                        Qohm/Einj, Qohm/Einj Ha, Qvis/Einj, Qvis/Einj Ha,
//!                        Qcnd/Einj Ha, Qcnd/Einj box
//!
//! RESTART CAVEAT: Athena++ opens the .hst in APPEND mode and writes the "# [n]=name" header
//! ONLY when <output1>/file_number == 0 (outputs/history.cpp:346 and :353), and file_number is
//! carried across restarts in the parameter dump (history.cpp:426).  A run continued with -r
//! from a checkpoint written by the PREVIOUS pgen therefore appends 13-user-column rows to a
//! file whose header still declares 11, and the two conduction columns end up nameless there.
//! file_reader.jl's read_hst detects exactly this (it warns and names them col25/col26).  To
//! get a proper header on the first restart with this binary, add <output1>/file_number = 0 to
//! the restart's athinput: that emits a second, wider header line, and read_hst takes the
//! widest header as the schema.  Nothing is lost either way -- only the column NAMES.
//!
//! SIGN WARNING: "conductive_heating" (= H_cond) and the two "Qcnd/*" history
//! columns are SIGNED -- conduction moves heat between cells rather than creating
//! it, so H_cond > 0 where a cell gains and H_cond < 0 where it loses, and the
//! volume integral over the periodic box vanishes to round-off.  The other two
//! dissipation channels (eta J^2, Phi_visc) are positive-definite.  Downstream
//! log-binned averagers that assume a positive field (geometric means, log-space
//! histograms, log colour scales) MUST NOT be applied to it; average it linearly.

//!
//! UNIFORM REFINEMENT AT RESTART  (e.g. 1024^3 steady state -> effective 2048^3)
//! Restart a single-level run with `-r <coarse>.rst -i <athinput>` where the athinput adds
//!     <mesh>/refinement = adaptive      <mesh>/numlevel = 2
//! and leaves <mesh>/nx* and <meshblock>/nx* UNTOUCHED (they describe the root grid; Athena++
//! copies mesh_size from the restart header and the block size must match the file).  The
//! unconditional flag RefineEverywhere() makes the AMR machinery split every MeshBlock once,
//! using Athena++'s conservative / divergence-free prolongation; MeshRefinement caps the
//! request at max_level, so nothing happens afterwards and nothing is ever derefined.
//!   * It MUST be `adaptive`: `refinement = static` + <refinementN> blocks are parsed only by
//!     the fresh-start Mesh constructor (mesh.cpp:336) and are silently IGNORED on restart.
//!     AMR is the only code path that creates blocks from existing data.
//!   * Ranks for the refining job must be <= number of blocks in the COARSE file
//!     (mesh.cpp:481).  Later restarts from the refined file may use up to 8x more.
//!   * The in-situ diagnostics need every block AND its neighbours on one level.  That used
//!     to be enforced by aborting on Mesh::multilevel at startup; it is now enforced where
//!     it matters, per block, in ComputeDissipation / ComputeConductionHeating
//!     (AbortIfLevelBoundary).  A uniformly refined mesh passes; a genuinely mixed-level
//!     SMR/AMR mesh still aborts loudly at the first history or hdf5 dump.
//!   * OU FORCE CARRY-OVER (<problem>/carry_force, default 1).  The AMR step rebuilds every
//!     MeshBlock and does NOT transfer ruser_meshblock_data (amr_loadbalance.cpp never
//!     touches it), so the driver's OU memory -- the real-space force arrays -- would come
//!     back as zeros and the forcing pattern would restart from a single random draw.
//!     ForceCarry* prevents that: while the mesh is still coarse the force field is projected
//!     onto the (few) driven Fourier modes, and right after the refinement it is rebuilt
//!     from those coefficients on the fine blocks.  The field is band-limited, so this is
//!     exact to round-off, independent of the MPI decomposition, and it is VERIFIED at run
//!     time (band-limit residual before, re-projection error after); if the residual is not
//!     at round-off the carry-over is skipped with a warning (legacy zero start).
//!     The rebuild happens at the start of the first cycle after the AMR step (before
//!     Drive()); a job that ENDS inside that one-cycle gap, or an output that falls in it,
//!     is covered by the same rebuild in UserWorkAfterLoop / UserWorkBeforeOutput.
//!   * The restart layout is unchanged: still 3 x (ncells3,ncells2,ncells1) user arrays, so
//!     every existing .rst file remains readable by this binary.

// C++ headers
#include <algorithm>
#include <cmath>
#include <ctime>
#include <cstring>
#include <limits>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"   // NeighborBlock levels (AbortIfLevelBoundary)
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../hydro/hydro_diffusion/hydro_diffusion.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../utils/utils.hpp"
#include "../cooling/cooling.hpp" // custom cooling
#include "../utils/turb_driver.hpp" // custom driving

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

// User defined source functions
void SourceFunctions(MeshBlock *pmb, const Real time, const Real dt,
             const AthenaArray<Real> &prim,
             const AthenaArray<Real> &prim_scalar,
             const AthenaArray<Real> &bcc,
             AthenaArray<Real> &cons,
             AthenaArray<Real> &cons_scalar);

// User defined time step
static Real cooling_timestep(MeshBlock *pmb);

// Cell-centred explicit dissipation rates (defined just above UserWorkBeforeOutput)
static void ComputeDissipation(MeshBlock *pmb, AthenaArray<Real> &qohm,
                               AthenaArray<Real> &qvis, AthenaArray<Real> *jmag);

// Cell-centred conductive heating rate H_cond = -div F_cond (defined just above
// UserWorkBeforeOutput, next to ComputeDissipation).  The two static helpers it is
// built from mirror, one-to-one, HydroDiffusion::ThermalFluxIso and
// Hydro::AddFluxDivergence; they are exposed separately only so that the
// diag_selftest=1 face-flux identity check can feed Athena's OWN cndflx through the
// very same divergence operator.  Every consumer of H_cond goes through
// ComputeConductionHeating.
static void ConductionFaceFlux(MeshBlock *pmb, const AthenaArray<Real> &prim,
                               AthenaArray<Real> *flx);
static void ConductionDivergence(MeshBlock *pmb, AthenaArray<Real> *flx,
                                 AthenaArray<Real> &qcond);
static void ComputeConductionHeating(MeshBlock *pmb, const AthenaArray<Real> &prim,
                                     AthenaArray<Real> &qcond,
                                     AthenaArray<Real> *flx_out = nullptr);

// diag_selftest drivers (no-ops unless <problem>/diag_selftest is 1 or 2)
static void ConductionSelfTestFluxIdentity(MeshBlock *pmb);
static void ConductionSelfTestSynthetic(MeshBlock *pmb);
static void ConductionSelfTestReport(int mode);
static void ConductionDivergenceIndependent(MeshBlock *pmb, AthenaArray<Real> *flx,
                                            AthenaArray<Real> &qcond);

// Cooling
static Cooling cooler;
static Real cfl_cool;
static Real start_cooling_time;

Real CellTemperature(const int k, const int j, const int i,
                     MeshBlock *pmb,
                     const AthenaArray<Real> &cons,
                     const AthenaArray<Real> &bcc);

// turbulence driver
static FewModeTurbulenceDriver Turbulence_Driver;
static Real dedt_heat_cgs;  // constant uniform heating rate (cgs units), read from athinput
static Real heat_tcut_code   = 0.0;  // heating taper midpoint heat_tcut_frac*T0 (code units); <=0 disables
static Real heat_twidth_code = 1.0;  // heating taper width heat_tcut_width*T0 (code units)

// Transport coefficients and OU injection rate (code units), read once from the input file
// in InitUserMeshData so the history callbacks -- which never see a ParameterInput -- and
// UserWorkBeforeOutput share a single source of truth.
static Real eta_ohm_code = 0.0;   // <problem>/eta_ohm  (explicit Ohmic diffusivity)
static Real nu_iso_code  = 0.0;   // <problem>/nu_iso   (explicit isotropic viscosity)
static Real dedt_inj     = 0.0;   // <problem>/dedt     (OU driving power, Edot_inj)

// Isotropic conduction coefficient as it appears in the INPUT FILE.  NOTE: the pgen
// never uses this number to compute anything -- Athena++'s own HydroDiffusion reads
// <problem>/kappa_iso itself (hydro_diffusion.cpp:67) and the diagnostic consumes the
// per-cell array hdif.kappa / the public scalar hdif.kappa_iso.  It is kept only for the
// startup banner and for the consistency assertion in ComputeConductionHeating, which
// guarantees the two readings can never silently disagree.
static Real kappa_iso_input   = 0.0;   // <problem>/kappa_iso
static Real kappa_aniso_input = 0.0;   // <problem>/kappa_aniso  (must be 0: see below)

// <problem>/diag_selftest: 0 = off (default, zero cost), 1 = face-flux identity against
// Athena's own HydroDiffusion::ThermalFluxIso at every hdf5 dump, 2 = closed-form
// synthetic-field unit tests of ComputeConductionHeating.
static int diag_selftest = 0;

// Initial-condition selector, <problem>/ic_mode:
//   "turb"      (default) production turbulence IC -- bit-for-bit unchanged
//   "cond_sine" static sinusoidal TEMPERATURE perturbation (conduction test)
//   "cond_isoT" uniform temperature with a density wave (discriminating zero test)
static std::string ic_mode = "turb";

// Halpha-emitting temperature window, converted once to CODE temperature (T = P/rho).
// Mirrors HALPHA_T_WINDOW_K = (8e3, 3e4) K in compare_spectrum.jl.
static Real halpha_tlo_code = 0.0;
static Real halpha_thi_code = 0.0;

// Code Units (cgs)
static Real const amu       = 1.6605e-24;   // atomic mass unit (g)
static Real const kb        = 1.380648e-16; // boltzmann constant (erg/K)
static Real const mu        = 0.6173;       // mean molecular weight (Solar)
                                            // X = 0.7; Z = 0.02

static Real const unit_len  = 3.086e21;     // 1 kpc
static Real const unit_temp = 1.0e6;        // 10^6 K
static Real const unit_n    = 1.0;          // cm^-3

static Real const unit_rho  = unit_n * amu * mu;
static Real const unit_pres = kb * unit_n * unit_temp;
static Real const unit_vel  = sqrt(unit_pres / unit_rho);
static Real const unit_time = unit_len / unit_vel;
static Real const unit_kap  = (unit_pres * unit_len * unit_len) /
                              (unit_time * unit_temp);
static Real const unit_gam  = (unit_pres/unit_time)/(unit_n*unit_n);

// Smooth heating switch f(T) = 0.5*(1 - tanh((Tcut - T)/width)): ->1 above the taper,
// ->0 (exponentially) below, so the uniform thermostat is negligible in the cold phase
// and heating there comes solely from resistive/viscous dissipation.
static Real HeatingSwitch(const Real temp_code) {
  if (heat_tcut_code <= 0.0) return 1.0;  // taper disabled: exact legacy behavior
  return 0.5*(1.0 - std::tanh((heat_tcut_code - temp_code)/heat_twidth_code));
}

//========================================================================================
// Uniform refinement at restart -- see "UNIFORM REFINEMENT AT RESTART" in the file header
//========================================================================================
//! Unconditional AMR flag.  MeshRefinement::CheckRefinementCondition() zeroes the request
//! once a block sits at Mesh::max_level, so with <mesh>/numlevel = 2 every block is split
//! exactly once; it never returns -1, so nothing is ever derefined.
static int RefineEverywhere(MeshBlock *pmb) {
  return 1;
}

//! True if any neighbour of this block lives on a different refinement level.
static bool BlockTouchesLevelBoundary(MeshBlock *pmb) {
  for (int n=0; n<pmb->pbval->nneighbor; ++n) {
    if (pmb->pbval->neighbor[n].snb.level != pmb->loc.level) return true;
  }
  return false;
}

//! Precondition of the in-situ diagnostics, checked per block at the point of use.  The
//! stencils difference ghost cells that, across a fine/coarse boundary, are prolongated
//! rather than copied, and the face fluxes there are not the flux-corrected ones the
//! integrator used.  On a single-level build of the mesh this returns immediately.
static void AbortIfLevelBoundary(MeshBlock *pmb, const char *caller) {
  if (!pmb->pmy_mesh->multilevel) return;
  if (!BlockTouchesLevelBoundary(pmb)) return;
  std::stringstream msg;
  msg << "### FATAL ERROR in resistive_TI.cpp " << caller << std::endl
      << "MeshBlock gid=" << pmb->gid << " (level " << pmb->loc.level << ") touches a "
      << "fine/coarse level boundary." << std::endl
      << "The in-situ dissipation diagnostics (eta J^2, Phi_visc, H_cond) are only valid "
      << "when a block and all of its neighbours share one refinement level.  A uniformly "
      << "refined mesh (<mesh>/refinement = adaptive, numlevel = 2, every block split once) "
      << "satisfies this; a genuinely mixed-level SMR/AMR mesh does not." << std::endl;
  ATHENA_ERROR(msg);
}

// ---- OU force carry-over across the one-off refinement --------------------------------
static int  fc_enabled  = 1;      // <problem>/carry_force
static int  fc_nmax     = 2;      // highest driven mode number per axis (<problem>/carry_nmax)
static bool fc_have     = false;  // coefficients taken on the coarse mesh and verified
static Real fc_resid    = -1.0;   // band-limit residual of the last projection
static std::vector<Real> fc_coef; // [3][nb1][nb1][nb1], nb1 = 2*fc_nmax+1
static bool uref_closed = false;  // refinement reported (or mesh was already refined)
static int  uref_nb0    = -1;     // nbtotal at the first cycle of this job
static const Real fc_tol = 1.0e-8;

//! 1D basis along one axis, tabulated on every cell (ghosts included) of one block:
//!   m = 0 -> 1,   m = 2n-1 -> cos(2 pi n x/L),   m = 2n -> sin(2 pi n x/L),   n = 1..nmax
static void ForceCarryTable(const int nmax, const int nc, const Real L,
                            AthenaArray<Real> &xv, std::vector<Real> &tab) {
  const int nb1 = 2*nmax + 1;
  tab.assign(static_cast<std::size_t>(nb1)*nc, 1.0);
  for (int n=1; n<=nmax; ++n) {
    const Real kw = 2.0*M_PI*static_cast<Real>(n)/L;
    for (int i=0; i<nc; ++i) {
      tab[static_cast<std::size_t>(2*n-1)*nc + i] = std::cos(kw*xv(i));
      tab[static_cast<std::size_t>(2*n  )*nc + i] = std::sin(kw*xv(i));
    }
  }
}

//! coef = <f, phi_abc> / <phi_abc, phi_abc> for the tensor-product basis, by direct
//! volume-weighted summation (the discrete trigonometric basis is exactly orthogonal on a
//! uniform periodic mesh with N > 2 nmax cells per axis).  Collective: one Allreduce.
static void ForceCarryProjectInto(Mesh *pm, std::vector<Real> &coef) {
  const int nb1 = 2*fc_nmax + 1;
  const std::size_t nb3 = static_cast<std::size_t>(nb1)*nb1*nb1;
  std::vector<Real> loc(3*nb3, 0.0);
  const Real Lx = pm->mesh_size.x1max - pm->mesh_size.x1min;
  const Real Ly = pm->mesh_size.x2max - pm->mesh_size.x2min;
  const Real Lz = pm->mesh_size.x3max - pm->mesh_size.x3min;
  const Real ivbox = 1.0/(Lx*Ly*Lz);
  std::vector<Real> bx, by, bz;
  for (int b=0; b<pm->nblocal; ++b) {
    MeshBlock *pmb = pm->my_blocks(b);
    const int nc1 = pmb->ncells1, nc2 = pmb->ncells2, nc3 = pmb->ncells3;
    ForceCarryTable(fc_nmax, nc1, Lx, pmb->pcoord->x1v, bx);
    ForceCarryTable(fc_nmax, nc2, Ly, pmb->pcoord->x2v, by);
    ForceCarryTable(fc_nmax, nc3, Lz, pmb->pcoord->x3v, bz);
    AthenaArray<Real> &f0 = pmb->ruser_meshblock_data[0];
    AthenaArray<Real> &f1 = pmb->ruser_meshblock_data[1];
    AthenaArray<Real> &f2 = pmb->ruser_meshblock_data[2];
    for (int k=pmb->ks; k<=pmb->ke; ++k) {
      for (int j=pmb->js; j<=pmb->je; ++j) {
        for (int i=pmb->is; i<=pmb->ie; ++i) {
          const Real dv = pmb->pcoord->GetCellVolume(k,j,i)*ivbox;
          const Real v0 = f0(k,j,i)*dv, v1 = f1(k,j,i)*dv, v2 = f2(k,j,i)*dv;
          for (int a=0; a<nb1; ++a) {
            const Real wa = (a == 0 ? 1.0 : 2.0)*bz[static_cast<std::size_t>(a)*nc3 + k];
            for (int c=0; c<nb1; ++c) {
              const Real wac = wa*(c == 0 ? 1.0 : 2.0)*by[static_cast<std::size_t>(c)*nc2 + j];
              const std::size_t o = (static_cast<std::size_t>(a)*nb1 + c)*nb1;
              for (int d=0; d<nb1; ++d) {
                const Real phi = wac*(d == 0 ? 1.0 : 2.0)*bx[static_cast<std::size_t>(d)*nc1 + i];
                loc[        o + d] += v0*phi;
                loc[  nb3 + o + d] += v1*phi;
                loc[2*nb3 + o + d] += v2*phi;
              }
            }
          }
        }
      }
    }
  }
  coef.assign(3*nb3, 0.0);
#ifdef MPI_PARALLEL
  MPI_Allreduce(loc.data(), coef.data(), static_cast<int>(3*nb3), MPI_ATHENA_REAL, MPI_SUM,
                MPI_COMM_WORLD);
#else
  coef = loc;
#endif
}

//! Evaluate the three force components from the coefficients at cell (k,j,i) of a block.
static inline void ForceCarryEval(const std::vector<Real> &coef, const int nb1,
                                  const std::vector<Real> &bx, const std::vector<Real> &by,
                                  const std::vector<Real> &bz, const int nc1, const int nc2,
                                  const int nc3, const int k, const int j, const int i,
                                  Real &g0, Real &g1, Real &g2) {
  const std::size_t nb3 = static_cast<std::size_t>(nb1)*nb1*nb1;
  g0 = 0.0; g1 = 0.0; g2 = 0.0;
  for (int a=0; a<nb1; ++a) {
    const Real za = bz[static_cast<std::size_t>(a)*nc3 + k];
    for (int c=0; c<nb1; ++c) {
      const Real zy = za*by[static_cast<std::size_t>(c)*nc2 + j];
      const std::size_t o = (static_cast<std::size_t>(a)*nb1 + c)*nb1;
      for (int d=0; d<nb1; ++d) {
        const Real phi = zy*bx[static_cast<std::size_t>(d)*nc1 + i];
        g0 += coef[        o + d]*phi;
        g1 += coef[  nb3 + o + d]*phi;
        g2 += coef[2*nb3 + o + d]*phi;
      }
    }
  }
}

//! Step 1/2 (coarse mesh, end of cycle, BEFORE the AMR step): project, then verify that the
//! force field really is band-limited to the basis by rebuilding it in place and taking
//! max|f - f_rebuilt| / max|f| over the whole domain.
static void ForceCarryProject(Mesh *pm) {
  ForceCarryProjectInto(pm, fc_coef);
  const int nb1 = 2*fc_nmax + 1;
  const Real Lx = pm->mesh_size.x1max - pm->mesh_size.x1min;
  const Real Ly = pm->mesh_size.x2max - pm->mesh_size.x2min;
  const Real Lz = pm->mesh_size.x3max - pm->mesh_size.x3min;
  Real mloc[2] = {0.0, 0.0}, mglb[2];
  std::vector<Real> bx, by, bz;
  for (int b=0; b<pm->nblocal; ++b) {
    MeshBlock *pmb = pm->my_blocks(b);
    const int nc1 = pmb->ncells1, nc2 = pmb->ncells2, nc3 = pmb->ncells3;
    ForceCarryTable(fc_nmax, nc1, Lx, pmb->pcoord->x1v, bx);
    ForceCarryTable(fc_nmax, nc2, Ly, pmb->pcoord->x2v, by);
    ForceCarryTable(fc_nmax, nc3, Lz, pmb->pcoord->x3v, bz);
    for (int k=pmb->ks; k<=pmb->ke; ++k) {
      for (int j=pmb->js; j<=pmb->je; ++j) {
        for (int i=pmb->is; i<=pmb->ie; ++i) {
          Real g0, g1, g2;
          ForceCarryEval(fc_coef, nb1, bx, by, bz, nc1, nc2, nc3, k, j, i, g0, g1, g2);
          const Real f0 = pmb->ruser_meshblock_data[0](k,j,i);
          const Real f1 = pmb->ruser_meshblock_data[1](k,j,i);
          const Real f2 = pmb->ruser_meshblock_data[2](k,j,i);
          mloc[0] = std::fmax(mloc[0], std::fmax(std::fabs(f0-g0),
                              std::fmax(std::fabs(f1-g1), std::fabs(f2-g2))));
          mloc[1] = std::fmax(mloc[1], std::fmax(std::fabs(f0),
                              std::fmax(std::fabs(f1), std::fabs(f2))));
        }
      }
    }
  }
#ifdef MPI_PARALLEL
  MPI_Allreduce(mloc, mglb, 2, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#else
  mglb[0] = mloc[0]; mglb[1] = mloc[1];
#endif
  fc_resid = (mglb[1] > 0.0) ? mglb[0]/mglb[1] : 0.0;
  fc_have  = (mglb[1] > 0.0) && (fc_resid <= fc_tol);
}

//! Rebuild the three force arrays of ONE block from fc_coef.  Purely local (no MPI), so it
//! is safe inside per-MeshBlock hooks.  Ghost cells are filled too (periodic images).
static void ForceCarryRestoreBlock(Mesh *pm, MeshBlock *pmb) {
  const int nb1 = 2*fc_nmax + 1;
  const Real Lx = pm->mesh_size.x1max - pm->mesh_size.x1min;
  const Real Ly = pm->mesh_size.x2max - pm->mesh_size.x2min;
  const Real Lz = pm->mesh_size.x3max - pm->mesh_size.x3min;
  const int nc1 = pmb->ncells1, nc2 = pmb->ncells2, nc3 = pmb->ncells3;
  std::vector<Real> bx, by, bz;
  ForceCarryTable(fc_nmax, nc1, Lx, pmb->pcoord->x1v, bx);
  ForceCarryTable(fc_nmax, nc2, Ly, pmb->pcoord->x2v, by);
  ForceCarryTable(fc_nmax, nc3, Lz, pmb->pcoord->x3v, bz);
  for (int k=0; k<nc3; ++k) {
    for (int j=0; j<nc2; ++j) {
      for (int i=0; i<nc1; ++i) {
        Real g0, g1, g2;
        ForceCarryEval(fc_coef, nb1, bx, by, bz, nc1, nc2, nc3, k, j, i, g0, g1, g2);
        pmb->ruser_meshblock_data[0](k,j,i) = g0;
        pmb->ruser_meshblock_data[1](k,j,i) = g1;
        pmb->ruser_meshblock_data[2](k,j,i) = g2;
      }
    }
  }
}

//! Step 2/2 (fine mesh, after the AMR step and before the next Drive()): rebuild the force
//! arrays on every local block, then re-project on the fine mesh and return
//! max|coef_fine - coef_coarse| / max|coef_coarse| as an end-to-end check.  Collective.
static Real ForceCarryRestore(Mesh *pm) {
  for (int b=0; b<pm->nblocal; ++b) ForceCarryRestoreBlock(pm, pm->my_blocks(b));
  std::vector<Real> chk;
  ForceCarryProjectInto(pm, chk);
  Real dmax = 0.0, cmax = 0.0;
  for (std::size_t n=0; n<chk.size(); ++n) {
    dmax = std::fmax(dmax, std::fabs(chk[n] - fc_coef[n]));
    cmax = std::fmax(cmax, std::fabs(fc_coef[n]));
  }
  return (cmax > 0.0) ? dmax/cmax : 0.0;
}

//! One-off close-out after an AMR step changed the block count: restore the OU force and
//! report.  COLLECTIVE -- call only from Mesh-level hooks that every rank reaches
//! (UserWorkBeforeLoop, UserWorkAfterLoop).  `lev` = current_level - root_level.
//! Afterwards the coefficients are invalidated (fc_have = false) so that stale data can
//! never be written over an OU state that has since evolved, and the reference block count
//! is advanced so that only a FURTHER mesh change can trigger another close-out.
static void UniformRefineCloseout(Mesh *pm, const int lev) {
  Real reproj = -1.0;
  const bool restored = (fc_enabled && fc_have);
  if (restored) reproj = ForceCarryRestore(pm);
  if (Globals::my_rank == 0) {
    std::cout << std::endl
              << "[uniform-refine] cycle=" << pm->ncycle << " time=" << pm->time
              << ": MeshBlocks " << uref_nb0 << " -> " << pm->nbtotal
              << ", effective grid " << (pm->mesh_size.nx1 << lev) << " x "
              << (pm->mesh_size.nx2 << lev) << " x " << (pm->mesh_size.nx3 << lev) << std::endl;
    if (restored) {
      std::cout << "[uniform-refine] OU force carried over: band-limit residual = "
                << fc_resid << ", re-projection error = " << reproj
                << ((reproj <= fc_tol) ? "  (PASS)" : "  (FAIL -- inspect force_x/y/z)")
                << std::endl;
    } else if (fc_enabled) {
      std::cout << "[uniform-refine] WARNING: OU force NOT carried over (band-limit "
                << "residual = " << fc_resid << " > " << fc_tol << ", or the force was "
                << "identically zero).  The driver restarts its OU memory from zero; "
                << "check <problem>/carry_nmax against the driven modes." << std::endl;
    } else {
      std::cout << "[uniform-refine] carry_force = 0: the driver restarts its OU memory "
                << "from zero on the refined mesh." << std::endl;
    }
    std::cout << std::endl;
  }
  fc_have  = false;
  uref_nb0 = pm->nbtotal;
}

//========================================================================================
// calculate history outputs
//========================================================================================
static Real hst_turbulence(MeshBlock *pmb, int iout) {
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;

  Real gam, c_s;
  if (NON_BAROTROPIC_EOS) {
    gam = pmb->peos->GetGamma();
  } else {
    c_s =  pmb->peos->GetIsoSoundSpeed();
  }

  AthenaArray<Real> vol(pmb->ncells1);
  Real sum = 0;

  for (int k = ks; k <= ke; k++) {
    for (int j = js; j <= je; j++) {
      pmb->pcoord->CellVolume(k, j, is, ie, vol);
      for (int i = is; i <= ie; i++) {
        Real vel2 = (pmb->phydro->w(IVX, k, j, i) * pmb->phydro->w(IVX, k, j, i) +
                     pmb->phydro->w(IVY, k, j, i) * pmb->phydro->w(IVY, k, j, i) +
                     pmb->phydro->w(IVZ, k, j, i) * pmb->phydro->w(IVZ, k, j, i));

        if (NON_BAROTROPIC_EOS) {
          c_s = std::sqrt(gam * pmb->phydro->w(IPR, k, j, i) /
                          pmb->phydro->w(IDN, k, j, i)); // speed of sound
        }

        Real e_kin = 0.5 * pmb->phydro->w(IDN, k, j, i) * vel2;

        if (iout == 0) { // Ms
          sum += vol(i) * std::sqrt(vel2) / c_s;
        } else if (iout == 2) { // Ekin
          sum += vol(i) * e_kin;
        }

        if (MAGNETIC_FIELDS_ENABLED) {
          Real B2 = (pmb->pfield->bcc(IB1, k, j, i) * pmb->pfield->bcc(IB1, k, j, i) +
                     pmb->pfield->bcc(IB2, k, j, i) * pmb->pfield->bcc(IB2, k, j, i) +
                     pmb->pfield->bcc(IB3, k, j, i) * pmb->pfield->bcc(IB3, k, j, i));

          Real e_mag = 0.5 * B2;

          if (iout == 1) { // Ma
            sum += vol(i) * std::sqrt(e_kin / e_mag);
          } else if (iout == 3) { // Emag
            sum += vol(i) * e_mag;
          } else if (iout == 4) { // plasma beta
            if (NON_BAROTROPIC_EOS) {
              sum += vol(i) * pmb->phydro->w(IPR, k, j, i) / e_mag;
            } else {
              sum += vol(i) * pmb->phydro->w(IDN, k, j, i) * c_s * c_s / e_mag;
            }
          } else if (iout == 5) { // total cooling
            sum += vol(i) * pmb->user_out_var(3,k,j,i);
          }
        }
      }
    }
  }
  return sum;
}

// Minimum cell temperature (code units) over the domain; enrolled with
// UserHistoryOperation::min.  Monitors the cold-phase floor once the uniform
// heating is tapered off, since no explicit temperature floor is imposed.
static Real hst_tmin(MeshBlock *pmb, int iout) {
  Real tmin = 1.0e30;
  for (int k = pmb->ks; k <= pmb->ke; k++) {
    for (int j = pmb->js; j <= pmb->je; j++) {
      for (int i = pmb->is; i <= pmb->ie; i++) {
        tmin = std::fmin(tmin, pmb->phydro->w(IPR,k,j,i)/pmb->phydro->w(IDN,k,j,i));
      }
    }
  }
  return tmin;
}

// Enrolled index of the FIRST of the explicit-dissipation fractions, and their count
// (see hst_dissipation).  Athena++ passes the enrolled index back as `iout`.
// IHST_DISS_N was raised 4 -> 6 when the two conduction columns were appended; the
// thread_local cache below is sized by it, so the two stay in step automatically.
static const int IHST_DISS0  = 7;
static const int IHST_DISS_N = 6;

// Per-MeshBlock cache: Athena++ invokes each enrolled history function separately for every
// MeshBlock, so without this the six columns would repeat the same O(N^3) stencil pass six
// times per history dump.  Keyed on (block, cycle, time); a miss simply recomputes, so
// correctness never depends on the cache.  thread_local keeps it safe if the history loop is
// ever OpenMP-parallelised over blocks.
static thread_local MeshBlock *diss_cache_block = nullptr;
static thread_local int  diss_cache_cycle = -1;
static thread_local Real diss_cache_time  = -1.0;
static thread_local Real diss_cache[IHST_DISS_N] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

//! \brief Explicit dissipation power as a FRACTION of the OU injection rate Edot_inj = dedt.
//!
//!   iout 7 : int_box    eta J^2       dV / Edot_inj
//!   iout 8 : int_Halpha eta J^2       dV / Edot_inj
//!   iout 9 : int_box    Phi_visc      dV / Edot_inj
//!   iout 10: int_Halpha Phi_visc      dV / Edot_inj
//!   iout 11: int_Halpha H_cond        dV / Edot_inj   ("Qcnd/Einj Ha")
//!   iout 12: int_box    H_cond        dV / Edot_inj   ("Qcnd/Einj box")
//!
//! These are the .hst time series of the box-integrated quantities that compare_spectrum.jl
//! evaluates per snapshot from "ohmic_heating"/"viscous_heating" (page 5/6, `integrated_heating`
//! divided by `dedt`): same integrands, same Halpha mask, same normalisation -- but sampled at
//! the history cadence rather than the (sparse) hdf5 cadence, so the saturated state can be
//! timed.  The oscillation period read off these curves sets the minimum run time needed at the
//! highest resolution.
//!
//! CONDUCTION IS DIFFERENT IN KIND from the other two channels and the two new columns must be
//! read accordingly:
//!   * "Qcnd/Einj Ha" is the NET conductive power deposited in Halpha-window gas.  It is
//!     SIGNED, and it is a genuine term of the cold-phase energy budget
//!         Edot_cool,cold = Q_eta + Q_nu + Q_cond + Edot_inflow,
//!     not a dissipation rate: conduction transports heat into the filaments from the hot
//!     sheath rather than creating it.
//!   * "Qcnd/Einj box" integrates H_cond over the WHOLE domain.  By the discrete Gauss theorem
//!     the face fluxes telescope on a periodic mesh, so this column is a LIVE CONSERVATION
//!     MONITOR that must sit at round-off (|value| ~ 1e-16 x the sum of |H_cond|) for the whole
//!     run.  A drift away from zero means the diagnostic and the integrator have parted company.
//!
//! Edot_inj is a constant, so dividing each MeshBlock's partial integral by it commutes with
//! the sum Athena++ performs over blocks and MPI ranks.  Undriven runs (dedt <= 0) report 0
//! for ALL six columns -- including the conduction pair, which keeps the normalisation
//! convention uniform.  (A pure-conduction test that still wants these columns can therefore
//! set a positive `dedt` and disable the driver with `dt_drive` larger than tlim; see the
//! athinput.cond_diag_* files.)
//!
//! NOTE: user_out_var(5)/(6)/(7) cannot be reused here -- Outputs::MakeOutputs deliberately skips
//! ApplyUserWorkBeforeOutput for "hst" output (outputs.cpp:1256), so those slots hold stale
//! values at history time.  ComputeDissipation()/ComputeConductionHeating() therefore rebuild
//! the fields from the current state, inside the SAME cached pass, so a history dump still costs
//! only one O(N^3) sweep per MeshBlock.
static Real hst_dissipation(MeshBlock *pmb, int iout) {
  if (dedt_inj <= 0.0) return 0.0;

  Mesh *pm = pmb->pmy_mesh;
  if (diss_cache_block != pmb || diss_cache_cycle != pm->ncycle
      || diss_cache_time != pm->time) {
    AthenaArray<Real> qohm, qvis, qcnd;
    qohm.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
    qvis.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
    qcnd.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
    ComputeDissipation(pmb, qohm, qvis, nullptr);   // |J| itself is not needed here
    ComputeConductionHeating(pmb, pmb->phydro->w, qcnd);

    AthenaArray<Real> vol(pmb->ncells1);
    Real ohm_tot = 0.0, ohm_win = 0.0, vis_tot = 0.0, vis_win = 0.0;
    Real cnd_tot = 0.0, cnd_win = 0.0;
    for (int k=pmb->ks; k<=pmb->ke; ++k) {
      for (int j=pmb->js; j<=pmb->je; ++j) {
        pmb->pcoord->CellVolume(k, j, pmb->is, pmb->ie, vol);
        for (int i=pmb->is; i<=pmb->ie; ++i) {
          Real qo = qohm(k,j,i)*vol(i);
          Real qv = qvis(k,j,i)*vol(i);
          Real qc = qcnd(k,j,i)*vol(i);
          ohm_tot += qo;
          vis_tot += qv;
          cnd_tot += qc;
          // Halpha mask on the same primitive temperature the analysis uses (T = press/rho).
          Real temp = pmb->phydro->w(IPR,k,j,i)/pmb->phydro->w(IDN,k,j,i);
          if (temp >= halpha_tlo_code && temp <= halpha_thi_code) {
            ohm_win += qo;
            vis_win += qv;
            cnd_win += qc;
          }
        }
      }
    }
    qohm.DeleteAthenaArray();
    qvis.DeleteAthenaArray();
    qcnd.DeleteAthenaArray();

    diss_cache[0] = ohm_tot/dedt_inj;
    diss_cache[1] = ohm_win/dedt_inj;
    diss_cache[2] = vis_tot/dedt_inj;
    diss_cache[3] = vis_win/dedt_inj;
    diss_cache[4] = cnd_win/dedt_inj;   // "Qcnd/Einj Ha"  (signed)
    diss_cache[5] = cnd_tot/dedt_inj;   // "Qcnd/Einj box" (conservation monitor, ~0)
    diss_cache_block = pmb;
    diss_cache_cycle = pm->ncycle;
    diss_cache_time  = pm->time;
  }

  return diss_cache[iout - IHST_DISS0];
}

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//========================================================================================
void Mesh::InitUserMeshData(ParameterInput *pin) {
  // Initialize cooling, and turbulence
  cooler = Cooling(pin->GetString("cooling","cooling_table"));
  Turbulence_Driver = FewModeTurbulenceDriver(pin);

  // Enroll user-defined physical source terms
  EnrollUserExplicitSourceFunction(SourceFunctions);

  // Enroll timestep so that dt <= min t_cool
  EnrollUserTimeStepFunction(cooling_timestep);

  AllocateUserHistoryOutput(7 + IHST_DISS_N);
  EnrollUserHistoryOutput(0, hst_turbulence, "Mean Ms");
  EnrollUserHistoryOutput(1, hst_turbulence, "Mean Ma");
  EnrollUserHistoryOutput(2, hst_turbulence, "Mean Ekin");
  EnrollUserHistoryOutput(3, hst_turbulence, "Mean Emag");
  EnrollUserHistoryOutput(4, hst_turbulence, "Mean p_b");
  EnrollUserHistoryOutput(5, hst_turbulence, "Edot cool");
  EnrollUserHistoryOutput(6, hst_tmin, "T min", UserHistoryOperation::min);
  // Explicit dissipation as a fraction of the injected power, whole box and Halpha window.
  EnrollUserHistoryOutput(IHST_DISS0 + 0, hst_dissipation, "Qohm/Einj");
  EnrollUserHistoryOutput(IHST_DISS0 + 1, hst_dissipation, "Qohm/Einj Ha");
  EnrollUserHistoryOutput(IHST_DISS0 + 2, hst_dissipation, "Qvis/Einj");
  EnrollUserHistoryOutput(IHST_DISS0 + 3, hst_dissipation, "Qvis/Einj Ha");
  // Conductive heating: NET (signed) power into the Halpha window, and the box integral,
  // which is a live conservation monitor and must stay at round-off on a periodic domain.
  EnrollUserHistoryOutput(IHST_DISS0 + 4, hst_dissipation, "Qcnd/Einj Ha");
  EnrollUserHistoryOutput(IHST_DISS0 + 5, hst_dissipation, "Qcnd/Einj box");

  // Read in cooling parameters
  cfl_cool  = pin->GetOrAddReal("cooling", "cfl_cool", 1.0);
  // Read in the constant heating rate (cgs units of energy gain rate per unit volume)
  // NOTE (2026-09-15): src/cooling/cooling.hpp converts this volumetric rate with an
  // extra 1/(mu^2 gamma) = 1.5746 (compute_constant_heating_factor), so the heating the
  // runs actually receive is 1.5746 x this value (63% of the initial cooling rate for the
  // fiducial 40% input). Kept as is on purpose; the paper reports the applied rate.
  dedt_heat_cgs = pin->GetReal("problem", "dedt_heat_cgs");
  // Read in the start time for cooling
  start_cooling_time = pin->GetOrAddReal("cooling", "start_cooling_time", 0.0);
  // Read in the initial gas density and pressure
  Real rho0  = pin->GetReal("problem", "rho0");
  Real pgas0 = pin->GetReal("problem", "pgas0");

  // Uniform heating is tapered off below ~heat_tcut_frac*T0 (T0 = pgas0/rho0) with a
  // tanh switch of width heat_tcut_width (both in units of T/T0), so cold-phase heating
  // comes solely from resistive/viscous dissipation.  Default frac 0 = taper disabled
  // (legacy behavior); production values: frac 0.1, width 0.01.
  Real heat_tcut_frac  = pin->GetOrAddReal("problem", "heat_tcut_frac", 0.0);
  Real heat_tcut_width = pin->GetOrAddReal("problem", "heat_tcut_width", 0.01);
  heat_tcut_code   = heat_tcut_frac * pgas0 / rho0;
  heat_twidth_code = std::fmax(heat_tcut_width, 1.0e-12) * pgas0 / rho0;  // guard /0

  // Transport coefficients and OU injection rate: cached here so the history callbacks and
  // UserWorkBeforeOutput all read the SAME values (they have no ParameterInput of their own).
  eta_ohm_code = pin->GetOrAddReal("problem", "eta_ohm", 0.0);
  nu_iso_code  = pin->GetOrAddReal("problem", "nu_iso",  0.0);
  dedt_inj     = pin->GetOrAddReal("problem", "dedt",    0.0);

  // ---- Conductive-heating diagnostic: parameters and preconditions -------------------
  // The conduction coefficient itself is NOT consumed from here (see kappa_iso_input);
  // these reads exist so the banner can report the run's conduction setup and so the two
  // unsupported configurations abort loudly at startup instead of silently dropping a term.
  kappa_iso_input   = pin->GetOrAddReal("problem", "kappa_iso",   0.0);
  kappa_aniso_input = pin->GetOrAddReal("problem", "kappa_aniso", 0.0);
  diag_selftest     = pin->GetOrAddInteger("problem", "diag_selftest", 0);
  ic_mode           = pin->GetOrAddString("problem", "ic_mode", "turb");

  if (kappa_aniso_input > 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in resistive_TI.cpp InitUserMeshData" << std::endl
        << "anisotropic conduction diagnostic not implemented: <problem>/kappa_aniso = "
        << kappa_aniso_input << " > 0." << std::endl
        << "The 'conductive_heating' user_out_var and the Qcnd/Einj history columns "
        << "reproduce ONLY HydroDiffusion::ThermalFluxIso (isotropic, F = -kappa rho grad T)."
        << std::endl
        << "Athena++ would additionally apply ThermalFluxAniso, whose contribution this "
        << "diagnostic would silently omit -- so refuse to run rather than report a wrong "
        << "conductive budget.  Set <problem>/kappa_aniso = 0 to proceed." << std::endl;
    ATHENA_ERROR(msg);
  }

  // ---- Uniform refinement at restart (see the file header) ----------------------------
  // The old startup abort on Mesh::multilevel is gone: a uniformly refined mesh is
  // multilevel in Athena++'s bookkeeping but has no fine/coarse boundary anywhere, which is
  // all the diagnostics need.  That precondition is now checked per block, at the point of
  // use, by AbortIfLevelBoundary().
  if (adaptive) EnrollUserRefinementCondition(RefineEverywhere);
  fc_enabled = pin->GetOrAddInteger("problem", "carry_force", 1);
  {
    int nmax = 0;
    const char *hk[4] = {"nhighx", "nhighy", "nhighz", "nhigh"};
    for (int d=0; d<4; ++d) {
      if (pin->DoesParameterExist("problem", hk[d])) {
        nmax = std::max(nmax, static_cast<int>(std::ceil(pin->GetReal("problem", hk[d]))));
      }
    }
    fc_nmax = pin->GetOrAddInteger("problem", "carry_nmax", std::max(nmax, 1));
  }

  if (diag_selftest < 0 || diag_selftest > 2) {
    std::stringstream msg;
    msg << "### FATAL ERROR in resistive_TI.cpp InitUserMeshData" << std::endl
        << "<problem>/diag_selftest = " << diag_selftest
        << " is out of range; allowed values are 0 (off), 1 (face-flux identity), "
        << "2 (synthetic-field unit tests)." << std::endl;
    ATHENA_ERROR(msg);
  }

  if (ic_mode != "turb" && ic_mode != "cond_sine" && ic_mode != "cond_isoT") {
    std::stringstream msg;
    msg << "### FATAL ERROR in resistive_TI.cpp InitUserMeshData" << std::endl
        << "<problem>/ic_mode = '" << ic_mode << "' is not recognised; allowed values are "
        << "'turb' (default, production), 'cond_sine', 'cond_isoT'." << std::endl;
    ATHENA_ERROR(msg);
  }

  // Halpha-emitting window for the "* Ha" history columns, in KELVIN (defaults match
  // HALPHA_T_WINDOW_K in compare_spectrum.jl) -> converted once to code temperature.
  Real halpha_T_lo_K = pin->GetOrAddReal("problem", "halpha_T_lo_K", 8.0e3);
  Real halpha_T_hi_K = pin->GetOrAddReal("problem", "halpha_T_hi_K", 3.0e4);
  halpha_tlo_code = halpha_T_lo_K / unit_temp;
  halpha_thi_code = halpha_T_hi_K / unit_temp;

  // Output initialization information
  if (Globals::my_rank == 0) {
    std::cout << "==============================================" << std::endl;
    std::cout << "Units                                         " << std::endl;
    std::cout << "==============================================" << std::endl;
    std::cout << "Unit Length         : " << unit_len*3.241e-19
                                          << " pc"    << std::endl;
    std::cout << "Unit Temperature    : " << unit_temp
                                          << " K"     << std::endl;
    std::cout << "Unit Number Density : " << unit_n
                                          << " cm^-3" << std::endl;
    std::cout << "Unit Velocity       : " << unit_vel*1e-5
                                          << " km/s"  << std::endl;
    std::cout << "Unit Time           : " << unit_time*3.171e-14
                                          << " Myr"   << std::endl;
    std::cout << std::endl;

    std::cout << "==============================================" << std::endl;
    std::cout << "Initialization                                " << std::endl;
    std::cout << "==============================================" << std::endl;
    std::cout << "Density     : " << rho0
                                           << " cm^-3" << std::endl;
    std::cout << "Temperature : " << unit_temp*pgas0/rho0
                                           << " K"     << std::endl;
    if (heat_tcut_code > 0.0) {
      std::cout << "Heating taper : off below ~" << unit_temp*heat_tcut_code << " K"
                << "  (heat_tcut_frac = " << heat_tcut_frac
                << ", heat_tcut_width = " << heat_tcut_width << ")" << std::endl;
    } else {
      std::cout << "Heating taper : disabled (uniform heating at all T)" << std::endl;
    }
    std::cout << std::endl;
    std::cout << "Cooling Table    : "
              << pin->GetString("cooling","cooling_table")     << std::endl;
    std::cout << std::endl;

    std::cout << "==============================================" << std::endl;
    std::cout << "Dissipation history columns                   " << std::endl;
    std::cout << "==============================================" << std::endl;
    std::cout << "eta_ohm / nu_iso : " << eta_ohm_code << " / " << nu_iso_code
                                       << " [code]" << std::endl;
    std::cout << "Edot_inj (dedt)  : " << dedt_inj << " [code]" << std::endl;
    std::cout << "Halpha window    : " << halpha_T_lo_K << " - " << halpha_T_hi_K << " K"
              << "  (T/T0 = " << halpha_tlo_code*rho0/pgas0
              << " - "        << halpha_thi_code*rho0/pgas0 << ")" << std::endl;
    if (dedt_inj <= 0.0) {
      std::cout << "  WARNING: dedt <= 0, all six Q*/Einj columns will be written as 0."
                << std::endl;
    }
    std::cout << "kappa_iso        : " << kappa_iso_input << " [code]";
    if (kappa_iso_input <= 0.0) {
      std::cout << "  (conduction OFF: 'conductive_heating' and the two Qcnd columns are 0)";
    }
    std::cout << std::endl;
    std::cout << "user_out_var     : 8 slots (0-6 unchanged, 7 = conductive_heating, SIGNED)"
              << std::endl;
    std::cout << "hst user columns : " << (7 + IHST_DISS_N)
              << " (the last two are the conduction pair)" << std::endl;
    std::cout << "refinement       : "
              << (adaptive ? "adaptive" : (multilevel ? "static" : "none"));
    if (adaptive) {
      std::cout << "  (root_level = " << root_level << ", max_level = " << max_level
                << ", current_level = " << current_level << ")" << std::endl
                << "                   "
                << (current_level < max_level
                    ? "every MeshBlock will be split once within the first cycles"
                    : "mesh already at max_level: nothing will be refined")
                << std::endl
                << "OU force carry    : " << (fc_enabled ? "on" : "off")
                << "  (modes 0.." << fc_nmax << " per axis)";
    }
    std::cout << std::endl;
    std::cout << "ic_mode          : " << ic_mode << std::endl;
    if (diag_selftest > 0) {
      std::cout << "diag_selftest    : " << diag_selftest
                << (diag_selftest == 1 ? "  (face-flux identity vs ThermalFluxIso)"
                                       : "  (synthetic-field unit tests)") << std::endl;
    }
    std::cout << std::endl;
  }

  return;
}

//========================================================================================
//! \fn void MeshBlock::InitUserMeshBlockData(ParameterInput *pin)
//========================================================================================

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  // user_out_var layout (all in CODE units: energy density per unit time for 3,5,6,7):
  //   0,1,2  force_x/y/z        OU driving force  (copied in UserWorkBeforeOutput)
  //   3      cooling            Edot from cooling+heating (written in SourceFunctions)
  //   4      current_density    |J| = |curl B|, staggering-consistent CT estimate
  //   5      ohmic_heating      eta_ohm * |J|^2  (matches the code's Ohmic dissipation)
  //   6      viscous_heating    2 rho nu S_ij S_ij  (traceless strain, explicit viscosity)
  //   7      conductive_heating H_cond = -div(-kappa rho grad T)  -- SIGNED, see
  //                             ComputeConductionHeating.  Same units as 5 and 6, so the
  //                             Julia side converts all three with units.pres_cgs/units.time_cgs.
  // Slots 0-6 are FROZEN: analysis code indexes uov by position, so new diagnostics append.
  AllocateUserOutputVariables(8);
  SetUserOutputVariableName(0, "force_x");
  SetUserOutputVariableName(1, "force_y");
  SetUserOutputVariableName(2, "force_z");
  SetUserOutputVariableName(3, "cooling");
  SetUserOutputVariableName(4, "current_density");
  SetUserOutputVariableName(5, "ohmic_heating");
  SetUserOutputVariableName(6, "viscous_heating");
  SetUserOutputVariableName(7, "conductive_heating");

  AllocateRealUserMeshBlockDataField(3);
  ruser_meshblock_data[0].NewAthenaArray(ncells3, ncells2, ncells1); // force_x
  ruser_meshblock_data[1].NewAthenaArray(ncells3, ncells2, ncells1); // force_y
  ruser_meshblock_data[2].NewAthenaArray(ncells3, ncells2, ncells1); // force_z

  return;
}
//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//  \brief
//========================================================================================

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real rho0  = pin->GetReal("problem", "rho0");
  Real pgas0 = pin->GetReal("problem", "pgas0");

  // ---- Isobaric density perturbation (deterministic Fourier modes) ----
  // Amplitude A: peak delta_rho / rho0.
  Real delta_rho_amp = pin->GetOrAddReal("problem", "delta_rho_amp", 0.0);

  // Box dimensions
  Real Lx = pin->GetReal("mesh","x1max") - pin->GetReal("mesh","x1min");
  Real Ly = pin->GetReal("mesh","x2max") - pin->GetReal("mesh","x2min");
  Real Lz = pin->GetReal("mesh","x3max") - pin->GetReal("mesh","x3min");

  // 8 hard-coded modes: { kx, ky, kz, phase }
  // Wavenumbers in units of 2*pi/L; phases staggered by pi/4.
  static const int n_pert_modes = 8;
  static const Real pert_modes[8][4] = {
    {1, 0, 0,  0.0          },   // mode 1
    {0, 1, 0,  M_PI/4.0     },   // mode 2
    {0, 0, 1,  M_PI/2.0     },   // mode 3
    {1, 1, 0,  3.0*M_PI/4.0 },   // mode 4
    {1, 0, 1,  M_PI         },   // mode 5
    {0, 1, 1,  5.0*M_PI/4.0 },   // mode 6
    {2, 0, 0,  3.0*M_PI/2.0 },   // mode 7
    {0, 0, 2,  7.0*M_PI/4.0 }    // mode 8
  };
  // ------------------------------------------------------------------

  // ---- Conduction-test initial conditions, selected by <problem>/ic_mode ----------------
  // "turb" (the default) leaves everything below bit-for-bit identical to the production
  // setup.  The two "cond_*" modes are static, field-free states with an analytically known
  // H_cond, used by tests T3-T5; they are inert unless explicitly requested.  Both expect
  // cooling off (<cooling>/start_cooling_time = 1e30, since SourceFunctions is gated on
  // `time > start_cooling_time`), driving off (<problem>/dt_drive larger than tlim, which
  // makes FewModeTurbulenceDriver::Drive a no-op at its first `if`), eta_ohm = nu_iso = 0
  // and beta = -1 (=> B_mean_field = 0 through the (beta <= 0) branch just below).
  const bool ic_turb      = (ic_mode == "turb");
  const bool ic_cond_sine = (ic_mode == "cond_sine");
  Real ic_T0 = pin->GetOrAddReal("problem", "ic_T0", 1.0);   // background T = P/rho
  Real ic_dT = pin->GetOrAddReal("problem", "ic_dT", 0.0);   // temperature-wave amplitude
  Real ic_a  = pin->GetOrAddReal("problem", "ic_a",  0.0);   // density-wave amplitude
  int  ic_n  = pin->GetOrAddInteger("problem", "ic_n", 1);   // mode number along x
  const Real kwave = 2.0*M_PI*static_cast<Real>(ic_n)/Lx;    // k = 2 pi n / Lx

  Real theta_B = pin->GetReal("problem","theta_B");
  Real phi_B = pin->GetReal("problem","phi_B");
  Real beta = pin->GetReal("problem","beta");
  Real B_mean_field = (beta <= 0) ? 0.0 : std::sqrt(2*pgas0/beta);
  Real gamma = peos->GetGamma();
  Real gm1 = gamma - 1.0;

  AthenaArray<Real> &force1 = ruser_meshblock_data[0];
  AthenaArray<Real> &force2 = ruser_meshblock_data[1];
  AthenaArray<Real> &force3 = ruser_meshblock_data[2];

  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        Real dens, pres;
        if (ic_turb) {
          // ---- Compute isobaric density perturbation ----
          Real delta = 0.0;
          if (delta_rho_amp > 0.0) {
            Real x = pcoord->x1v(i);
            Real y = pcoord->x2v(j);
            Real z = pcoord->x3v(k);
            for (int m = 0; m < n_pert_modes; m++) {
              Real arg = 2.0*M_PI*(pert_modes[m][0]*x/Lx
                                  + pert_modes[m][1]*y/Ly
                                  + pert_modes[m][2]*z/Lz) + pert_modes[m][3];
              delta += std::sin(arg);
            }
            delta *= delta_rho_amp / static_cast<Real>(n_pert_modes);
          }
          dens = rho0 * (1.0 + delta);
          // Isobaric condition: P = const, T = P/rho adjusts.
          pres = pgas0;
          // -----------------------------------------------
        } else if (ic_cond_sine) {
          // Manufactured TEMPERATURE sinusoid at uniform density:
          //   rho = rho0,  P = rho0 (T0 + dT sin(kx))  =>  T = T0 + dT sin(kx).
          // With uniform rho and kappa this makes H_cond exactly
          //   -kappa rho0 dT [2 - 2cos(k dx)]/dx^2 sin(k x_i)   (the DISCRETE Laplacian),
          // which is what tests T3/T5 check against.
          dens = rho0;
          pres = rho0*(ic_T0 + ic_dT*std::sin(kwave*pcoord->x1v(i)));
        } else {  // "cond_isoT"
          // Discriminating zero test: a density wave at UNIFORM temperature.
          //   rho = rho0 (1 + a sin(2 pi x/Lx)),  P = rho T0  =>  T = T0 everywhere.
          // grad T vanishes identically, so any nonzero H_cond means the routine
          // differentiated P or rho instead of P/rho.
          dens = rho0*(1.0 + ic_a*std::sin(2.0*M_PI*pcoord->x1v(i)/Lx));
          pres = dens*ic_T0;
        }
        phydro->u(IDN,k,j,i) = dens;

        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;

        force1(k,j,i) = 0.0;
        force2(k,j,i) = 0.0;
        force3(k,j,i) = 0.0;

        // Thermal energy = P/(gamma-1).
        if (NON_BAROTROPIC_EOS) {
          phydro->u(IEN,k,j,i) = pres/gm1;
        }
      }
    }
  }
  // Initialize interface B uniform diagonal
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie+1; i++) {
        pfield->b.x1f(k,j,i) = B_mean_field * sin(theta_B) * cos(phi_B);
      }
    }
  }
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je+1; j++) {
      for (int i=is; i<=ie; i++) {
        pfield->b.x2f(k,j,i) = B_mean_field * sin(theta_B) * sin(phi_B);
      }
    }
  }
  for (int k=ks; k<=ke+1; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        pfield->b.x3f(k,j,i) = B_mean_field * cos(theta_B);
      }
    }
  }

  // Initialize total energy
  if (NON_BAROTROPIC_EOS) {
    for (int k=ks; k<=ke; k++) {
      for (int j=js; j<=je; j++) {
        for (int i=is; i<=ie; i++) {
          phydro->u(IEN,k,j,i) +=
              0.5*(SQR(0.5*(pfield->b.x1f(k,j,i) + pfield->b.x1f(k,j,i+1))) +
                   SQR(0.5*(pfield->b.x2f(k,j,i) + pfield->b.x2f(k,j+1,i))) +
                   SQR(0.5*(pfield->b.x3f(k,j,i) + pfield->b.x3f(k+1,j,i))));
        }
      }
    }
  }
  if (Globals::my_rank==0 && !ic_turb) {
    std::cout << "==============================================" << std::endl;
    std::cout << "Conduction-test initial condition             " << std::endl;
    std::cout << "==============================================" << std::endl;
    std::cout << "  ic_mode : " << ic_mode << std::endl;
    if (ic_cond_sine) {
      std::cout << "  rho = " << rho0 << ",  P = rho0 (T0 + dT sin(kx))" << std::endl;
      std::cout << "  T0 = " << ic_T0 << ", dT = " << ic_dT
                << ", n = " << ic_n << ", k = 2 pi n/Lx = " << kwave << std::endl;
    } else {
      std::cout << "  rho = rho0 (1 + a sin(2 pi x/Lx)),  P = rho T0  (uniform T)"
                << std::endl;
      std::cout << "  T0 = " << ic_T0 << ", a = " << ic_a << std::endl;
    }
    std::cout << "  v = 0,  |B| = " << B_mean_field
              << " (beta = " << beta << ")" << std::endl;
    std::cout << std::endl;
  }
  if (Globals::my_rank==0) {
    if (delta_rho_amp > 0.0) {
      std::cout << "==============================================" << std::endl;
      std::cout << "Isobaric density perturbation                 " << std::endl;
      std::cout << "==============================================" << std::endl;
      std::cout << "  Amplitude A (peak drho/rho0) : " << delta_rho_amp  << std::endl;
      std::cout << "  Number of Fourier modes      : " << n_pert_modes   << std::endl;
      std::cout << "  RMS delta_rho/rho0           : "
                << delta_rho_amp/std::sqrt(2.0*n_pert_modes) << std::endl;
      std::cout << "  Pressure (isobaric)          : " << pgas0
                << " [code]" << std::endl;
      std::cout << std::endl;
    } else {
      std::cout << "Density perturbation OFF (delta_rho_amp = 0)" << std::endl;
    }
    std::cout << "done with ProblemGenerator" << std::endl;
  }
}


// User Defined Cooling Function
void SourceFunctions(MeshBlock *pmb, const Real time, const Real dt,
             const AthenaArray<Real> &prim,
             const AthenaArray<Real> &prim_scalar,
             const AthenaArray<Real> &bcc,
             AthenaArray<Real> &cons,
             AthenaArray<Real> &cons_scalar) {
  Real g = pmb->peos->GetGamma();

  if (time>start_cooling_time) {
    for (int k=pmb->ks; k<=pmb->ke; ++k) {
      for (int j=pmb->js; j<=pmb->je; ++j) {
        for (int i=pmb->is; i<=pmb->ie; ++i) {
          // Need to take density and temperature at time step n from cons, not
          // prim because we do not need intermediate step to calculate the cooling function
          Real rho = cons(IDN,k,j,i);
          Real temp = CellTemperature(k,j,i,pmb,cons,bcc);
          Real temp_new = temp;

          // Calculate new temperature using the Townsend Algorithm
          // The inputs should be given in cgs units
          Real temp_cgs = temp * unit_temp;
          Real rho_cgs  = rho  * unit_rho;
          Real dt_cgs   = dt   * unit_time;
          Real vol = pmb->pcoord->GetCellVolume(k,j,i);

          // Taper the uniform thermostat on the pre-update temperature: below
          // ~heat_tcut_frac*T0 only resistive/viscous dissipation heats the gas.
          Real dedt_local = dedt_heat_cgs * HeatingSwitch(temp);

          temp_new = cooler.townsend_cooling_heating(temp_cgs,rho_cgs,dt_cgs,dedt_local)/unit_temp;

          // if (Globals::my_rank == 0 && i == 4 && j == 4 && k == 4) {
          // std::cout << "CGS Values at (i, j, k) = (" << i << ", " << j << ", " << k << "):"
          //   << " Temperature (cgs): " << temp_cgs
          //   << " Density (cgs): " << rho_cgs
          //   << " Cooling Time (cgs): " << cooler.single_point_cooling_time_heating(temp_cgs,rho_cgs,dedt_heat_cgs)
          //   << " Volume: " << vol
          //   << " Heating rate (cgs): " << dedt_heat_cgs
          //   << " New Temperature: " << temp_new << std::endl;
          // }

          Real dE = (temp_new - temp) * (rho/(g-1.0));

          // Update energy based on change in temperature
          cons(IEN,k,j,i) += dE;

          // Store the change in energy/time in a user defined output variable
          pmb->user_out_var(3,k,j,i) = dE/dt;

        }
      }
    }
  }

  return;
}

Real cooling_timestep(MeshBlock *pmb) {
  // Skip the cell-by-cell computation when cfl_cool is set large enough
  // that it never contrains the timestep
  if (cfl_cool > 1.0e4) {
    return 1.0e10;
  }
  
  // No cooling timestep constraint before cooling is active
  if (pmb->pmy_mesh->time < start_cooling_time) {
    return 1.0e10;
  }

  Real min_dt = 1.0e10;
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real T = pmb->phydro->w(IPR,k,j,i)/pmb->phydro->w(IDN,k,j,i);
        Real rho = pmb->phydro->w(IDN,k,j,i);
        Real vol = pmb->pcoord->GetCellVolume(k,j,i);
        Real tcool = cooler.single_point_cooling_time_heating(T*unit_temp, rho*unit_rho,
                         dedt_heat_cgs * HeatingSwitch(T))/unit_time;

        if (tcool > 1e-10) {
          min_dt = std::fmin(min_dt, cfl_cool*tcool);
        } else {
          std::cout << "Bad Cell, Density: " << pmb->phydro->w(IDN,k,j,i)
                    <<       "  Pressure : " << pmb->phydro->w(IPR,k,j,i)
                    <<  "   Cooling Time : " << tcool
                    <<               "  z: " << pmb->pcoord->x3v(k)
                                             << std::endl;
        }
      }
    }
  }

  return min_dt;
}


//===========================================================================//
//                               User Work                                   //
//===========================================================================//
void Mesh::UserWorkInLoop() {
  // Uniform heating: dedt_heat_cgs is fixed at the value read from
  // <problem>/dedt_heat_cgs (no adaptive feedback); per cell it is modulated by
  // the tanh temperature taper HeatingSwitch() inside SourceFunctions.
  //
  // diag_selftest: reduce and report whatever UserWorkBeforeOutput accumulated at the last
  // dump.  THIS is the right place for the collective -- a Mesh-level hook that every rank
  // reaches exactly once per cycle (main.cpp:494) -- because UserWorkBeforeOutput is
  // per-MeshBlock and a rank with zero blocks would deadlock a collective gated there.
  // Costs one small Allreduce per cycle, and only when the switch is on.
  if (diag_selftest > 0) ConductionSelfTestReport(diag_selftest);

  // OU force carry-over, step 1/2.  Runs ONLY while an adaptive mesh is still below
  // max_level, i.e. during the (two) coarse cycles a refining restart takes before the AMR
  // step; this hook is called before Mesh::LoadBalancingAndAdaptiveMeshRefinement in the
  // main loop, so the coefficients always describe the last coarse state.  Collective,
  // reached by every rank exactly once per cycle.
  if (fc_enabled && adaptive && !uref_closed && current_level < max_level) {
    ForceCarryProject(this);
  }
  return;
}

//! \brief Reports the self-test for a dump that had no following cycle -- in particular the
//! t = 0 dump of an nlim = 0 run, where UserWorkInLoop never executes.  main.cpp:546 calls
//! this on every rank, so the collective inside is matched.
void Mesh::UserWorkAfterLoop(ParameterInput * /*pin*/) {
  if (diag_selftest > 0) ConductionSelfTestReport(diag_selftest);

  // A job that ends between the AMR step and the start of the next cycle -- e.g. a short
  // "refine-only" job stopped by <time>/nlim two cycles after the restart -- never reaches
  // UserWorkBeforeLoop again.  main.cpp calls this hook BEFORE the final MakeOutputs, so
  // closing out here guarantees the final .rst carries the restored OU force, not zeros.
  if (adaptive && !uref_closed && uref_nb0 >= 0 && nbtotal != uref_nb0) {
    UniformRefineCloseout(this, current_level - root_level);
    if (current_level >= max_level) uref_closed = true;
  }
  return;
}

void Mesh::UserWorkBeforeLoop() {
  // One-off report of the uniform refinement and OU force carry-over, step 2/2.  The block
  // count is global, so every rank takes the same branch.  Must run BEFORE Drive(), which
  // would otherwise see all-zero force arrays on the freshly created blocks.
  if (adaptive && !uref_closed) {
    if (uref_nb0 < 0) uref_nb0 = nbtotal;
    if (nbtotal != uref_nb0) UniformRefineCloseout(this, current_level - root_level);
    if (current_level >= max_level) uref_closed = true;   // refined now, or already was
  }

  Turbulence_Driver.Drive(this);
  return;
}

//========================================================================================
//! \fn static void ComputeDissipation(MeshBlock *pmb, AthenaArray<Real> &qohm,
//!                                    AthenaArray<Real> &qvis, AthenaArray<Real> *jmag)
//! \brief Cell-centred explicit dissipation rates (CODE units) on the ACTIVE zone.
//!
//!   qohm(k,j,i) = eta_ohm * |J|^2                (0 everywhere if MHD is off)
//!   qvis(k,j,i) = 2 rho nu sigma_ij sigma_ij     (traceless strain rate)
//!   jmag(k,j,i) = |J| = |curl B|                 (optional: pass nullptr to skip)
//!
//! Single source of truth for BOTH consumers: the hdf5 fields written by
//! UserWorkBeforeOutput (user_out_var 4/5/6) and the .hst dissipation fractions
//! (hst_dissipation), so the history time series and the snapshot fields can never drift
//! apart numerically.  All three output arrays must be pre-allocated by the caller with
//! shape (ncells3, ncells2, ncells1); only the active zone is written.
//!
//! WHY IN-SITU: post-processing only sees the cell-centred field Bcc (a face-average)
//! and must central-difference it over a 2-cell stencil, which smooths and hence
//! *underestimates* J across current sheets that are only 1-2 cells thick.  Here J is
//! built on cell EDGES directly from the staggered face fields b.x{1,2,3}f using the
//! same compact 1-cell curl Athena++ uses internally (FieldDiffusion::CalcCurrent):
//!     J1 (x-edge, i,   j-1/2, k-1/2) = dBz/dy - dBy/dz
//!     J2 (y-edge, i-1/2, j,   k-1/2) = dBx/dz - dBz/dx
//!     J3 (z-edge, i-1/2, j-1/2, k  ) = dBy/dx - dBx/dy
//! The squared edge currents are then averaged to the cell centre (4 parallel edges
//! per component), so the cell-volume-weighted sum of |J|^2 reproduces the edge-summed
//! Ohmic dissipation -> eta_ohm*|J|^2 matches the energy the code actually deposits.
//!
//! GHOST CELLS: every differential reaches one cell beyond the active zone.  At output
//! time (hdf5 and hst alike, both issued from Outputs::MakeOutputs at the end of a cycle)
//! the boundary exchange has already filled the face fields and primitives in the ghost
//! zones, so meshblock interiors AND the seams between meshblocks use valid neighbour
//! data with no extra communication (NGHOST=2 is more than enough).
//!
//! Assumes a uniform Cartesian grid (dx,dy,dz constant), consistent with field_deriver.jl.
//========================================================================================
static void ComputeDissipation(MeshBlock *pmb, AthenaArray<Real> &qohm,
                               AthenaArray<Real> &qvis, AthenaArray<Real> *jmag) {
  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;

  AbortIfLevelBoundary(pmb, "ComputeDissipation");

  // ---- Uniform grid spacing (code units) ----
  const Real dx = pmb->pcoord->dx1f(is);
  const Real dy = pmb->pcoord->dx2f(js);
  const Real dz = pmb->pcoord->dx3f(ks);

  // ===================================================================
  // Current density |J| and Ohmic heating eta_ohm*|J|^2
  // ===================================================================
  if (MAGNETIC_FIELDS_ENABLED) {
    AthenaArray<Real> &b1 = pmb->pfield->b.x1f;   // Bx on x-faces
    AthenaArray<Real> &b2 = pmb->pfield->b.x2f;   // By on y-faces
    AthenaArray<Real> &b3 = pmb->pfield->b.x3f;   // Bz on z-faces

    // Edge-centred current components; sized to span the active edges plus the
    // upper (+1) interfaces consumed by the edge->centre averaging below.
    AthenaArray<Real> J1, J2, J3;
    J1.NewAthenaArray(pmb->ncells3+1, pmb->ncells2+1, pmb->ncells1+1);
    J2.NewAthenaArray(pmb->ncells3+1, pmb->ncells2+1, pmb->ncells1+1);
    J3.NewAthenaArray(pmb->ncells3+1, pmb->ncells2+1, pmb->ncells1+1);

    // J1 on x-edges (i, j-1/2, k-1/2) = dBz/dy - dBy/dz
    for (int k=ks; k<=ke+1; ++k)
      for (int j=js; j<=je+1; ++j)
        for (int i=is; i<=ie; ++i)
          J1(k,j,i) = (b3(k,j,i) - b3(k,j-1,i))/dy
                    - (b2(k,j,i) - b2(k-1,j,i))/dz;

    // J2 on y-edges (i-1/2, j, k-1/2) = dBx/dz - dBz/dx
    for (int k=ks; k<=ke+1; ++k)
      for (int j=js; j<=je; ++j)
        for (int i=is; i<=ie+1; ++i)
          J2(k,j,i) = (b1(k,j,i) - b1(k-1,j,i))/dz
                    - (b3(k,j,i) - b3(k,j,i-1))/dx;

    // J3 on z-edges (i-1/2, j-1/2, k) = dBy/dx - dBx/dy
    for (int k=ks; k<=ke; ++k)
      for (int j=js; j<=je+1; ++j)
        for (int i=is; i<=ie+1; ++i)
          J3(k,j,i) = (b2(k,j,i) - b2(k,j,i-1))/dx
                    - (b1(k,j,i) - b1(k,j-1,i))/dy;

    // Average J^2 over the 4 parallel edges of each component to the cell centre.
    for (int k=ks; k<=ke; ++k) {
      for (int j=js; j<=je; ++j) {
        for (int i=is; i<=ie; ++i) {
          Real jx2 = 0.25*(SQR(J1(k,  j,  i)) + SQR(J1(k,  j+1,i))
                         + SQR(J1(k+1,j,  i)) + SQR(J1(k+1,j+1,i)));
          Real jy2 = 0.25*(SQR(J2(k,  j,i  )) + SQR(J2(k,  j,i+1))
                         + SQR(J2(k+1,j,i  )) + SQR(J2(k+1,j,i+1)));
          Real jz2 = 0.25*(SQR(J3(k,j,  i  )) + SQR(J3(k,j,  i+1))
                         + SQR(J3(k,j+1,i  )) + SQR(J3(k,j+1,i+1)));
          Real j2  = jx2 + jy2 + jz2;                  // cell-centred |J|^2 (code units)
          qohm(k,j,i) = eta_ohm_code * j2;             // eta_ohm * |J|^2
          if (jmag != nullptr) (*jmag)(k,j,i) = std::sqrt(j2);
        }
      }
    }

    J1.DeleteAthenaArray();
    J2.DeleteAthenaArray();
    J3.DeleteAthenaArray();
  } else {
    for (int k=ks; k<=ke; ++k)
      for (int j=js; j<=je; ++j)
        for (int i=is; i<=ie; ++i) {
          qohm(k,j,i) = 0.0;
          if (jmag != nullptr) (*jmag)(k,j,i) = 0.0;
        }
  }

  // ===================================================================
  // Viscous heating  Phi = 2 rho nu sigma_ij sigma_ij  (deviatoric / shear-only
  //     strain rate; matches Athena++'s isotropic viscosity, which has zero bulk
  //     viscosity, so sigma_ij = S_ij - (1/3) delta_ij div v).
  //
  //     FIDELITY TO THE OPERATOR THE CODE APPLIES: the strain rate is built on cell
  //     FACES with the SAME stencils as HydroDiffusion::ViscousFluxIso, i.e. the
  //     derivative NORMAL to each face is a COMPACT 1-cell difference while the
  //     transverse derivative is the face-averaged 2-cell form (the nine FaceX/Y/Zd*
  //     routines, here in their uniform-Cartesian limit h->1).  This avoids the
  //     Nyquist-null smoothing of a pure 2-cell central difference across a 1-2 cell
  //     shear layer -- the same defect the compact edge curl fixes for J -- so a thin
  //     velocity reversal no longer returns near-zero strain.  Squared strain
  //     components are averaged from the faces to the cell centre (energy-style
  //     interpolation, as for |J|^2).  The trace uses Athena's own cell-centred
  //     divergence (a 2-cell central difference of face-averaged velocities), so the
  //     -1/3 div v removal matches the code exactly.  Assumes a 3D uniform grid.
  // ===================================================================
  AthenaArray<Real> &w = pmb->phydro->w;
  const Real inv2dx = 0.5/dx, inv2dy = 0.5/dy, inv2dz = 0.5/dz;

  // Cell-centred velocity divergence (Athena's DivVelocity on a uniform Cartesian
  // grid). Filled on a one-cell halo: the diagonal face strains at i,j,k +/- 1/2
  // need div in the immediate neighbour cells.
  AthenaArray<Real> divv;
  divv.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  for (int k=ks-1; k<=ke+1; ++k)
    for (int j=js-1; j<=je+1; ++j)
      for (int i=is-1; i<=ie+1; ++i)
        divv(k,j,i) = (w(IVX,k,j,i+1) - w(IVX,k,j,i-1))*inv2dx
                    + (w(IVY,k,j+1,i) - w(IVY,k,j-1,i))*inv2dy
                    + (w(IVZ,k+1,j,i) - w(IVZ,k-1,j,i))*inv2dz;

  // Face-centred velocity-gradient combinations == viscosity.cpp's FaceX/Y/Zd*
  // specialised to Cartesian geometry. Index (k,j,i) puts the *-x face at i-1/2, the
  // *-y face at j-1/2, the *-z face at k-1/2. Diagonals are 2*(compact normal deriv);
  // off-diagonals are (compact normal deriv) + (face-averaged 2-cell transverse deriv).
  const Real inv4dx = 0.25/dx, inv4dy = 0.25/dy, inv4dz = 0.25/dz;
  auto FXdx = [&](int k,int j,int i){ return 2.0*(w(IVX,k,j,i)-w(IVX,k,j,i-1))/dx; };
  auto FYdy = [&](int k,int j,int i){ return 2.0*(w(IVY,k,j,i)-w(IVY,k,j-1,i))/dy; };
  auto FZdz = [&](int k,int j,int i){ return 2.0*(w(IVZ,k,j,i)-w(IVZ,k-1,j,i))/dz; };
  auto FXdy = [&](int k,int j,int i){ return (w(IVY,k,j,i)-w(IVY,k,j,i-1))/dx
      + ((w(IVX,k,j+1,i)+w(IVX,k,j+1,i-1)) - (w(IVX,k,j-1,i)+w(IVX,k,j-1,i-1)))*inv4dy; };
  auto FXdz = [&](int k,int j,int i){ return (w(IVZ,k,j,i)-w(IVZ,k,j,i-1))/dx
      + ((w(IVX,k+1,j,i)+w(IVX,k+1,j,i-1)) - (w(IVX,k-1,j,i)+w(IVX,k-1,j,i-1)))*inv4dz; };
  auto FYdx = [&](int k,int j,int i){ return (w(IVX,k,j,i)-w(IVX,k,j-1,i))/dy
      + ((w(IVY,k,j,i+1)+w(IVY,k,j-1,i+1)) - (w(IVY,k,j,i-1)+w(IVY,k,j-1,i-1)))*inv4dx; };
  auto FYdz = [&](int k,int j,int i){ return (w(IVZ,k,j,i)-w(IVZ,k,j-1,i))/dy
      + ((w(IVY,k+1,j,i)+w(IVY,k+1,j-1,i)) - (w(IVY,k-1,j,i)+w(IVY,k-1,j-1,i)))*inv4dz; };
  auto FZdx = [&](int k,int j,int i){ return (w(IVX,k,j,i)-w(IVX,k-1,j,i))/dz
      + ((w(IVZ,k,j,i+1)+w(IVZ,k-1,j,i+1)) - (w(IVZ,k,j,i-1)+w(IVZ,k-1,j,i-1)))*inv4dx; };
  auto FZdy = [&](int k,int j,int i){ return (w(IVY,k,j,i)-w(IVY,k-1,j,i))/dz
      + ((w(IVZ,k,j+1,i)+w(IVZ,k-1,j+1,i)) - (w(IVZ,k,j-1,i)+w(IVZ,k-1,j-1,i)))*inv4dy; };

  const Real third = 1.0/3.0;
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        // Diagonal deviatoric strain on the two opposing faces:
        //   sigma_aa = 0.5*FaceAda - (1/3)*<div v>_face
        Real sxx_m = 0.5*FXdx(k,j,i)   - third*0.5*(divv(k,j,i)   + divv(k,j,i-1));
        Real sxx_p = 0.5*FXdx(k,j,i+1) - third*0.5*(divv(k,j,i+1) + divv(k,j,i));
        Real syy_m = 0.5*FYdy(k,j,i)   - third*0.5*(divv(k,j,i)   + divv(k,j-1,i));
        Real syy_p = 0.5*FYdy(k,j+1,i) - third*0.5*(divv(k,j+1,i) + divv(k,j,i));
        Real szz_m = 0.5*FZdz(k,j,i)   - third*0.5*(divv(k,j,i)   + divv(k-1,j,i));
        Real szz_p = 0.5*FZdz(k+1,j,i) - third*0.5*(divv(k+1,j,i) + divv(k,j,i));

        // Off-diagonal strain sigma_ab = 0.5*(dv_a/db + dv_b/da), formed on BOTH face
        // families where Athena evaluates it (sigma_xy at x- and y-faces, etc.).
        Real sxy_x1m = 0.5*FXdy(k,j,i),   sxy_x1p = 0.5*FXdy(k,j,i+1);
        Real sxy_x2m = 0.5*FYdx(k,j,i),   sxy_x2p = 0.5*FYdx(k,j+1,i);
        Real sxz_x1m = 0.5*FXdz(k,j,i),   sxz_x1p = 0.5*FXdz(k,j,i+1);
        Real sxz_x3m = 0.5*FZdx(k,j,i),   sxz_x3p = 0.5*FZdx(k+1,j,i);
        Real syz_x2m = 0.5*FYdz(k,j,i),   syz_x2p = 0.5*FYdz(k,j+1,i);
        Real syz_x3m = 0.5*FZdy(k,j,i),   syz_x3p = 0.5*FZdy(k+1,j,i);

        // Average squared strain components to the cell centre.
        Real sxx2 = 0.5*(SQR(sxx_m) + SQR(sxx_p));
        Real syy2 = 0.5*(SQR(syy_m) + SQR(syy_p));
        Real szz2 = 0.5*(SQR(szz_m) + SQR(szz_p));
        Real sxy2 = 0.25*(SQR(sxy_x1m)+SQR(sxy_x1p)+SQR(sxy_x2m)+SQR(sxy_x2p));
        Real sxz2 = 0.25*(SQR(sxz_x1m)+SQR(sxz_x1p)+SQR(sxz_x3m)+SQR(sxz_x3p));
        Real syz2 = 0.25*(SQR(syz_x2m)+SQR(syz_x2p)+SQR(syz_x3m)+SQR(syz_x3p));

        // sigma_ij sigma_ij (off-diagonals counted twice) and Phi = 2 rho nu sigma:sigma
        Real SS = sxx2 + syy2 + szz2 + 2.0*(sxy2 + sxz2 + syz2);
        qvis(k,j,i) = 2.0*nu_iso_code*w(IDN,k,j,i)*SS;
      }
    }
  }
  divv.DeleteAthenaArray();

  return;
}

//========================================================================================
//! \fn static void ConductionFaceFlux(MeshBlock *pmb, const AthenaArray<Real> &prim,
//!                                    AthenaArray<Real> *flx)
//! \brief Conductive energy flux on cell FACES, byte-for-byte the operator Athena++ applies.
//!
//! This is a transcription of HydroDiffusion::ThermalFluxIso
//! (src/hydro/hydro_diffusion/conduction.cpp:25-106) restricted to the faces the energy
//! update actually consumes.  The three source lines being mirrored are, verbatim:
//!
//!   conduction.cpp:49   kappaf = 0.5*(kappa(DiffProcess::iso,k,j,i)
//!                                   + kappa(DiffProcess::iso,k,j,i-1));
//!   conduction.cpp:50   denf = 0.5*(p(IDN,k,j,i) + p(IDN,k,j,i-1));
//!   conduction.cpp:51-2 dTdx = (p(IPR,k,j,i)/p(IDN,k,j,i) - p(IPR,k,j,i-1)/
//!                               p(IDN,k,j,i-1))/pco_->dx1v(i-1);
//!   conduction.cpp:53   x1flux(k,j,i) -= kappaf*denf*dTdx;
//!
//! and the y/z analogues at conduction.cpp:72-76 and 96-100, whose gradients carry the
//! metric scale factors
//!   dTdy = (...)/pco_->h2v(i)/pco_->dx2v(j-1)
//!   dTdz = (...)/pco_->dx3v(k-1)/pco_->h31v(i)/pco_->h32v(j)
//! (all unity in Cartesian geometry, kept here so the diagnostic is the code's operator on
//! any supported grid).  The ORDER of the arithmetic is preserved exactly -- including the
//! successive divisions rather than a pre-multiplied inverse, and the `-=` accumulation from
//! a zeroed array rather than a negated assignment -- because the diag_selftest=1 identity
//! check is required to come out at ZERO difference, not at round-off.
//!
//! GRID SPACING: pco_->dx1v(i-1) is Athena's cell-CENTRE separation.  Note that on a
//! Cartesian block with x1rat == 1 it is set to dx1f(i), not to x1v(i+1)-x1v(i)
//! (cartesian.cpp:31-38); the two agree on a uniform mesh, and using the array verbatim is
//! correct in either case.  dx1f/dx2f/dx3f (the FACE separations) belong to the areas and
//! volumes, and are used only in ConductionDivergence.
//!
//! The caller must have ZEROED flx[] (NewAthenaArray does this) and sized it like Athena's
//! own cndflx: (nc3, nc2, nc1+1), (nc3, nc2+1, nc1), (nc3+1, nc2, nc1).
//!
//! Only the faces bounding the ACTIVE zone are filled -- x1 over is..ie+1, x2 over js..je+1,
//! x3 over ks..ke+1 -- because those are the only ones AddFluxDivergence reads.  Athena's
//! ThermalFluxIso additionally fills a one-cell transverse halo of faces (conduction.cpp:36-44
//! etc., needed by the fourth-order/CT machinery); those faces never enter the energy update
//! and are deliberately not reproduced here.
static void ConductionFaceFlux(MeshBlock *pmb, const AthenaArray<Real> &prim,
                               AthenaArray<Real> *flx) {
  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;
  const bool f2 = pmb->pmy_mesh->f2;
  const bool f3 = pmb->pmy_mesh->f3;

  Coordinates *pco = pmb->pcoord;
  HydroDiffusion &hdif = pmb->phydro->hdif;
  AthenaArray<Real> &kap = hdif.kappa;   // read-only here (IsAllocated() is non-const)

  // Coefficient source: the per-cell array the integrator itself built, whenever Athena
  // would have built it.  SetDiffusivity fills it over is-NGHOST..ie+NGHOST (and likewise
  // in y and z for a 3D block) -- hydro_diffusion.cpp:214-221 -- so every cell this
  // one-sided stencil touches is covered, including the ghost layer at a block seam.  The
  // scalar is only a defensive fallback: kappa_iso > 0 always implies the array exists
  // (hydro_diffusion.cpp:69-75).
  const bool use_kappa_array = (hdif.hydro_diffusion_defined && hdif.kappa_iso > 0.0
                                && kap.IsAllocated());
  const Real kappa_scalar = hdif.kappa_iso;

  AthenaArray<Real> &x1flux = flx[X1DIR];
  Real kappaf, denf, dTdx, dTdy, dTdz;

  // i-direction
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie+1; ++i) {
        kappaf = use_kappa_array
               ? 0.5*(kap(HydroDiffusion::DiffProcess::iso,k,j,i)
                    + kap(HydroDiffusion::DiffProcess::iso,k,j,i-1))
               : 0.5*(kappa_scalar + kappa_scalar);
        denf = 0.5*(prim(IDN,k,j,i) + prim(IDN,k,j,i-1));
        dTdx = (prim(IPR,k,j,i)/prim(IDN,k,j,i) - prim(IPR,k,j,i-1)/
                prim(IDN,k,j,i-1))/pco->dx1v(i-1);
        x1flux(k,j,i) -= kappaf*denf*dTdx;
      }
    }
  }

  // j-direction
  if (f2) { // 2D or 3D
    AthenaArray<Real> &x2flux = flx[X2DIR];
    for (int k=ks; k<=ke; ++k) {
      for (int j=js; j<=je+1; ++j) {
        for (int i=is; i<=ie; ++i) {
          kappaf = use_kappa_array
                 ? 0.5*(kap(HydroDiffusion::DiffProcess::iso,k,j,i)
                      + kap(HydroDiffusion::DiffProcess::iso,k,j-1,i))
                 : 0.5*(kappa_scalar + kappa_scalar);
          denf = 0.5*(prim(IDN,k,j,i) + prim(IDN,k,j-1,i));
          dTdy = (prim(IPR,k,j,i)/prim(IDN,k,j,i) - prim(IPR,k,j-1,i)/
                  prim(IDN,k,j-1,i))/pco->h2v(i)/pco->dx2v(j-1);
          x2flux(k,j,i) -= kappaf*denf*dTdy;
        }
      }
    }
  } // zero flux for 1D

  // k-direction
  if (f3) { // 3D
    AthenaArray<Real> &x3flux = flx[X3DIR];
    for (int k=ks; k<=ke+1; ++k) {
      for (int j=js; j<=je; ++j) {
        for (int i=is; i<=ie; ++i) {
          kappaf = use_kappa_array
                 ? 0.5*(kap(HydroDiffusion::DiffProcess::iso,k,j,i)
                      + kap(HydroDiffusion::DiffProcess::iso,k-1,j,i))
                 : 0.5*(kappa_scalar + kappa_scalar);
          denf = 0.5*(prim(IDN,k,j,i) + prim(IDN,k-1,j,i));
          dTdz = (prim(IPR,k,j,i)/prim(IDN,k,j,i) - prim(IPR,k-1,j,i)/
                  prim(IDN,k-1,j,i))/pco->dx3v(k-1)/pco->h31v(i)/pco->h32v(j);
          x3flux(k,j,i) -= kappaf*denf*dTdz;
        }
      }
    }
  } // zero flux for 1D/2D

  return;
}

//========================================================================================
//! \fn static void ConductionDivergence(MeshBlock *pmb, AthenaArray<Real> *flx,
//!                                      AthenaArray<Real> &qcond)
//! \brief Cell-centred -div F from face fluxes, byte-for-byte Hydro::AddFluxDivergence.
//!
//! Transcribed from src/hydro/add_flux_divergence.cpp:50-94, which forms
//!
//!   dflx(i)  = (x1area(i+1)*x1flux(i+1) - x1area(i)*x1flux(i))                    [:57]
//!   dflx(i) += (x2area_p1(i)*x2flux(j+1) - x2area(i)*x2flux(j))                   [:68]
//!   dflx(i) += (x3area_p1(i)*x3flux(k+1) - x3area(i)*x3flux(k))                   [:80]
//!   u_out(n,k,j,i) -= wght*dflx(n,i)/vol(i)                                       [:90]
//!
//! so the RATE the integrator adds to the energy density -- with the time weight wght*dt
//! stripped -- is exactly -dflx(i)/vol(i).  The areas and the volume come from the same
//! coordinate routines the integrator calls (Face1Area/Face2Area/Face3Area/CellVolume,
//! coordinates.cpp:436-468 and :521-529), evaluated at the same indices and in the same
//! j-loop position, so a stretched or otherwise non-uniform Cartesian grid is handled
//! automatically.  The 2D/1D guards are Athena's own `block_size.nx2 > 1` / `nx3 > 1`.
static void ConductionDivergence(MeshBlock *pmb, AthenaArray<Real> *flx,
                                 AthenaArray<Real> &qcond) {
  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;

  AthenaArray<Real> &x1flux = flx[X1DIR];
  AthenaArray<Real> &x2flux = flx[X2DIR];
  AthenaArray<Real> &x3flux = flx[X3DIR];

  AthenaArray<Real> x1area, x2area, x2area_p1, x3area, x3area_p1, vol, dflx;
  x1area.NewAthenaArray(pmb->ncells1+1);
  x2area.NewAthenaArray(pmb->ncells1);
  x2area_p1.NewAthenaArray(pmb->ncells1);
  x3area.NewAthenaArray(pmb->ncells1);
  x3area_p1.NewAthenaArray(pmb->ncells1);
  vol.NewAthenaArray(pmb->ncells1);
  dflx.NewAthenaArray(pmb->ncells1);

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      // calculate x1-flux divergence
      pmb->pcoord->Face1Area(k, j, is, ie+1, x1area);
      for (int i=is; i<=ie; ++i) {
        dflx(i) = (x1area(i+1)*x1flux(k,j,i+1) - x1area(i)*x1flux(k,j,i));
      }

      // calculate x2-flux divergence
      if (pmb->block_size.nx2 > 1) {
        pmb->pcoord->Face2Area(k, j  , is, ie, x2area   );
        pmb->pcoord->Face2Area(k, j+1, is, ie, x2area_p1);
        for (int i=is; i<=ie; ++i) {
          dflx(i) += (x2area_p1(i)*x2flux(k,j+1,i) - x2area(i)*x2flux(k,j,i));
        }
      }

      // calculate x3-flux divergence
      if (pmb->block_size.nx3 > 1) {
        pmb->pcoord->Face3Area(k  , j, is, ie, x3area   );
        pmb->pcoord->Face3Area(k+1, j, is, ie, x3area_p1);
        for (int i=is; i<=ie; ++i) {
          dflx(i) += (x3area_p1(i)*x3flux(k+1,j,i) - x3area(i)*x3flux(k,j,i));
        }
      }

      // H_cond = -div F.  AddFluxDivergence writes u -= wght*dflx/vol, i.e. the energy
      // density gains -dflx/vol per unit (weighted) time; that rate IS the diagnostic.
      pmb->pcoord->CellVolume(k, j, is, ie, vol);
      for (int i=is; i<=ie; ++i) {
        qcond(k,j,i) = -dflx(i)/vol(i);
      }
    }
  }

  x1area.DeleteAthenaArray();
  x2area.DeleteAthenaArray();
  x2area_p1.DeleteAthenaArray();
  x3area.DeleteAthenaArray();
  x3area_p1.DeleteAthenaArray();
  vol.DeleteAthenaArray();
  dflx.DeleteAthenaArray();

  return;
}

//========================================================================================
//! \fn static void ComputeConductionHeating(MeshBlock *pmb, const AthenaArray<Real> &prim,
//!                                          AthenaArray<Real> &qcond,
//!                                          AthenaArray<Real> *flx_out)
//! \brief Cell-centred CONDUCTIVE HEATING rate (CODE units) on the ACTIVE zone.
//!
//!   qcond(k,j,i) = H_cond = -div F_cond,   F_cond = -kappa rho grad T,   T = P/rho
//!
//! i.e. Athena++'s ISOTROPIC conduction (`kappa` is `<problem>/kappa_iso`, a diffusivity, so
//! F carries the extra factor rho).  Units are energy density per unit time -- identical to
//! `ohmic_heating` and `viscous_heating`, so the Julia side converts all three with the same
//! units.pres_cgs/units.time_cgs.  Optionally returns the face fluxes through `flx_out`
//! (an array of three AthenaArrays sized like Athena's cndflx); pass nullptr to skip.
//!
//! WHY IN-SITU: the same argument as for eta J^2, but sharper.  Conduction is a SECOND
//! derivative, so a post-processed Laplacian built from the dumped cell-centred P and rho
//! would (a) use a different stencil from the one the code integrates, (b) lose the
//! face-averaged kappa and rho, and (c) -- fatally for the energy budget -- fail to
//! telescope, so the cold-phase integral would not be the heat that actually crossed the
//! filament surface.  Built here from the code's own face fluxes, the discrete Gauss
//! theorem holds EXACTLY: for any set of cells Omega,
//!
//!     sum_{c in Omega} H_cond,c V_c  =  - sum_{f in dOmega} (F_cond . n)_f A_f
//!
//! to round-off.  That is what makes int_cold H_cond dV a defensible term of
//!     Edot_cool,cold = Q_eta + Q_nu + Q_cond + Edot_inflow
//! rather than a plausible-looking number.
//!
//! STATE USED: the PRIMITIVES `prim` (T = prim(IPR)/prim(IDN)), taken as an argument so the
//! routine can also be driven with synthetic fields by the diag_selftest=2 unit tests.  The
//! integrator's own flux is built from primitives too (HydroDiffusion::CalcDiffusionFlux is
//! handed ph->w), NOT from the conserved-variable helper CellTemperature() -- using the
//! latter would introduce a different rounding path and break the identity.
//!
//! GHOST CELLS: exactly as in ComputeDissipation.  The stencil reaches ONE cell beyond the
//! active zone in each direction (NGHOST = 2 is more than enough; the static_assert below
//! pins the requirement).  At output time -- hdf5 and hst alike, both issued from
//! Outputs::MakeOutputs at the end of a cycle -- the boundary exchange has already filled the
//! primitives in the ghost zones, so MeshBlock interiors AND the seams between MeshBlocks use
//! valid neighbour data with no extra communication.  The conduction coefficient array is
//! likewise valid there: Mesh::Initialize calls SetDiffusivity before the first output
//! (mesh.cpp:1734-1737) and the task list refreshes it every stage.
//!
//! GEOMETRY: no uniform-grid assumption -- pcoord->dx1v/dx2v/dx3v, h2v/h31v/h32v and
//! Face*Area/CellVolume are used exactly where the two Athena routines use them.  A block
//! that touches a fine/coarse level boundary IS excluded (AbortIfLevelBoundary, called
//! below); a uniformly refined mesh has none and is fine.
//!
//! SIGN AND POST-PROCESSING: H_cond > 0 means conduction HEATS the cell.  Unlike eta J^2 and
//! Phi_visc it is SIGNED and sums to zero over the periodic box, because conduction moves
//! heat rather than making it.  Downstream averagers must therefore treat it linearly:
//! temperature-binned means must be arithmetic (a positive value at the cold peak and a
//! negative one in the sheath is the physical signature, and a log-space average or a log
//! colour scale would destroy it).
static void ComputeConductionHeating(MeshBlock *pmb, const AthenaArray<Real> &prim,
                                     AthenaArray<Real> &qcond,
                                     AthenaArray<Real> *flx_out) {
  static_assert(NGHOST >= 1,
                "ComputeConductionHeating differences one cell beyond the active zone");
  AbortIfLevelBoundary(pmb, "ComputeConductionHeating");

  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;

  HydroDiffusion &hdif = pmb->phydro->hdif;

  // Single source of truth for the coefficient: assert that the value HydroDiffusion parsed
  // out of <problem>/kappa_iso is the one this pgen reported, so the banner, the abort
  // conditions and the diagnostic can never describe different runs.
  if (hdif.kappa_iso != kappa_iso_input) {
    std::stringstream msg;
    msg << "### FATAL ERROR in resistive_TI.cpp ComputeConductionHeating" << std::endl
        << "HydroDiffusion::kappa_iso (" << hdif.kappa_iso
        << ") disagrees with <problem>/kappa_iso as read in InitUserMeshData ("
        << kappa_iso_input << ")." << std::endl
        << "The two cannot differ through parameter ordering, restart, or a command-line "
        << "override -- both call GetOrAddReal on the same key.  The one way to get here is "
        << "a BAROTROPIC build: HydroDiffusion reads kappa_iso only inside "
        << "'if (NON_BAROTROPIC_EOS)' (hydro_diffusion.cpp:66-68), so with an isothermal EOS "
        << "the member stays 0 while <problem>/kappa_iso is nonzero -- and conduction is not "
        << "applied at all.  Configure with an adiabatic EOS, or set kappa_iso = 0."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  // Conduction off: Athena++ applies no thermal flux at all (CalcDiffusionFlux gates on
  // kappa_iso > 0, hydro_diffusion.cpp:114-116) and cndflx is not even allocated, so the
  // honest diagnostic is an identically-zero field.
  if (hdif.kappa_iso <= 0.0) {
    for (int k=ks; k<=ke; ++k)
      for (int j=js; j<=je; ++j)
        for (int i=is; i<=ie; ++i)
          qcond(k,j,i) = 0.0;
    if (flx_out != nullptr) {
      flx_out[X1DIR].ZeroClear();
      flx_out[X2DIR].ZeroClear();
      flx_out[X3DIR].ZeroClear();
    }
    return;
  }

  // Scratch face fluxes, sized exactly like HydroDiffusion::cndflx
  // (hydro_diffusion.cpp:71-73).  NewAthenaArray zero-initialises, which is what the
  // `-=` accumulation in ConductionFaceFlux (and in Athena's ThermalFluxIso, which runs
  // after ClearFlux) starts from.
  AthenaArray<Real> local_flx[3];
  AthenaArray<Real> *flx;
  if (flx_out != nullptr) {
    flx = flx_out;
    flx[X1DIR].ZeroClear();
    flx[X2DIR].ZeroClear();
    flx[X3DIR].ZeroClear();
  } else {
    local_flx[X1DIR].NewAthenaArray(pmb->ncells3,   pmb->ncells2,   pmb->ncells1+1);
    local_flx[X2DIR].NewAthenaArray(pmb->ncells3,   pmb->ncells2+1, pmb->ncells1);
    local_flx[X3DIR].NewAthenaArray(pmb->ncells3+1, pmb->ncells2,   pmb->ncells1);
    flx = local_flx;
  }

  ConductionFaceFlux(pmb, prim, flx);
  ConductionDivergence(pmb, flx, qcond);

  if (flx_out == nullptr) {
    local_flx[X1DIR].DeleteAthenaArray();
    local_flx[X2DIR].DeleteAthenaArray();
    local_flx[X3DIR].DeleteAthenaArray();
  }

  return;
}

//========================================================================================
//                    diag_selftest -- runtime verification (opt-in)
//========================================================================================
//! Cross-MeshBlock, cross-rank accumulators for the self-tests.  ApplyUserWorkBeforeOutput
//! (mesh.cpp:1445-1448) walks the local blocks SERIALLY, so plain statics are safe.
//!
//! WHERE THE COLLECTIVE LIVES.  The MPI reduction is deliberately NOT done inside
//! UserWorkBeforeOutput.  That is a per-MeshBlock hook, so a collective there would have to be
//! gated on something like "this is my last local block" -- and a rank that owns ZERO blocks
//! would never reach it and the job would hang.  Athena++ only guarantees
//! nbtotal >= nranks (mesh.cpp:481), not one block per rank, and the automatic load balancer
//! can leave a rank empty.  The reduction therefore runs from Mesh::UserWorkInLoop and
//! Mesh::UserWorkAfterLoop, which are Mesh-level hooks every rank reaches exactly once
//! (main.cpp:494 and :546), so the collective is always matched.  Consequence: the report for
//! a dump appears at the START of the following cycle, and prints the cycle/time the data was
//! taken at (st_cycle/st_time), not the current ones.  The extra dump Athena writes after the
//! main loop (main.cpp:551) is never reported -- it duplicates the last in-loop dump.
static Real st_max_dflux = 0.0;   // max |F_diag - F_Athena|      over all active faces
static Real st_max_flux  = 0.0;   // max |F_Athena|               (normalisation)
static Real st_max_ddiv  = 0.0;   // max |H_diag - div(cndflx)|   over all active cells
static Real st_max_div   = 0.0;   // max |H_diag|                 (normalisation)
static Real st_max_dind  = 0.0;   // max |H_diag - H_independent| (see below)
static Real st2_sine_err = 0.0;   // max |H - H_disc|             synthetic sinusoid
static Real st2_sine_amp = 0.0;   // max |H_disc|
//! Predicted double-precision ROUND-OFF FLOOR of st2_sine_err/st2_sine_amp.  This has to be
//! resolution-aware, and a fixed 1e-12 would be wrong: the temperature the routine differences
//! is T_i = fl(fl(rho*(T0 + dT sin))/rho), which carries an absolute error ~eps*T0 that does
//! NOT shrink with dx, while the signal |H_disc| ~ kappa rho dT (2-2cos(k dx))/dx^2 does.  The
//! RELATIVE deviation therefore grows like eps*T0 / [dT (2-2cos(k dx))] ~ N^2, and a
//! resolution-blind gate reports FAIL on a perfectly correct routine at large N (measured:
//! 8.8e-14 at 64^3, 3.3e-13 at 128^3, 1.4e-12 at 256^3 -- all with an ABSOLUTE L_inf of
//! ~2.6e-16, i.e. pure round-off).  The gate below is max(1e-12, this floor).
static Real st2_sine_floor = 0.0;
static Real st2_iso_err  = 0.0;   // max |H|                      synthetic uniform-T
static Real st2_iso_scale = 0.0;  // kappa rho0 T0 / dx^2         (natural scale)
static long st2_sign_bad = 0;     // cells failing the sign check at temperature extrema
static long st2_sign_tot = 0;
//! Sample counts.  Without these a self-test that compared NOTHING (conduction off, so
//! cndflx is never allocated and the flux check returns at its first guard) would reduce to
//! all-zero maxima, the 0/0 guards would yield rel = 0, and the harness would cheerfully
//! print PASS having verified nothing at all.  Zero samples now prints SKIPPED.
static long st_n_faces = 0;       // active faces compared (mode 1)
static long st_n_cells = 0;       // active cells compared (mode 1)
static long st2_n_cells = 0;      // active cells evaluated (mode 2)
static int  st_cycle = -1;        // cycle/time the data was taken at
static Real st_time  = 0.0;

//! \brief Reduce the accumulators over MPI and report from rank 0; then reset them.
//!
//! Called every cycle once diag_selftest > 0, from Mesh-level hooks, so every rank always
//! participates.  Returns silently when nothing was accumulated since the last call.
static void ConductionSelfTestReport(int mode) {
  Real loc[10] = {st_max_dflux, st_max_flux, st_max_ddiv, st_max_div, st_max_dind,
                  st2_sine_err, st2_sine_amp, st2_iso_err, st2_iso_scale, st2_sine_floor};
  Real glb[10];
  long lcnt[5] = {st2_sign_bad, st2_sign_tot, st_n_faces, st_n_cells, st2_n_cells};
  long gcnt[5];
#ifdef MPI_PARALLEL
  MPI_Allreduce(loc, glb, 10, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(lcnt, gcnt, 5, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
#else
  for (int n=0; n<10; ++n) glb[n] = loc[n];
  for (int n=0; n<5; ++n) gcnt[n] = lcnt[n];
#endif

  const long nsamp = (mode == 1) ? (gcnt[2] + gcnt[3]) : gcnt[4];
  if (nsamp == 0 && st_cycle < 0) return;   // nothing has run since the last report

  if (Globals::my_rank == 0) {
    if (mode == 1) {
      if (nsamp == 0) {
        std::cout << "[cond-selftest 1] ncycle=" << st_cycle << " time=" << st_time
                  << "  SKIPPED: nothing to compare (conduction is off, so Athena allocates "
                  << "no cndflx and applies no thermal flux)." << std::endl;
      } else {
        Real rel_f = (glb[1] > 0.0) ? glb[0]/glb[1] : 0.0;
        Real rel_d = (glb[3] > 0.0) ? glb[2]/glb[3] : 0.0;
        Real rel_i = (glb[3] > 0.0) ? glb[4]/glb[3] : 0.0;
        std::cout << "[cond-selftest 1] ncycle=" << st_cycle
                  << " time=" << st_time
                  << "  (" << gcnt[2] << " faces, " << gcnt[3] << " cells)" << std::endl;
        std::cout << "    face flux : max|dF| = " << glb[0]
                  << "  max|F_Athena| = " << glb[1]
                  << "  rel = " << rel_f << std::endl;
        std::cout << "    divergence: max|dH| = " << glb[2]
                  << "  max|H| = " << glb[3]
                  << "  rel = " << rel_d << std::endl;
        std::cout << "    indep.div : max|dH| = " << glb[4]
                  << "  rel = " << rel_i << std::endl;
        std::cout << "    verdict   : "
                  << ((rel_f <= 1.0e-13 && rel_d <= 1.0e-13 && rel_i <= 1.0e-13)
                      ? "PASS" : "FAIL") << std::endl;
      }
    } else {
      if (nsamp == 0) {
        std::cout << "[cond-selftest 2] ncycle=" << st_cycle << " time=" << st_time
                  << "  SKIPPED: kappa_iso <= 0, H_cond is identically zero by construction."
                  << std::endl;
      } else {
        Real rel_s = (glb[6] > 0.0) ? glb[5]/glb[6] : 0.0;
        // Round-off floor of the RELATIVE deviation; see st2_sine_floor above.
        Real tol_s = std::fmax(1.0e-12, glb[9]);
        Real rel_i = (glb[8] > 0.0) ? glb[7]/glb[8] : 0.0;
        bool ok_s = (rel_s <= tol_s) && (glb[6] > 0.0);
        bool ok_i = (rel_i <= 1.0e-13) && (glb[8] > 0.0);
        bool ok_g = (gcnt[0] == 0 && gcnt[1] > 0);
        std::cout << "[cond-selftest 2] ncycle=" << st_cycle
                  << " time=" << st_time
                  << "  (" << gcnt[4] << " cells x 3 orientations)" << std::endl;
        std::cout << "    T3 sinusoid vs discrete Laplacian, x|y|z : L_inf = " << glb[5]
                  << "  |H_disc|max = " << glb[6] << "  rel = " << rel_s
                  << "  tol = " << tol_s
                  << "   " << (ok_s ? "PASS" : "FAIL") << std::endl;
        std::cout << "    T4 uniform-T (density wave)              : max|H| = " << glb[7]
                  << "  scale = " << glb[8] << "  rel = " << rel_i
                  << "   " << (ok_i ? "PASS" : "FAIL") << std::endl;
        std::cout << "    T4 sign at T extrema (on the T3 field)   : " << (gcnt[1]-gcnt[0])
                  << "/" << gcnt[1] << " cells correct   "
                  << (ok_g ? "PASS" : "FAIL")
                  << "   [implied by the T3 row; kept because the rubric asks for it]"
                  << std::endl;
      }
    }
  }

  st_max_dflux = 0.0; st_max_flux = 0.0; st_max_ddiv = 0.0; st_max_div = 0.0;
  st_max_dind = 0.0;
  st2_sine_err = 0.0; st2_sine_amp = 0.0; st2_iso_err = 0.0; st2_iso_scale = 0.0;
  st2_sine_floor = 0.0;
  st2_sign_bad = 0;   st2_sign_tot = 0;
  st_n_faces = 0;     st_n_cells = 0;  st2_n_cells = 0;
  st_cycle = -1;
}

//! \brief An INDEPENDENT cell-centred divergence of a face-flux triple.
//!
//! Deliberately NOT ConductionDivergence.  It computes the same quantity through a different
//! code path -- the scalar coordinate accessors GetFace1Area/GetFace2Area/GetFace3Area/
//! GetCellVolume (coordinates.cpp:472-482 and :535-537) instead of the vectorised
//! Face*Area/CellVolume routines, and one cell at a time instead of a strip -- so that
//! diag_selftest=1 actually TESTS the divergence half of the operator.  Without this the
//! check would be self-referential: both operands of the "divergence" comparison would flow
//! through the same ConductionDivergence, and any structural error in it (a flipped sign, a
//! swapped +/- transverse pair, a mismatched area) would cancel identically and the test
//! could not fail.
static void ConductionDivergenceIndependent(MeshBlock *pmb, AthenaArray<Real> *flx,
                                            AthenaArray<Real> &qcond) {
  Coordinates *pco = pmb->pcoord;
  const bool f2 = (pmb->block_size.nx2 > 1);
  const bool f3 = (pmb->block_size.nx3 > 1);
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real d = pco->GetFace1Area(k,j,i+1)*flx[X1DIR](k,j,i+1)
               - pco->GetFace1Area(k,j,i  )*flx[X1DIR](k,j,i  );
        if (f2) {
          d += pco->GetFace2Area(k,j+1,i)*flx[X2DIR](k,j+1,i)
             - pco->GetFace2Area(k,j  ,i)*flx[X2DIR](k,j  ,i);
        }
        if (f3) {
          d += pco->GetFace3Area(k+1,j,i)*flx[X3DIR](k+1,j,i)
             - pco->GetFace3Area(k  ,j,i)*flx[X3DIR](k  ,j,i);
        }
        qcond(k,j,i) = -d/pco->GetCellVolume(k,j,i);
      }
    }
  }
}

//! \brief diag_selftest = 1: the face-flux identity against Athena's OWN ThermalFluxIso.
//!
//! Runs the code's `hdif.ClearFlux(hdif.cndflx)` + `hdif.ThermalFluxIso(w, hdif.cndflx)` on
//! the current state and compares, face by face over every active face of this MeshBlock,
//! with the fluxes ConductionFaceFlux builds; then pushes ATHENA's cndflx through
//! ConductionDivergence and compares that with the diagnostic's own H_cond; and finally
//! compares H_cond against the INDEPENDENT divergence above, which is the part that can
//! actually catch a bug in the divergence assembly itself.
//!
//! OVERWRITING cndflx HERE IS HARMLESS: the task list recomputes it from scratch at every
//! stage of every cycle -- HydroDiffusion::CalcDiffusionFlux calls ClearFlux(cndflx) before
//! ThermalFluxIso (hydro_diffusion.cpp:114-115) -- so nothing downstream ever reads the value
//! left behind by this check.
static void ConductionSelfTestFluxIdentity(MeshBlock *pmb) {
  HydroDiffusion &hdif = pmb->phydro->hdif;
  st_cycle = pmb->pmy_mesh->ncycle;
  st_time  = pmb->pmy_mesh->time;
  if (!hdif.hydro_diffusion_defined || hdif.kappa_iso <= 0.0
      || !hdif.cndflx[X1DIR].IsAllocated()) {
    return;   // nothing for Athena to compute, hence nothing to compare (reported as SKIPPED)
  }

  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;
  AthenaArray<Real> &w = pmb->phydro->w;

  AthenaArray<Real> myflx[3], qdiag, qref, qind;
  myflx[X1DIR].NewAthenaArray(pmb->ncells3,   pmb->ncells2,   pmb->ncells1+1);
  myflx[X2DIR].NewAthenaArray(pmb->ncells3,   pmb->ncells2+1, pmb->ncells1);
  myflx[X3DIR].NewAthenaArray(pmb->ncells3+1, pmb->ncells2,   pmb->ncells1);
  qdiag.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  qref.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);
  qind.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);

  ComputeConductionHeating(pmb, w, qdiag, myflx);

  hdif.ClearFlux(hdif.cndflx);
  hdif.ThermalFluxIso(w, hdif.cndflx);

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie+1; ++i) {
        Real fa = hdif.cndflx[X1DIR](k,j,i);
        st_max_dflux = std::fmax(st_max_dflux, std::fabs(myflx[X1DIR](k,j,i) - fa));
        st_max_flux  = std::fmax(st_max_flux,  std::fabs(fa));
        ++st_n_faces;
      }
    }
  }
  if (pmb->block_size.nx2 > 1) {
    for (int k=ks; k<=ke; ++k)
      for (int j=js; j<=je+1; ++j)
        for (int i=is; i<=ie; ++i) {
          Real fa = hdif.cndflx[X2DIR](k,j,i);
          st_max_dflux = std::fmax(st_max_dflux, std::fabs(myflx[X2DIR](k,j,i) - fa));
          st_max_flux  = std::fmax(st_max_flux,  std::fabs(fa));
          ++st_n_faces;
        }
  }
  if (pmb->block_size.nx3 > 1) {
    for (int k=ks; k<=ke+1; ++k)
      for (int j=js; j<=je; ++j)
        for (int i=is; i<=ie; ++i) {
          Real fa = hdif.cndflx[X3DIR](k,j,i);
          st_max_dflux = std::fmax(st_max_dflux, std::fabs(myflx[X3DIR](k,j,i) - fa));
          st_max_flux  = std::fmax(st_max_flux,  std::fabs(fa));
          ++st_n_faces;
        }
  }

  // Same area/volume assembly, Athena's fluxes in: end-to-end consistency of the two paths.
  ConductionDivergence(pmb, hdif.cndflx, qref);
  // Different assembly (scalar accessors, cell at a time), the diagnostic's own fluxes in:
  // this one can actually fail if ConductionDivergence is wrong.
  ConductionDivergenceIndependent(pmb, myflx, qind);
  for (int k=ks; k<=ke; ++k)
    for (int j=js; j<=je; ++j)
      for (int i=is; i<=ie; ++i) {
        st_max_ddiv = std::fmax(st_max_ddiv, std::fabs(qdiag(k,j,i) - qref(k,j,i)));
        st_max_dind = std::fmax(st_max_dind, std::fabs(qdiag(k,j,i) - qind(k,j,i)));
        st_max_div  = std::fmax(st_max_div,  std::fabs(qdiag(k,j,i)));
        ++st_n_cells;
      }

  myflx[X1DIR].DeleteAthenaArray();
  myflx[X2DIR].DeleteAthenaArray();
  myflx[X3DIR].DeleteAthenaArray();
  qdiag.DeleteAthenaArray();
  qref.DeleteAthenaArray();
  qind.DeleteAthenaArray();
  return;
}

//! \brief diag_selftest = 2: closed-form synthetic-field unit tests (tests T3/T4).
//!
//! Drives ComputeConductionHeating with an ANALYTIC primitive array -- independent of the
//! evolved state -- filled on active AND ghost cells from the coordinate arrays, so no
//! boundary exchange is involved and each MeshBlock is a self-contained test:
//!
//!   T3  rho = RHO_S (uniform),  P = RHO_S (T0_S + DT_S sin(k s)),  s = x, then y, then z
//!       => H_cond must equal, to round-off, the DISCRETE result
//!            -kappa RHO_S DT_S [2 - 2 cos(k ds)]/ds^2 sin(k s_i)
//!   T4  rho = RHO_S (1 + A_S sin(2 pi x/Lx)),  P = rho T0_S  (uniform temperature)
//!       => H_cond must vanish.  A nonzero answer means P or rho was differentiated
//!          instead of P/rho.
//!   T4 sign check: at temperature extrema, H_cond < 0 at maxima and > 0 at minima.
//!
//! WHY ALL THREE ORIENTATIONS.  A sinusoid in x alone leaves dTdy and dTdz bit-exactly zero,
//! so the x2/x3 flux branches AND their divergence terms contribute nothing and are not
//! tested at all -- a swapped +/- pair in the z divergence, say, would survive every other
//! check in this suite (the box-conservation monitor telescopes just as happily for a
//! reversed transverse difference).  Repeating the same manufactured solution along y and
//! along z closes that hole, and costs two more passes over one MeshBlock per dump.
//!
//! T0_S is deliberately NOT 1 so that P, rho and T are three distinct fields.  The discrete
//! coefficient is written as 4 sin^2(k ds/2) rather than 2 - 2cos(k ds): they are equal in
//! exact arithmetic, but the latter cancels catastrophically once k*ds << 1 and would put a
//! ~2e-13 relative error into the REFERENCE at 256^3.
static void ConductionSelfTestSynthetic(MeshBlock *pmb) {
  HydroDiffusion &hdif = pmb->phydro->hdif;
  st_cycle = pmb->pmy_mesh->ncycle;
  st_time  = pmb->pmy_mesh->time;
  if (hdif.kappa_iso <= 0.0) return;   // H_cond is identically 0; reported as SKIPPED

  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;
  Coordinates *pco = pmb->pcoord;

  const Real RHO_S = 0.7, T0_S = 1.3, DT_S = 0.11, A_S = 0.3;
  const int  N_S   = 2;
  const Real Lx    = pmb->pmy_mesh->mesh_size.x1max - pmb->pmy_mesh->mesh_size.x1min;
  const Real Ly    = pmb->pmy_mesh->mesh_size.x2max - pmb->pmy_mesh->mesh_size.x2min;
  const Real Lz    = pmb->pmy_mesh->mesh_size.x3max - pmb->pmy_mesh->mesh_size.x3min;
  const Real kappa = hdif.kappa_iso;

  AthenaArray<Real> p, q;
  p.NewAthenaArray(NHYDRO, pmb->ncells3, pmb->ncells2, pmb->ncells1);
  q.NewAthenaArray(pmb->ncells3, pmb->ncells2, pmb->ncells1);

  // ---- T3: temperature sinusoid at uniform density, once per axis ---------------------
  const Real Lax[3] = {Lx, Ly, Lz};
  const Real dax[3] = {pco->dx1f(is), pco->dx2f(js), pco->dx3f(ks)};
  for (int dir = 0; dir < 3; ++dir) {
    if (dir == 1 && !pmb->pmy_mesh->f2) continue;
    if (dir == 2 && !pmb->pmy_mesh->f3) continue;
    const Real kw = 2.0*M_PI*static_cast<Real>(N_S)/Lax[dir];
    const Real ds = dax[dir];
    // coordinate along this axis, valid on ghosts too
    auto sc = [&](int k, int j, int i) {
      return (dir == 0) ? pco->x1v(i) : ((dir == 1) ? pco->x2v(j) : pco->x3v(k));
    };
    for (int k=0; k<pmb->ncells3; ++k)
      for (int j=0; j<pmb->ncells2; ++j)
        for (int i=0; i<pmb->ncells1; ++i) {
          p(IDN,k,j,i) = RHO_S;
          p(IPR,k,j,i) = RHO_S*(T0_S + DT_S*std::sin(kw*sc(k,j,i)));
          p(IVX,k,j,i) = 0.0; p(IVY,k,j,i) = 0.0; p(IVZ,k,j,i) = 0.0;
        }
    ComputeConductionHeating(pmb, p, q);

    // 4 sin^2(k ds/2) == 2 - 2 cos(k ds), without the cancellation.
    const Real lap  = 4.0*SQR(std::sin(0.5*kw*ds));
    const Real disc = -kappa*RHO_S*DT_S*lap/(ds*ds);
    st2_sine_floor = std::fmax(st2_sine_floor,
        8.0*std::numeric_limits<Real>::epsilon()*T0_S/(DT_S*lap));
    for (int k=ks; k<=ke; ++k)
      for (int j=js; j<=je; ++j)
        for (int i=is; i<=ie; ++i) {
          Real s   = std::sin(kw*sc(k,j,i));
          Real ref = disc*s;
          st2_sine_err = std::fmax(st2_sine_err, std::fabs(q(k,j,i) - ref));
          st2_sine_amp = std::fmax(st2_sine_amp, std::fabs(ref));
          if (dir == 0) ++st2_n_cells;
          // Sign check well away from the nodes: T max (s > 0) must cool, T min must heat.
          if (std::fabs(s) > 0.5) {
            ++st2_sign_tot;
            if (q(k,j,i)*s >= 0.0) ++st2_sign_bad;
          }
        }
  }

  // ---- T4: density wave at uniform temperature ----------------------------------------
  for (int k=0; k<pmb->ncells3; ++k)
    for (int j=0; j<pmb->ncells2; ++j)
      for (int i=0; i<pmb->ncells1; ++i) {
        Real d = RHO_S*(1.0 + A_S*std::sin(2.0*M_PI*pco->x1v(i)/Lx));
        p(IDN,k,j,i) = d;
        p(IPR,k,j,i) = d*T0_S;
      }
  ComputeConductionHeating(pmb, p, q);

  st2_iso_scale = std::fmax(st2_iso_scale, kappa*RHO_S*T0_S/SQR(pco->dx1f(is)));
  for (int k=ks; k<=ke; ++k)
    for (int j=js; j<=je; ++j)
      for (int i=is; i<=ie; ++i)
        st2_iso_err = std::fmax(st2_iso_err, std::fabs(q(k,j,i)));

  p.DeleteAthenaArray();
  q.DeleteAthenaArray();
  return;
}

//========================================================================================
//! \fn void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin)
//! \brief Compute derived diagnostic fields (CODE units) just before each dump.
//!
//! Fills user_out_var with:
//!   (0,1,2) force_x/y/z         OU driving force, copied from the driver's scratch arrays
//!   (4)     current_density     |J| = |curl B|
//!   (5)     ohmic_heating       eta_ohm * |J|^2
//!   (6)     viscous_heating     2 rho nu S_ij S_ij   (traceless strain rate)
//!   (7)     conductive_heating  H_cond = -div(-kappa rho grad T)   -- SIGNED
//! Index (3) "cooling" is written live in SourceFunctions and is left untouched here.
//!
//! (4)-(6) are delegated to ComputeDissipation() and (7) to ComputeConductionHeating(),
//! which the .hst dissipation fractions also call -- see the numerics/ghost-cell discussion
//! in their header comments.
//!
//! This hook runs for hdf5 (and every other non-"hst") output only: Outputs::MakeOutputs
//! gates it with `if (first && ptype->output_params.file_type != "hst")`
//! (outputs.cpp:1256-1259), which is exactly why hst_dissipation cannot read these slots.
//========================================================================================
void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin) {
  // In-loop dump (hdf5/rst) taken in the gap between the AMR step and the next cycle: the
  // force arrays of the freshly created blocks are still zero.  Rebuild them locally (no
  // MPI; idempotent) so that neither force_x/y/z nor a restart file written right now
  // loses the OU memory.  The condition is true ONLY inside that gap: the close-out at the
  // start of the next cycle clears fc_have and advances uref_nb0.
  if (fc_enabled && fc_have && !uref_closed && uref_nb0 >= 0
      && pmy_mesh->nbtotal != uref_nb0) {
    ForceCarryRestoreBlock(pmy_mesh, this);
  }

  // ---- OU driving force: scratch -> dump (restores the few_mode behaviour) ----
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        user_out_var(0,k,j,i) = ruser_meshblock_data[0](k,j,i);
        user_out_var(1,k,j,i) = ruser_meshblock_data[1](k,j,i);
        user_out_var(2,k,j,i) = ruser_meshblock_data[2](k,j,i);
      }
    }
  }

  // ---- |J|, eta_ohm |J|^2, Phi_visc and H_cond -> scratch -> dump ----
  AthenaArray<Real> jmag, qohm, qvis, qcnd;
  jmag.NewAthenaArray(ncells3, ncells2, ncells1);
  qohm.NewAthenaArray(ncells3, ncells2, ncells1);
  qvis.NewAthenaArray(ncells3, ncells2, ncells1);
  qcnd.NewAthenaArray(ncells3, ncells2, ncells1);

  ComputeDissipation(this, qohm, qvis, &jmag);
  ComputeConductionHeating(this, phydro->w, qcnd);

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        user_out_var(4,k,j,i) = jmag(k,j,i);
        user_out_var(5,k,j,i) = qohm(k,j,i);
        user_out_var(6,k,j,i) = qvis(k,j,i);
        user_out_var(7,k,j,i) = qcnd(k,j,i);
      }
    }
  }

  jmag.DeleteAthenaArray();
  qohm.DeleteAthenaArray();
  qvis.DeleteAthenaArray();
  qcnd.DeleteAthenaArray();

  // ---- Opt-in runtime verification of the conduction diagnostic ----
  // Zero cost when diag_selftest == 0 (the default).  The collective reduction and the
  // report fire once per output, on the last MeshBlock this rank owns.
  // The collective reduction and the report do NOT happen here -- this is a per-MeshBlock
  // hook and a rank owning zero blocks would never reach a gate like
  // "lid == nblocal - 1", hanging the job.  See ConductionSelfTestReport: the reduction
  // runs from Mesh::UserWorkInLoop / Mesh::UserWorkAfterLoop instead.
  if (diag_selftest == 1) {
    ConductionSelfTestFluxIdentity(this);
  } else if (diag_selftest == 2) {
    ConductionSelfTestSynthetic(this);
  }

  return;
}


//===========================================================================//
//                               Helpers                                     //
//===========================================================================//

// Compute the temperature of a cell
Real CellTemperature(const int k, const int j, const int i,
                     MeshBlock *pmb,
                     const AthenaArray<Real> &cons,
                     const AthenaArray<Real> &bcc) {
  Real rho  = cons(IDN,k,j,i);
  Real eint = cons(IEN,k,j,i)
              - 0.5 *(cons(IM1,k,j,i)*cons(IM1,k,j,i)
                    + cons(IM2,k,j,i)*cons(IM2,k,j,i)
                    + cons(IM3,k,j,i)*cons(IM3,k,j,i))/rho;

  if (MAGNETIC_FIELDS_ENABLED) {
    eint -= 0.5 *(bcc(IB1,k,j,i) * bcc(IB1,k,j,i)
                + bcc(IB2,k,j,i) * bcc(IB2,k,j,i)
                + bcc(IB3,k,j,i) * bcc(IB3,k,j,i));
  }

  // T = P/rho
  return eint * (pmb->peos->GetGamma()-1.0)/rho;
}