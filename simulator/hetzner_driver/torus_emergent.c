/* torus_emergent.c — BASILISK fluid-expression layer (Stage A: geometry fix).
 *
 * A fully-filled, single-phase incompressible fluid inside an EMBEDDED TORUS
 * tube (no square box -> no m=4 artifact). Driven by an oscillatory TOROIDAL
 * force localised at the cipher entry points (LOCATION ONLY, non-chiral, same
 * phase) so that any left/right handedness in the resulting vortex field must
 * EMERGE from the curved geometry + dynamics, not be imposed (per the 2026-06-19
 * handedness data: measure, don't impose).
 *
 * Geometry: torus major radius R, minor (tube) radius r; r/R set per regime
 * (4D: 0.5 @ 45deg). Fluid = tube interior; embed solid = everything outside.
 * Output: vol-NNNNN.bin (ux,uy,uz,cs) on a VOL_GRID_N^3 grid — read by
 * hetzner_driver/read_volume.py + the vortex/helicity pipeline.
 *
 * Compile (on a BASILISK box): qcc -O2 -Wall torus_emergent.c -o torus -lm
 */
#include "grid/octree.h"        /* 3D */
#include "embed.h"
#include "navier-stokes/centered.h"

#ifndef LEVEL
#define LEVEL 6
#endif
#ifndef TORUS_R
#define TORUS_R 0.040
#endif
#ifndef TORUS_r
#define TORUS_r 0.020
#endif
#ifndef DRIVE_AMP
#define DRIVE_AMP 5.0
#endif
#ifndef DRIVE_F
#define DRIVE_F 8.488
#endif
#ifndef DURATION
#define DURATION 2.0
#endif
#ifndef OUT_DT
#define OUT_DT 0.025
#endif
#ifndef VOL_GRID_N
#define VOL_GRID_N 64
#endif
#ifndef NU
#define NU 1.0e-3
#endif
#ifndef N_ENTRY
#define N_ENTRY 2          /* 3D binary = 2 entries at 0, 180 deg */
#endif

double box_half;           /* half the domain side */
face vector av[];          /* the body-force field; a = av in init() makes the
                              solver's acceleration writable (centered.h's `a`
                              defaults to the constant zerof) */

int main () {
  box_half = 1.15 * (TORUS_R + TORUS_r);
  size (2.0 * box_half);
  origin (-box_half, -box_half, -box_half);
  init_grid (1 << LEVEL);
  /* The embed metric divides by the fluid fraction in partial/solid cells;
     BASILISK traps FE_DIVBYZERO/FE_INVALID by default, turning a benign masked
     0/0 into a SIGFPE. Disable the trap for those (the algorithm masks the
     result; we still NaN-guard all output). */
  disable_fpe (FE_DIVBYZERO | FE_INVALID);
  const face vector muc[] = {NU, NU, NU};
  mu = muc;                /* constant dynamic viscosity, rho = 1 */
  DT = OUT_DT / 50.;       /* cap dt: with u=0 there is no CFL limit, so the
                             default DT=1e30 would blow up the first step */
  TOLERANCE = 1e-4;
  run ();
}

/* no-slip on the embedded tube wall */
u.n[embed] = dirichlet (0.);
u.t[embed] = dirichlet (0.);
u.r[embed] = dirichlet (0.);

event init (t = 0) {
  a = av;                  /* route the solver's acceleration to our field */
  /* fluid = tube interior (phi > 0); embed solid elsewhere */
  solid (cs, fs, TORUS_r - sqrt (sq (sqrt (sq(x) + sq(z)) - TORUS_R) + sq(y)));
  foreach () { u.x[] = 0.; u.y[] = 0.; u.z[] = 0.; }
  foreach_face () av.x[] = 0.;
}

/* Oscillatory TOROIDAL forcing localised at N_ENTRY entries (theta = k*2pi/N).
 * Toroidal direction around the y-axis: that_hat = (-z, 0, x)/rad. Same phase at
 * every entry => no imposed handedness. */
event acceleration (i++) {
  double s = DRIVE_AMP * sin (2.*pi*DRIVE_F*t);
  double sig_th = 0.35, sig_tube = 0.5 * TORUS_r;
  foreach_face (x) {
    double rad = sqrt (sq(x) + sq(z)) + 1e-30;
    double th = atan2 (z, x);
    double dtube = sqrt (sq (rad - TORUS_R) + sq(y));
    double w = 0.;
    for (int e = 0; e < N_ENTRY; e++) {
      double th_e = e * 2.*pi / N_ENTRY;
      double dth = atan2 (sin (th - th_e), cos (th - th_e));
      w += exp (-0.5*sq(dth/sig_th)) * exp (-0.5*sq(dtube/sig_tube));
    }
    av.x[] = s * w * (-z / rad) * fs.x[];   /* toroidal x, fluid faces only */
  }
  foreach_face (y)
    av.y[] = 0.;                            /* no axial drive */
  foreach_face (z) {
    double rad = sqrt (sq(x) + sq(z)) + 1e-30;
    double th = atan2 (z, x);
    double dtube = sqrt (sq (rad - TORUS_R) + sq(y));
    double w = 0.;
    for (int e = 0; e < N_ENTRY; e++) {
      double th_e = e * 2.*pi / N_ENTRY;
      double dth = atan2 (sin (th - th_e), cos (th - th_e));
      w += exp (-0.5*sq(dth/sig_th)) * exp (-0.5*sq(dtube/sig_tube));
    }
    av.z[] = s * w * (x / rad) * fs.z[];    /* toroidal z, fluid faces only */
  }
}

event voldump (t = 0; t <= DURATION; t += OUT_DT) {
  static int vframe = 0;
  if (vframe == 0) {
    FILE * meta = fopen ("vol_meta.txt", "w");
    fprintf (meta, "grid_n %d\n", VOL_GRID_N);
    fprintf (meta, "x_min %.8e\nx_max %.8e\n", -box_half, box_half);
    fprintf (meta, "y_min %.8e\ny_max %.8e\n", -box_half, box_half);
    fprintf (meta, "z_min %.8e\nz_max %.8e\n", -box_half, box_half);
    fprintf (meta, "loop_order ix_outer iy_mid iz_inner\n");
    fprintf (meta, "fields ux uy uz f\n");
    fprintf (meta, "dtype float64\n");
    fclose (meta);
  }
  char vname[128];
  sprintf (vname, "vol-%05d.bin", vframe);
  FILE * vp = fopen (vname, "wb");
  for (int ix = 0; ix < VOL_GRID_N; ix++) {
    double xs = -box_half + 2.0*box_half * (ix + 0.5) / VOL_GRID_N;
    for (int iy = 0; iy < VOL_GRID_N; iy++) {
      double ys = -box_half + 2.0*box_half * (iy + 0.5) / VOL_GRID_N;
      for (int iz = 0; iz < VOL_GRID_N; iz++) {
        double zs = -box_half + 2.0*box_half * (iz + 0.5) / VOL_GRID_N;
        double vals[4];
        vals[0] = interpolate (u.x, xs, ys, zs);
        vals[1] = interpolate (u.y, xs, ys, zs);
        vals[2] = interpolate (u.z, xs, ys, zs);
        vals[3] = interpolate (cs,  xs, ys, zs);   /* fluid fraction = tube mask */
        for (int c = 0; c < 4; c++)
          if (!isfinite (vals[c])) vals[c] = 0.0;
        fwrite (vals, sizeof (double), 4, vp);
      }
    }
  }
  fclose (vp);
  FILE * tp = fopen ("vol_times.dat", vframe == 0 ? "w" : "a");
  fprintf (tp, "%d\t%.8e\n", vframe, t);
  fclose (tp);
  vframe++;
}

event logger (i += 50) {
  double ke = 0.;
  foreach (reduction(+:ke))
    if (cs[] > 0.5)
      ke += 0.5 * (sq(u.x[]) + sq(u.y[]) + sq(u.z[])) * dv();
  fprintf (stderr, "t=%.4f i=%d ke=%.6e\n", t, i, ke);
}

event end (t = DURATION) {}
