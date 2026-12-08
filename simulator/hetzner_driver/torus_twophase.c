/* torus_twophase.c — BASILISK fluid-expression layer (Option A: two-phase torus).
 *
 * The proven two-phase Faraday machinery (run_faraday.py), with the square box
 * replaced by an EMBEDDED TORUS tube — killing the m=4 box-symmetry artifact
 * while keeping a robust, runnable setup (the gas phase provides compliance, so
 * no singular-pressure problem like the fully-filled single-phase cavity).
 *
 * Geometry: torus tube (major R, minor r; axis along y so the ring lies in the
 * x-z plane). Gravity -y pools the liquid symmetrically in the bottom of the
 * tube cross-section all around the ring -> an azimuthally-uniform liquid layer
 * with a free surface inside the tube. Faraday vertical drive (non-chiral) seeds
 * waves; any L/R handedness in the resulting vortex field must EMERGE.
 *
 * Output: vol-NNNNN.bin (u.x,u.y,u.z,f) on VOL_GRID_N^3 -> read_volume.py + the
 * vortex/helicity/chirality pipeline.  Compile: qcc -O2 torus_twophase.c -o t -lm
 *
 * Option B (next): fully-filled single-phase torus via pressure-pin / artificial
 * compressibility — see the finding doc "Next steps".
 */
#include "grid/octree.h"
#include "embed.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"

#ifndef LEVEL
#define LEVEL 7
#endif
#ifndef TORUS_R
#define TORUS_R 0.040
#endif
#ifndef TORUS_r
#define TORUS_r 0.020          /* r/R = 0.5 (4D regime); 0.02316 for 3D (36 deg) */
#endif
#ifndef DRIVE_AMP
#define DRIVE_AMP 5.0          /* Faraday forcing acceleration (m/s^2) */
#endif
#ifndef DRIVE_F
#define DRIVE_F 8.488          /* drive frequency (Hz) */
#endif
#ifndef GRAV
#define GRAV 9.81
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
#ifndef PERTURB
#define PERTURB 0.0015         /* initial interface perturbation amplitude (m) */
#endif
#ifndef SEED
#define SEED 1
#endif

double box_half;
face vector av[];

/* runtime params (override the #define defaults): argv = <torus_r> <drive_f> <seed> */
double torus_r, drive_f;
int rseed;

int main (int argc, char ** argv) {
  torus_r = TORUS_r; drive_f = DRIVE_F; rseed = SEED;
  if (argc > 1) torus_r = atof (argv[1]);
  if (argc > 2) drive_f = atof (argv[2]);
  if (argc > 3) rseed   = atoi (argv[3]);
  box_half = 1.15 * (TORUS_R + torus_r);
  size (2.0 * box_half);
  origin (-box_half, -box_half, -box_half);
  init_grid (1 << LEVEL);
  /* water (1) / air (2) */
  rho1 = 998.0;  rho2 = 1.2;
  mu1  = 1.0e-3; mu2  = 1.8e-5;
  f.sigma = 0.0728;
  /* embed metric divides by the fluid fraction in solid/partial cells; don't
     trap the benign masked 0/0 (output is NaN-guarded). */
  disable_fpe (FE_DIVBYZERO | FE_INVALID);
  TOLERANCE = 1e-4;
  run ();
}

u.n[embed] = dirichlet (0.);
u.t[embed] = dirichlet (0.);
u.r[embed] = dirichlet (0.);

event init (t = 0) {
  a = av;                                 /* make the acceleration writable */
  /* vessel = torus tube interior (phi > 0); embed solid elsewhere */
  solid (cs, fs, torus_r - sqrt (sq (sqrt (sq(x) + sq(z)) - TORUS_R) + sq(y)));
  /* liquid fills the bottom of the tube (y < eta); small multi-mode azimuthal
     perturbation seeds symmetry breaking (m=3,5,7 with seed-dependent phases,
     per the 2026-05-27 seed fix). Interface near y = 0. */
  srand ((unsigned) rseed);
  double p3 = 2.*pi*((double) rand()/RAND_MAX);
  double p5 = 2.*pi*((double) rand()/RAND_MAX);
  double p7 = 2.*pi*((double) rand()/RAND_MAX);
  fraction (f, - (y - PERTURB * ( cos (3.*atan2(z,x) + p3)
                                + cos (5.*atan2(z,x) + p5)
                                + cos (7.*atan2(z,x) + p7) )));
  foreach_face () av.x[] = 0.;
}

/* Faraday: oscillatory effective gravity along y (non-chiral drive). */
event acceleration (i++) {
  double g_eff = - GRAV + DRIVE_AMP * cos (2.*pi*drive_f*t);
  foreach_face (x) av.x[] = 0.;
  foreach_face (y) av.y[] = g_eff;
  foreach_face (z) av.z[] = 0.;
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
        vals[3] = interpolate (f,   xs, ys, zs);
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
      ke += 0.5 * rho(f[]) * (sq(u.x[]) + sq(u.y[]) + sq(u.z[])) * dv();
  fprintf (stderr, "t=%.4f i=%d ke=%.6e\n", t, i, ke);
}

event end (t = DURATION) {}
