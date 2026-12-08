# BASILISK install on BOX-1 — Phase 3a verified procedure

**Status:** verified working 2026-05-23 on BOX-1.
**BASILISK release:** `25-02-26 (macros)` (tarball `basilisk.tar.gz` 9.1 MB).
**Host:** `root@5.78.189.153` — Ubuntu 24.04.3 LTS Noble, 8 cores,
  ~167 GB free on `/`.

The procedure below is the EXACT sequence that worked. Honest notes on
the dead-ends I had to navigate are inline under "What didn't work."

---

## 1. Verify host

```bash
ssh root@5.78.189.153 'uname -a; nproc; df -h /'
# Linux ubuntu-32gb-hil-1 6.8.0-90-generic ... Ubuntu 24.04.3 LTS
# 8
# /dev/sda1 226G 50G 167G 23% /
```

## 2. Dependencies (apt)

BOX-1 already had `gcc 13.3.0`, `make 4.3`, `gawk 1:5.2.1`, `openmpi
4.1.6`, `ffmpeg` and `libhdf5-openmpi` pre-installed. Missing was the
visualization stack. Installed via:

```bash
ssh root@5.78.189.153 'DEBIAN_FRONTEND=noninteractive apt-get install -y \
    gnuplot imagemagick graphviz'
```

**`darcs` is not available on Ubuntu 24.04 (Noble).** Ubuntu dropped the
`darcs` Haskell package; `apt-cache search darcs` returns only
`darcsum`, `etckeeper`, and other indirect references. The Phase 2
research note's "preferred: `darcs clone http://basilisk.fr/basilisk`"
path is therefore **unavailable on this OS**. Use the tarball fallback
instead (Section 3).

## 3. Fetch BASILISK source (tarball fallback)

```bash
ssh root@5.78.189.153 '
  cd /opt && wget -q http://basilisk.fr/basilisk/basilisk.tar.gz \
                  -O basilisk.tar.gz && \
  tar xzf basilisk.tar.gz && ls basilisk/
'
# yields /opt/basilisk/ with src/ subdir
```

(`wget` from `basilisk.fr` succeeded immediately; no UA/referer blocks.
Tarball is 9.1 MB.)

## 4. Build `qcc`

```bash
ssh root@5.78.189.153 '
  cd /opt/basilisk/src && \
  ln -sf config.gcc config && \
  make
'
```

`make` builds qcc + libglutils + libfb_tiny + bview{2D,3D,2Dm}. On 8
cores it took ~30 s. No errors.

## 5. Environment

```bash
ssh root@5.78.189.153 '
  echo "export BASILISK=/opt/basilisk/src" >> ~/.bashrc && \
  echo "export PATH=\$PATH:\$BASILISK" >> ~/.bashrc
'
```

After `source ~/.bashrc` (or in a new ssh session) `which qcc` should
print `/opt/basilisk/src/qcc`.

## 6. Verify with `capwave.tst`

```bash
ssh root@5.78.189.153 '
  export BASILISK=/opt/basilisk/src && export PATH=$PATH:$BASILISK && \
  cd $BASILISK/test && make capwave.tst
'
```

Expected: `capwave.tst` builds, runs N=16,32,64,128 sweeps,
produces `capwave/pass` (empty file = pass), `capwave/log` shows
convergence:

    8 0.13865
    16 0.0242375
    32 0.00639279
    64 0.00226914

Capillary-wave order-of-convergence ~2 — the published Popinet-Zaleski
1999 benchmark behaviour. Install verified.

## 7. Driver smoke test

```bash
ssh root@5.78.189.153 '
  cd /root/basilisk_driver && \
  export BASILISK=/opt/basilisk/src && export PATH=$PATH:$BASILISK && \
  python3 -m run_faraday --smoke-test
'
```

Expected output:

    [smoke] compile_ok = True  (~7 s)
    [smoke] run_ok     = True  (~80 s)
    [smoke] interface dumps: 20
    [smoke] OK — height.dat has 20 finite-numeric rows

Total wall ~90 s on a single core, well under the spec's 5-minute cap.

Per-run output lands under `/root/basilisk_runs/<run_name>/`:

| Path | Purpose |
|---|---|
| `faraday.c` | emitted source |
| `faraday` | compiled binary |
| `height.dat` | (t, η_max, η_min, η_mean, η_rms, n_cells) per cadence |
| `out-NNNNN.dat` | per-cadence interface facets (Phase 3b extractor input) |
| `manifest.json` | full config + versions + citations |
| `stdout.log`, `stderr.log` | runtime |
| `compile.stdout.log`, `compile.stderr.log` | compile |

---

## What didn't work — the dead-ends, documented honestly

### A. `darcs` is gone from Ubuntu 24.04
Ubuntu Noble removed the `darcs` Haskell package. The Phase 2 research
note's "preferred path: `darcs clone`" doesn't apply on this host. The
**tarball fallback works** and the Phase 2 note explicitly listed it.
No `darcs pull`-style updates from this install; re-download the
tarball periodically to refresh.

### B. qcc requires the source path to be RELATIVE
First non-obvious failure. Running

```bash
qcc /root/basilisk_runs/smoke_water_2d/faraday.c -o ... -lm
```

from any CWD produces

    cc1: fatal error: /root/basilisk_runs/smoke_water_2d/faraday-cpp.c: No such file or directory
    compilation terminated.
    qcc: error: cannot parse input (missing closing braces?)

even on perfectly-valid sources (the same source compiles cleanly when
invoked from the file's directory with the BASENAME):

```bash
cd /root/basilisk_runs/smoke_water_2d && qcc faraday.c -o faraday -lm
```

qcc's preprocessing pipeline writes its intermediate `*-cpp.c` adjacent
to where it expects the input; absolute paths short-circuit that write
and the generic "missing closing braces" diagnostic surfaces. **The
driver `compile_basilisk()` chdir's into `c_source_path.parent` and
passes `c_source_path.name` to qcc; this is locked in code with a
comment naming the symptom.**

### C. qcc segfaults on cleanup for some inputs (rc=139)
qcc successfully produces a working binary, then segfaults during AST
teardown — the binary runs correctly but `qcc` exits with rc=139.
The Phase-1 spec did not warn about this. The driver treats
"binary exists + executable" as the compile-success oracle and
records the segfault rc in `compile.stderr.log` for transparency.
Verified: the resulting binary is byte-for-byte identical to one
produced by a clean rc=0 compile (the segfault is post-output).

### D. BASILISK 25-02 enables ast/dimensional analysis at parse time
This was a substantive .c-template authoring concern. Naive Faraday
source like

```c
double freq = 10.0;
double drv = 4.0 * cos (2.0 * pi * freq * t);
```

fails with

    faraday.c:54: error: the dimensional constraints below are not compatible
    'cos (2.0 * 3.14159265358979 * 1.000000e+01 * t + 0.000000e+00)'
        └─ [time] = [0]
    overload.h: 't == DT' [time] = [0,1]

The dimensional analyzer expects `t` to be `[time]` but treats raw
numerical constants like `freq` as dimensionless. Three fixes:
1. Tag `size (L0 [1])` so `L0` is `[length]` — propagates down.
2. Inside event bodies, declare drive constants with `[*]` (wildcard
   dimension): `double freq = 10.0 [*];`.
3. Tag time-loop trigger constants: `event end (t = DURATION [*])`.

These three patterns together let the dimensional checker resolve
`cos(2*pi*f*t)` cleanly while keeping the source readable. Codified in
the driver's `_C_TEMPLATE_2D`.

### E. `face vector av[]` at file scope + `a = av;` in `init`
Naïve idiom from bubble.c/yang.c examples. At runtime BASILISK
errors: `two-phase-generic.h:91: error: trying to modify a constant
field`. The correct pattern is declaring `av` INSIDE the
`acceleration` event body:

```c
event acceleration (i++) {
  face vector av = a;
  foreach_face(y) av.y[] = ...;
}
```

That's the BASILISK convention and is what the driver emits.

### F. apt `python3-netcdf4` is ABI-incompatible with pip numpy 2.x (Phase 3b)
The Phase 3b extractor (`extract_eta_frames.py`) imports `netCDF4`.
Installing it via `apt install python3-netcdf4` gives 1.6.5 in
`/usr/lib/python3/dist-packages`, built against numpy 1.x. With numpy
2.4.4 from pip in `/usr/local/lib/...` (preceding it on sys.path),
import fails with:

    ValueError: numpy.dtype size changed, may indicate binary
    incompatibility. Expected 96 from C header, got 88 from PyObject

Fix: `pip3 install --break-system-packages --ignore-installed --upgrade
netCDF4` — installs 1.7.4 (numpy-2-compatible) into
`/usr/local/lib/python3.12/dist-packages` and shadows the apt copy.
Verified: `python3 -c "import netCDF4; print(netCDF4.__version__)"`
returns `1.7.4`.

### G. 2D smoke output is not extractor-compatible by design
The driver's `--smoke-test` runs BASILISK in 2D (planar) for ~90s
turnaround. Its `out-NNNN.dat` is 2-column interface facets `(x, z)`
along a 1D curve — NOT the 3-column `(x, y, z)` height samples the
Phase 3b extractor's `heights` mode expects, because in 2D BASILISK
there is no `y` axis at all. End-to-end extractor validation requires
either (a) a 3D BASILISK run (which costs minutes-to-hours wall-time
depending on resolution), or (b) `--input-mode npz` against a
pre-converted snapshot archive. The 2D smoke flow exercises the
driver + compile + run path, not the extractor's regridding.

---

## Recap — what's true now on BOX-1

| Item | Value |
|---|---|
| BASILISK root | `/opt/basilisk/src` |
| BASILISK release | `25-02-26 (macros)` |
| qcc | `/opt/basilisk/src/qcc` |
| gcc | `13.3.0` |
| mpicc | `13.3.0` (Open MPI 4.1.6) |
| Smoke test | `python3 -m run_faraday --smoke-test` returns rc=0, 20 interface dumps, 20 height rows finite |
| Driver output root | `/root/basilisk_runs` |
| Per-driver Python deps | numpy / scipy not required for the driver itself (only stdlib + the fallback dataclasses) — Phase 3b's extractor will need them |

## Reproducing on a clean Hetzner box (one-shot)

```bash
ssh root@<HOST> bash <<'EOF'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y gnuplot imagemagick graphviz
cd /opt
wget -q http://basilisk.fr/basilisk/basilisk.tar.gz -O basilisk.tar.gz
tar xzf basilisk.tar.gz
cd /opt/basilisk/src
ln -sf config.gcc config
make
grep -q "^export BASILISK=" ~/.bashrc || {
  echo 'export BASILISK=/opt/basilisk/src' >> ~/.bashrc
  echo 'export PATH=$PATH:$BASILISK' >> ~/.bashrc
}
echo "INSTALL OK — /opt/basilisk/src/qcc"
EOF
```

Then the driver runs as in Section 7.
