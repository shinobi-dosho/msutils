# Changelog

## Unreleased

### Added

- Exact-native hashing, preservation, verification and reconstruction support
  record-valued columns such as `SOURCE.SOURCE_MODEL`, which previously refused
  with `column-type` (#79). Nested field names and order, scalar types, array
  dtypes and shapes, and exact values are preserved and covered by the native
  logical ID. An MS with a record column uses the new profile
  `fixed-shape-defined-or-empty/v3` and `msutils-native-model/v3`; every other
  MS keeps its profile, native ID and bundle form, and existing bundles remain
  readable. casacore reports every record cell as defined and reads an
  unwritten one as `{}`, so those two are not distinguished. A nested type that
  cannot be restored exactly refuses, and `NativePreservationRefusal.field`
  gives the path of the field.

### Changed

- The `exact-native` and `reconstruction` extras now pin arcae 0.5.9 instead
  of 0.5.4, and exact-native restoration refuses any other version. Existing
  preservation bundles stay valid, and their logical IDs are unchanged.
  arcae 0.5.8 or later is also what xarray-ms has required since 0.5.13, so
  the extras can be installed alongside its correction for baselines stored
  as `ANTENNA1 > ANTENNA2` (0.5.14).
- New preservation bundles use schema `msutils-native-preservation/v3`, which
  msutils 3.2.0 and earlier refuse. Schema v2 bundles are still read. Native
  logical IDs are unchanged.
- `to_msv4()` and `msutils convert` store visibilities in chunks of at most
  about 0.25 GiB instead of one chunk per partition. Chunks above 2 GiB could
  not be hashed or paired with a preservation bundle. `main_chunksize` still
  overrides it.
- `to_msv2()` in its default `mapped` mode, and `msutils materialize`, use a
  new writer built on arcae. They now need the new `materialize` extra instead
  of `msv4`. Bulk columns are tiled, and every value is read back with
  python-casacore before the table is published.
- `to_msv2()` writes the `corrected` and `model` data groups as
  `CORRECTED_DATA` and `MODEL_DATA` instead of refusing them.
- `to_msv2()` logs a warning naming the MSv4 content it leaves out, such as
  pointing data and custom columns.
- `rowchunk` now defaults to at most 64 time samples, and fewer for wide
  partitions, so that one block of visibilities stays near 256 MiB.

### Fixed

- `to_msv2()` no longer writes the padding MSv4 uses for missing rows as rows
  with NaN `UVW`. The new table has only the rows the original had.
- `to_msv2()` gave every field in a partition the phase centre of the first
  one. Partitions holding several fields, which xarray-ms can produce, came
  back with wrong `FIELD::PHASE_DIR` values.
- `to_msv2(overwrite=True)` deleted the existing table before writing the new
  one. It is now replaced only once the new table is complete and checked.
- `to_msv2()` merged all observations and processors into ID 0, set feed
  receptor angles to zero, dropped the sign of descending channel widths and
  lost uneven ones, and labelled GEO frequencies TOPO.
- Exact-native restoration widened numeric scalar keywords: `MS_VERSION` came
  back as `Double` instead of `Float`, and `Int` keywords as `Int64`. Nothing
  reported it, because python-casacore hides the type. Bundles now record the
  types, and restoration writes and verifies them. A schema v2 bundle does not
  hold them, so restoring one logs a warning that names the keywords affected.
- Files inside an MS that none of its tables reference, such as images CASA
  leaves there, were dropped by exact-native preservation without notice. They
  are still not preserved, but the bundle now lists them and a warning names
  them at capture and at restoration.
- A restored scalar string cell that differs from the bundle refuses with
  `verify-cell` naming its row, instead of raising `AttributeError`.

## 3.2.0

### Added

- Read DP3 H5Parm calibration solutions through `msutils.gains.read_gains()`
  with the `gains` extra. Scalar and diagonal `amplitude000` and `phase000`
  soltabs are matched by coordinates and combined into complex gain blocks.
  The reader preserves direction labels and flags invalid values and weights.
  H5Parm support is read-only. ([#80](https://github.com/shinobi-dosho/msutils/pull/80))
- Document the gain-table API, supported formats, and `gainutils` operations
  in the user and API guides. ([#77](https://github.com/shinobi-dosho/msutils/pull/77))

### Changed

- Refresh locked dependencies for the optional extras and docs, including
  security updates. ([#78](https://github.com/shinobi-dosho/msutils/pull/78))

## 3.1.0

### Changed

- **Relicensed from GPL-2.0-or-later to the Apache License 2.0.** Releases up
  to and including 3.0.0 were published under GPL-2.0-or-later; this and later
  releases are published under Apache-2.0, and the distribution now includes
  `LICENSE` and `NOTICE`. `NOTICE` records the attribution request (a scholarly
  courtesy, not a licence condition), each contributor's responsibility for
  their right to submit, and that the change does not alter the licence on
  material already lawfully released.

### Fixed

- Exact-native reconstruction preserves inactive three-dimensional hypercolumns
  whose sole data column was removed by casacore. Private zero-row placeholder
  creation and removal reproduces the original descriptor before value writes;
  exact schema and canonical manager checks refuse cleanup drift. Native IDs,
  profiles and preservation manifests remain unchanged. Unsupported orphan
  forms refuse rather than dropping hashed metadata.

### Added

- Logical Zarr reading accepts published Numcodecs PackBits for boolean arrays
  and Delta for unchanged native integer dtypes with a native-endian bytes
  serializer. Invalid combinations and configurations fail before decoding;
  logical IDs and golden vectors are unchanged.
- `capture_native_preservation(..., semantic_filters=...)` optionally selects
  `packbits`, `delta` or `packbits-delta` for boolean and integer payload columns.
  Native dtypes, preservation profiles and all logical IDs remain unchanged;
  the default storage path remains unchanged.

- Exact-native profile `fixed-shape-defined-or-empty/v2` now captures typed
  empty column keyword arrays, uniformly defined zero-length cells, and
  TiledColumn/TiledShape storage managers. Typed empty keyword arrays retain
  their native dtype; TaQL recovers a bare empty string keyword. Bounded
  casacore writes restore zero-element cells. The paired
  `msutils-native-model/v2` identity retains declared manager settings while
  excluding regenerated physical tile and index bookkeeping. Existing v1
  content, IDs and bundles remain supported. Verified IDs and reconstruction
  plans expose the selected profile and model.
- Exact-native restoration writes column values directly with arcae 0.5.4
  in serial, explicitly indexed row batches, with one table instance.
  Schema and metadata construction and independent verification remain
  python-casacore. The `exact-native` extra replaces dask-ms 0.2.32 with
  arcae 0.5.4; bundle versions, fidelity, refusal scope and logical IDs are
  unchanged. The earlier dask-ms 0.3 alpha assessment remains documented
  as historical evidence.
- Correlation selection for `subset()` and `average()`: `corrs=["XX", "YY"]`
  or repeatable `--corr XX --corr YY` options keep names or zero-based indices
  in the requested order. Each polarization setup in use is resolved
  independently; missing or duplicate correlations raise before an existing
  output is replaced. Correlation-shaped columns and POLARIZATION metadata
  follow the selection, including when subsetting also averages or reindexes.
- **Exact-native MSv2 restoration** from a data-only preservation bundle:
  `capture_native_preservation()` while the source MS exists, then
  `to_msv2(..., fidelity="exact-native-v1", preservation=...)` or
  `msutils materialize --fidelity exact-native-v1 --preservation ...`
  (`exact-native` extra, pinned arcae 0.5.4). The bundle (schema
  `msutils-native-preservation/v2`) is `manifest.json` plus `native.zarr`, a
  Zarr v3 hierarchy holding every defined column in its exact casacore type
  -- booleans stay booleans, `uchar` is `uint8`, strings are variable-length
  and NaN payloads and complex signed zeros survive. It is bound to its MSv4
  tree by logical content, not file bytes, so either tree may be rechunked or
  recompressed losslessly; a changed value or attribute refuses. The target
  is verified independently with python-casacore and published with a
  no-replace rename. `block_rows` now only chooses the payload's chunking;
  the default (`None`) sizes chunks to about 64 MiB. Bundles from
  pre-release `main` (schema v1, per-block `.npy` files) are refused with
  `bundle-version` and must be recaptured.
- `msutils.logical_id()` and `LOGICAL_HASH`: `msutils-logical-hash/v1`, a
  SHA-256 Merkle identity of a Zarr v3 tree's raw logical content that does
  not change with chunking, sharding, codecs, byte order, `fill_value`,
  consolidated metadata or fixed- versus variable-width strings. The tree is
  preflighted by msutils' own parser before zarr opens anything, refusing
  (`LogicalIdRefusal`) Zarr v2, symlinks, stray files, lossy or unknown
  codecs and stale consolidated metadata. Specified, with golden vectors, in
  the new *Logical identity of Zarr trees* page. Needs the `msv4` extra, which
  now requires `zarr>=3.1`.
- `msutils.native_logical_id()`: the same algorithm over a virtual tree of a
  live MSv2's native tables, equal for the source, its bundle and a restored
  MS. Works on the base install.
- `msutils.verify_native_preservation()`: every check restoration makes
  before writing, returning the bundle's three IDs as
  `NativePreservationIds`.
- `to_msv2(..., expected_native_logical_id=...)`: bind an exact-native
  restoration to a native logical ID held independently of the bundle;
  a mismatch refuses with `native-id-mismatch` before anything is written.
- **`gainutils`**, a second console script for operations on calibration gain
  tables, and `msutils.gains` behind it. One format-neutral model
  (`GainTable`/`GainBlock`, dense over time/freq/antenna/correlation) that
  both a CASA caltable and a QuartiCal zarr store fold into, so an operation
  is written once and a format is a reader plus a writer. QuartiCal stores
  are read and written (a write copies the source store and replaces the
  term's arrays). A **parameterised** term -- which is most of them,
  `amplitude` and `phase` included -- carries its `params` through the model
  and back out, because QuartiCal rebuilds the gains from those on load;
  what an operation may do with a given parameterisation is decided from the
  parameters' own names, so a scaling works on amplitudes, is refused as
  meaningless on phase-like terms (unit modulus: no amplitude to scale), and
  smoothing filters the parameters but declines to rebuild a delay's gains,
  which would need the solver's reference frequency. Reading or
  writing a QuartiCal store needs the new `gains` extra (which is `msv4`'s xarray + zarr, named
  separately because the reason differs); CASA caltables need nothing beyond
  the base install.
- `gainutils smooth` / `msutils.gains.smooth()`: filter solutions in time
  and/or frequency. The **complex** gain is filtered for its phase and the
  amplitude separately for its magnitude, then recombined -- filtering phase
  as a number spikes at every +/-pi wrap, and filtering the complex gain
  alone shrinks the amplitude wherever the phase rotates, silently rescaling
  whatever the solutions are applied to. Windows may be physical
  (`--time-window 120s`, `--freq-window 8MHz`) or a sample count, with what
  they resolved to recorded per block. `--kernel boxcar|gaussian`,
  `--fill` to bridge flagged gaps (the general form of CASA's `fillgaps`),
  and real-parameter tables (a CASA `K`) are filtered as numbers rather than
  phasors.
- `gainutils normalise` / `msutils.gains.normalise()`: divide an amplitude
  scale out of a set of gains, leaving their shape. `--statistic
  median|mean` (the median resists a bad scan; the mean is CASA's
  `solnorm`), `--axis all|time|freq` (`freq` is bandpass normalisation),
  and `--scope antenna|correlation|block` -- where only `block` preserves
  the relative amplitudes *between* antennas, `antenna` matching CASA and
  moving them into whatever term is applied alongside. Phases are never
  touched, delay-like terms are refused, and the factors taken out are
  recorded in the JSON report, since that scale has left the table.
- `gainutils fluxscale` / `msutils.gains.fluxscale()`: bootstrap a
  calibrator's flux density from a reference calibrator's gains, and rescale
  its solutions to be instrumental. Unlike CASA's task it takes the two
  calibrators as **separate tables** (no appending into a copy of the
  reference's), writes the transfer field **alone** to its output (CASA
  carries the reference through, which blends two calibrators' gains if the
  table is applied without naming a field), matches antennas **by name**, and
  returns the measurement as a value with a JSON report rather than a log
  line. Validated against CASA on real MeerKAT data: 5.943 Jy with
  `--statistic mean` against CASA's 5.938 Jy for the same table.

- `subset()` averages: `time_bin` / `chan_bin` (`--time-bin` / `--chan-bin`),
  with `datacolumn` to pick the column to bin. Selecting and averaging is now
  one pass instead of a subset followed by an `average`. The work is handed to
  `average()`, so it needs the `average` extra; a subset with no bins given is
  unchanged and needs nothing.
- `reindex=True` (`--reindex`) on `subset()` and `average()` — CASA `split`
  style renumbering. The FIELD, SPECTRAL_WINDOW and DATA_DESCRIPTION rows the
  output no longer uses are dropped and the survivors renumbered from 0,
  keeping their original order; `FIELD_ID`/`DATA_DESC_ID` are rewritten to
  match and FEED, SOURCE, SYSCAL, FREQ_OFFSET, CAL_DEVICE and SYSPOWER follow
  the renumbered windows. ANTENNA, POLARIZATION, STATE and OBSERVATION keep
  every row, so the ids referring to them stay valid. Off by default:
  preserved ids remain msutils' behaviour.
- `average()` takes `taql=` (`--taql`), the extra predicate `subset()` already
  accepted.

## 3.0.0

A rewrite of the metadata layer, a set of new everyday tools, and fixes for
the bugs found in a full audit of 2.x.

### `msinfo` replaces `summary`

`msutils.msinfo()` returns a typed, JSON-serialisable `MSInfo` whose
collections are addressable by name as well as by id
(`info.fields["PKS1934-638"]`, `info.spws[0].chan_width`,
`info.antennas["m003"].latitude`). It has a `render()` method producing a
`listobs`-style report, a versioned `to_dict()`, and three cost levels
(`meta` / `full` / `data`) so inspecting a large MS need not read it.

`summary()` still returns the old dict shape but emits a `FutureWarning`.

**Values `summary()` reported incorrectly, now fixed** (they change for
`summary()` too, since it is now built on `msinfo`):

- **Observing intents** were the raw `STATE::OBS_MODE` column presented as
  per-field data, which only lined up by coincidence. Now resolved per field
  and per scan through `STATE_ID`.
- **Scan durations** were `max(TIME) - min(TIME)`, understating every scan by
  one integration and reporting `0` for single-timestamp scans. The final
  integration is now included. `FIELD.PERIOD` follows.
- **`MAXBL`** used only the *u* and *v* components, making it a projected uv
  distance under a baseline-length name. `msinfo` reports `max_baseline` (the
  physical antenna separation) and `max_uv_distance` separately.
- **`EXPOSURE`** was row 0's value presented as an MS-wide property. It is
  now the shortest integration time present; the legacy dict holds one scalar,
  so `msinfo` exposes the full set as `integration_times`.
- **Multiple polarization setups** were ignored; only `POLARIZATION` row 0 was
  read.

**Newly available**: `DATA_DESC_ID` → (SPW, polarization) mapping, channel
widths (previously omitted from the hard-coded column list entirely),
telescope/observer/project, UTC time ranges, per-field and per-scan row counts
and time ranges, sexagesimal phase centres, antenna geodetic positions and
diameters, baseline counts, column inventory with shapes and sizes, and MS
size on disk.

**Performance**: `summary()` ran one full table scan per field and another per
scan, so its cost grew as O(fields × scans) — 0.55 s for a 595k-row MS with 6
scans, 1.53 s for the same MS with 60. `msinfo(level="full")` does one TaQL
`GROUPBY` in 0.37 s, flat in the number of scans; `level="meta"` is ~10 ms and
independent of MS size.

### MSv4

`msinfo` reads MSv4 processing sets into the same `MSInfo` as MSv2, so the
same code works on both. Reading needs only `msutils[msv4]` (xarray + zarr) —
xradio is required only to *write* MSv4, under `msutils[convert]`, which
backs the new `msutils convert` / `msutils.convert.to_msv4()`.

An MSv2 can also be read *through* the MSv4 schema without converting it, via
`msinfo(path, engine="xarray-ms")` and the `msutils[xarray-ms]` extra. The
default MSv2 engine remains casacore/TaQL: it is several times faster for
metadata, needs no extra dependencies, and opens Measurement Sets that
stricter readers reject — which matters for a tool whose job includes
diagnosing broken MSs.

### Fixed

- `addnoise()` with per-channel noise crashed on any MS needing more than one
  row chunk (`ValueError: non-broadcastable output operand`): the noise array
  was reshaped inside the row loop, gaining an axis per chunk.
- `addcol()` raised `UnboundLocalError: data_desc` when called without
  `clone`/`shape`, and its documented `data_desc_type` parameter was never
  read — the code branched on `valuetype == 'scalar'` instead, so scalar
  columns could not be created at all. Both fixed; invalid combinations now
  raise a clear `ValueError`.
- `flagstats` (was `flag_stats`) reported the **same flag count for every
  correlation** — its reduction kernel wrote the total into every slot — and
  inflated per-scan and per-field `sum`/`counts` by the number of groups.
- `flagstats` computed a field selection for the antenna axis and then never
  used it, so `fields=` was silently ignored there.

### Added

- `delcol()` / `renamecol()` — removing `CORRECTED_DATA` after calibration is
  a routine chore with no previous tool. Required MSv2 columns are protected
  unless `force=True`.
- `subset()` — write a selected copy by field/SPW/scan/antenna/TaQL. Keeps the
  original ids rather than renumbering them as CASA `split` does.
- `average()` — time and channel averaging, delegating the binning to
  `codex-africanus`. Reconciles `FLAG`/`FLAG_ROW` inconsistencies that
  africanus otherwise rejects.
- `flag_backup()` / `flag_restore()` / `flag_versions()` / `flag_delete()` —
  a `flagmanager` equivalent, storing versions in `<ms>.flagversions/`.
- `du()` — on-disk size by storage manager and subtable.
- `check()` — MSv2 conformance: required columns and subtables, and whether
  `FIELD_ID`/`DATA_DESC_ID`/`ANTENNA1`/`ANTENNA2` reference rows that exist.
- `taql()` — run a TaQL query and get the columns back as arrays.
- CLI commands for all of the above, plus `msutils info`.

### Changed

- `flagstats` is rewritten on TaQL and **no longer depends on `dask-ms`**. One
  `GNTRUES(FLAG)` aggregation per axis replaces a pass per antenna, and adds
  per-channel and per-baseline breakdowns the old code could not produce. Its
  JSON layout changed accordingly.
- The base install now covers `msinfo`, columns, `subset`, flags, `flagstats`
  and diagnostics on `numpy` + `python-casacore` + `click` alone. Extras are
  `plots`, `average`, `msv4`, `xarray-ms`, `convert`.
- Python ≥ 3.11 (was ≥ 3.8).
- casacore's "Successful readonly open of..." banner is suppressed, so stdout
  stays clean for piped JSON.
- `casacore.measures` is imported lazily, cutting package import time.

### Removed

- The 1.x aliases deprecated in 2.0, as announced: the `MSUtils` package, the
  `msutils.msutils` submodule, `msutils.flag_stats` and `msutils.ClassESW`.
  Use `msutils.<function>` and `msutils.flagstats`.
- `msutils.weights` (`MSNoise`, `MEERKAT_SEFD`). Estimating weights by fitting
  an SEFD profile is data processing, not an everyday MS operation, and it sat
  outside what this package is for. It also carried two of the audited bugs
  (`estimate_weights(plot_stats=False)` raised `UnboundLocalError`, and
  `write_toms()` leaked a casacore table handle per spectral window). Pin
  `msutils<3` if you depend on it. Dropping it also removed the `scipy`
  dependency from the `plots` extra.
- `flagstats.wgs84_to_ecef()`, an internal helper that had leaked into the
  public API and interpreted its documented degrees as radians. Use
  `msutils.info.geodetic_to_itrf()` / `itrf_to_geodetic()`.

### Testing

The suite builds its own Measurement Sets with `python-casacore`
(`tests/msfactory.py`), replacing the heavy git-installed `simms` dependency.
Previously the MS-backed tests skipped whenever `simms` was absent — including
in CI — so most of the suite was not actually running. It now runs everywhere:
208 tests with all extras installed, 160 on a bare install.

## 2.0.0

- Renamed the package to lowercase `msutils`; flattened the public API onto
  the package root; renamed `flag_stats` → `flagstats` and `ClassESW` →
  `weights`; added the click CLI; moved to the modern `casacore` namespace and
  a `src/` layout; removed `imp_plotter` and `prep()`.
