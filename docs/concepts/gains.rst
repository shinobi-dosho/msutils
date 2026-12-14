Calibration gains
=================

A calibration pipeline produces two things: corrected visibilities, and the
gain solutions that corrected them. :mod:`msutils.gains` (and the
``gainutils`` console script) does for the second what the rest of msutils
does for the first — the everyday operations on what a solver wrote. It does
not *solve* for calibration.

.. code-block:: console

    $ gainutils fluxscale secondary.G0 --reference primary.G0 \
          --transfer-field J0825-5010 --reference-field J0408-6545 \
          -o secondary.G0.fluxscaled --json flux.json
    $ gainutils normalise bandpass.B0 --axis freq -o bandpass.B0.norm
    $ gainutils smooth phase.G1 --time-window 120s -o phase.G1.smooth

``gainutils`` is its own console script rather than an ``msutils`` subcommand
group, because these act on calibration solutions rather than on Measurement
Sets.

One model, many formats
-----------------------

CASA and QuartiCal formats support both reading and writing:

* a **CASA caltable** — row-major, one row per (time, antenna), each row a
  ``(channel, correlation)`` array, with ``FIELD_ID`` and
  ``SPECTRAL_WINDOW_ID`` as columns. Needs nothing beyond the base install.
* a **QuartiCal gain store** — a zarr store, already n-dimensional, one
  dataset per (field, data description) per solution chunk. Needs the
  ``gains`` extra (xarray + zarr).

**DP3 H5Parm** supports reading scalar and diagonal ``amplitude000`` and
``phase000`` soltabs with the ``gains`` extra (h5py). Amplitude and phase are
matched by coordinates and combined into complex gains. A sample is flagged
when either component has an invalid value or a non-positive or non-finite
weight. Direction labels are available as ``GainBlock.direction_name``.
Field and SPW IDs are unset because DP3 stores time and frequency coordinates.

All three fold into one format-neutral model, a
:class:`~msutils.gains._model.GainTable` of
:class:`~msutils.gains._model.GainBlock` s, and every operation is written
against that model alone:

* **A block is dense over** ``(time, freq, antenna, correlation)``, one per
  (field, spectral window, direction). That is QuartiCal's own axis order, so
  its arrays need no transpose; a caltable's rows are folded into it on read
  and put back where they came from on write.
* **A block is a field's whole solution**, never a storage chunk. QuartiCal
  splits one field across datasets by time (normally per scan); these are
  concatenated on read and split back on write. Read them as they sit on disk
  and a two-hour smoothing window silently becomes "whatever one scan held".
* **A missing solution reads back flagged**, not zero, and every reduction
  starts from :meth:`~msutils.gains._model.GainBlock.masked`. A median over
  the raw array folds in flagged solutions and produces a plausible wrong
  number rather than an error.
* **Antennas are matched by name, never by position.** Two tables can order
  antennas differently. Correlations fall back to position when a format
  records no labels (a caltable has no ``CORR_TYPE``), and the result records
  which was used.
* **A parameterised term's parameters are authoritative.** QuartiCal rebuilds
  a parameterised term's gains from its ``params`` on load, so an operation
  that changed the gains alone would be silently discarded. Both arrays are
  carried and written together. What an operation may do with the parameters
  is read off their *names* (``amplitude_XX``, ``delay_YY``), so a new term
  type classifies itself.

Times are MJD seconds and frequencies Hz, as everywhere else in msutils.
Fields are addressed by id or name.

.. code-block:: python

    import msutils.gains as gains

    table = gains.read_gains("primary.G0")          # format detected from disk
    table.format, table.term, table.fields          # ('casa', 'G Jones', (0, 2))
    for block in table.select(field="J0408-6545"):
        block.shape                                 # (n_time, n_freq, n_ant, n_corr)
        abs(block.masked()).mean()                  # flags respected

    gains.quartical_terms("gains.qc")               # ('K', 'G', 'B')
    gains.read_gains("gains.qc", term="G")          # a store holding several needs one
    gains.read_gains("instrument.h5", term="sol000")  # select a DP3 solset by name

Detection uses casacore, Zarr or H5Parm metadata on disk.
:func:`~msutils.gains._io.write_gains` writes supported tables back in their
source format. H5Parm support is read-only.

Rules every operation keeps
---------------------------

**Nothing is written in place.** Every operation takes an ``output`` path and
refuses one that already exists. A half-rewritten caltable is unrecoverable,
and a pipeline that caches on declared outputs cannot see an in-place edit.

**A measurement is a value, not a log line.** Each operation returns a
dataclass report with ``render()``, ``to_dict()`` and ``save()``, and takes
``json_out=`` (``--json`` on the CLI). CASA's tasks write their results to a
logger that pipelines routinely discard, which is how a flux scale ends up
recorded nowhere.

**Median or mean is a choice, and it is recorded.** Anything that collapses
amplitudes goes through one shared reduction, which takes
``statistic="median"`` (the default — one bad scan does not move the answer)
or ``"mean"`` (what reproduces CASA). On a real MeerKAT bootstrap the two
differ by 0.5% — 5.969 Jy against 5.943 Jy, where CASA reported 5.938 Jy —
which is larger than either one's error bar.

Flux-density bootstrap
----------------------

:func:`~msutils.gains.fluxscale.fluxscale` measures a secondary calibrator's
flux density from its gains and a reference calibrator's, then rescales the
secondary's gains to be instrumental.

It rests on one assumption: the antenna gains are, on average, the same for
both calibrators. The reference is solved against a model carrying its true
flux, so its gains are instrumental; the transfer calibrator is solved
against an assumed model (conventionally 1 Jy), and the solver absorbs the
discrepancy into the amplitudes. The flux falls out of a ratio per antenna
and correlation::

    S = (stat|g_transfer| / stat|g_reference|)^2 * S_reference

and the scatter of that ratio across antennas is the uncertainty.

.. code-block:: python

    result = gains.fluxscale(
        "secondary.G0",
        "primary.G0",
        transfer_field="J0825-5010",
        reference_field="J0408-6545",
        output="secondary.G0.fluxscaled",
        json_out="flux.json",
    )
    result.flux_jy                          # one spectral window
    result.fluxes[0].per_antenna            # the failure mode is one bad antenna
    print(result.render())                  # same shape as CASA's listfile

Where it differs from CASA's ``fluxscale``:

* **Two tables, not one.** The reference and transfer are separate inputs;
  CASA forces both into one caltable. The same path twice still works.
* **The output holds the transfer field alone.** CASA's fluxtable carries the
  reference's solutions through too, so applying it without naming a field
  blends two calibrators.
* **The error is the antenna scatter** (standard error over the
  antenna × correlation samples), not a propagated per-solution error. It is
  several times larger than CASA's on the same data, and is not comparable to
  it: it answers "how much do the antennas disagree", which is how a
  bootstrap actually fails.
* There is no spectral fit across spectral windows yet (each is reported on
  its own), and no incremental mode.

Rescaling (passing ``output``) acts on a parameterised term's amplitude
parameters. A term parameterised by phases, delays or TEC describes a gain of
unit modulus, with no amplitude to scale, so rescaling one is refused rather
than producing a store that reads back unchanged.

Normalisation
-------------

:func:`~msutils.gains.normalise.normalise` divides an amplitude scale out of a
set of gains, leaving their shape. Where the overall amplitude sits among a
chain's terms is an artefact of how the solver ran: CASA's sequential chain
leaves a bandpass at unit amplitude because it is solved last, while
QuartiCal's joint solve makes no such promise. Both are self-consistent until
one term is taken out of the set — transferred to another observation, or
used to seed another chain. Normalising puts the scale where you say it goes.

Three knobs, each a real choice:

``statistic``
    ``median`` (default) or ``mean`` (CASA's ``solnorm``).

``axis``
    ``all`` (default) takes out one level per solution set, keeping both time
    and frequency structure. ``freq`` normalises each spectrum to unit
    amplitude and keeps the time variation — bandpass normalisation. ``time``
    does the reverse.

``scope`` — the one with consequences
    * ``antenna`` (default, CASA's behaviour) gives every (antenna,
      correlation) its own factor. It does **not** preserve relative antenna
      amplitudes: those move wholesale into whatever term is applied
      alongside. Right for separating a bandpass's shape from a gain's
      scale.
    * ``block`` uses one factor for the whole block and preserves every
      relative amplitude, removing only the overall level. This is the one to
      use when moving a flux scale between terms.
    * ``correlation`` sits between: one factor per correlation, so relative
      antenna amplitudes survive but the polarisations are levelled
      independently.

.. code-block:: python

    result = gains.normalise("bandpass.B0", axis="freq", output="bandpass.B0.norm")
    result.blocks[0].factor_summary         # the scale that left the table

Phases are never touched. The factors taken out are the point of the report,
not a diagnostic: they are the scale that left this table, and a pipeline
that cannot find them later cannot put them back. A delay-like term has no
amplitude, and normalising one is refused.

Smoothing
---------

:func:`~msutils.gains.smooth.smooth` filters solutions in time and/or
frequency, trading resolution for signal on noisy solutions from short scans
or weak calibrators.

**A phase is never filtered as a number.** It is defined modulo 2π, so a
running mean across a ±π wrap averages values adjacent on the circle and far
apart as numbers, and spikes. Filtering the complex gain avoids that — but
averaging vectors that point different ways shortens them, so a complex
filter alone would quietly rescale everything the solutions are applied to.
``smooth`` therefore takes the direction from the complex filter and the
length from a filter on the amplitude::

    g_smooth = (conv(g) / |conv(g)|) * conv(|g|)

Every convolution is normalised: flagged samples contribute nothing, and each
output is divided by the weight that reached it, so edges and holes need no
special cases.

.. code-block:: python

    result = gains.smooth(
        "phase.G1",
        time_window="120s",           # or a sample count; "5min" also works
        freq_window="8MHz",
        kernel="gaussian",            # window read as the FWHM
        output="phase.G1.smooth",
    )
    result.blocks[0].time_samples     # what "120s" resolved to on this data

* **A window may be physical.** ``"120s"``, ``"5min"``, ``"8MHz"`` are
  converted against each block's own axes, so the same setting means the same
  thing on differently-averaged data. The report records what each resolved
  to in samples.
* **Kernels** are ``boxcar`` and ``gaussian``. There is no median: a complex
  quantity has no ordering, and a median of amplitude and phase separately
  brings back the wrap problem. Reject outliers before smoothing instead.
* **Flags survive by default.** ``fill=True`` (``--fill``) unflags any
  solution whose window contained real data — the general form of CASA's
  ``fillgaps``, for flags that mean "missing" rather than "bad".
* **Parameterised terms** are smoothed on their parameters, each on its own
  terms: a phase parameter through the complex plane, anything else directly.
  A CASA ``K`` table (real delays) is filtered as plain numbers. The gains are
  rebuilt from the smoothed parameters only where that is unambiguous (an
  amplitude is the gain, a phase is its argument); for a delay the operation
  is **refused**, because rebuilding it needs the solver's reference frequency,
  and a wrong one is invisible in the array while adding a per-antenna phase
  to everything it corrects.
