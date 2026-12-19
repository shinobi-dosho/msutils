MSv2, MSv4, and reader engines
==============================

:func:`~msutils.msinfo` reads two on-disk formats and returns the same
:class:`~msutils.MSInfo` for both, so code written against one works against
the other.

.. code-block:: python

    msutils.msinfo("obs.ms")                          # MSv2, via casacore/TaQL
    msutils.msinfo("obs.zarr")                        # MSv4, via xarray + zarr
    msutils.msinfo("obs.ms", engine="xarray-ms")      # MSv2 through the MSv4 schema

The two formats are shaped very differently. An MSv2 is a casacore table: rows,
each carrying one visibility spectrum, with subtables hanging off it. An MSv4
*processing set* is a collection of xarray datasets, one per partition, already
split so that a partition holds a single spectral window, polarization setup
and field — there are no rows at all, just an n-dimensional
``(time, baseline, frequency, polarization)`` array.

Folding the second back into the shared model means two conversions worth
knowing about:

**Time.** The MSv4 schema stores unix epoch seconds; MSv2 and this model use
MJD seconds. The reader converts on the way in, so ``start_utc`` agrees
whichever format the data came from.

**Rows.** ``MSInfo.nrows`` for an MSv4 is the equivalent MSv2 row count —
``time × baseline`` summed over partitions. An MSv4 has no rows of its own.

Engines
-------

``_msv4.py`` reads the MSv4 *schema*, not one particular library's output,
because three different sources produce the same tree:

``zarr``
    A stored processing set, opened with plain xarray. This is why *reading*
    MSv4 needs only ``msutils[msv4]`` — xradio is required to *write* a
    processing set, not to read one.

``xradio``
    xradio's own ``open_processing_set``. Handles cloud stores and netcdf, so
    it is the fallback when plain zarr cannot open the path.

``xarray-ms``
    An MSv2 on disk, presented through the MSv4 schema with no conversion
    step. Useful when you want the n-dimensional view of an MS you already
    have.

Why casacore stays the MSv2 default
-----------------------------------

``engine="casacore"`` — TaQL aggregation — is the default for MSv2 for three
reasons, in increasing order of importance:

1. It needs nothing beyond the base install.
2. It is several times faster for metadata: 0.37 s against 1.01 s on a
   595k-row MS.
3. **It opens Measurement Sets that stricter readers reject.** xarray-ms
   refuses an MS whose ``FEED`` subtable does not cover the antennas in use,
   which is a reasonable stance for a data reader and a bad one for a
   diagnostic tool. The malformed MS is exactly the one you need to inspect,
   and :func:`~msutils.check` exists to tell you what is wrong with it.

Converting
----------

.. code-block:: console

    $ msutils convert obs.ms obs.zarr

:func:`msutils.convert.to_msv4` wraps xradio's conversion (the ``convert``
extra), validates its arguments, refuses to clobber an existing output, and
returns an :class:`~msutils.MSInfo` for the result so the output can be
inspected with the same code as the input.

Visibilities are stored in chunks of at most about 0.25 GiB. xradio's own
default is one chunk per partition, which for a long observation passes the
2 GiB that :func:`msutils.logical_id` and native preservation accept. Pass
``main_chunksize`` to ``to_msv4`` to choose otherwise. Chunking does not affect
the logical ID.

Chunks do not limit the memory conversion needs, because xradio loads each
partition whole. For a large MS, split it further, for example by scan::

    $ msutils convert obs.ms obs.zarr --partition SCAN_NUMBER

Materialising MSv2
-------------------

.. code-block:: console

    $ msutils materialize obs.zarr obs.ms

``to_msv2(msv4, outpath)`` (the ``materialize`` extra) writes an MSv2 from the
MSv4 arrays. It reads processing sets exported by xradio or by xarray-ms, and
needs neither installed.

* **Visibilities.** The ``base``, ``corrected`` and ``model`` data groups
  become ``DATA``, ``CORRECTED_DATA`` and ``MODEL_DATA``. Any other group is
  refused, as is a group with its own flags, weights, UVW or field, because an
  MSv2 row has only one of each.
* **Weights.** MSv4 weights become ``WEIGHT_SPECTRUM``. ``WEIGHT`` is their
  mean over the channels where they are finite, and ``SIGMA`` is
  ``1/sqrt(WEIGHT)``, or zero where the weight is zero.
* **Ids.** MSv4 has no row ids, so subtable rows are rebuilt from content and
  numbered in observing order. Rows are shared only when all their values are
  equal. Ids may therefore differ from the original MSv2's, and subtable rows
  no visibility refers to are gone.
* **Missing rows.** MSv4 stores a full time by baseline grid, and both
  exporters pad the rows an MSv2 did not have with NaN. Samples whose ``UVW``,
  ``TIME_CENTROID`` and ``EFFECTIVE_INTEGRATION_TIME`` are all NaN are padding
  and are not written, whatever their flags, weights or visibilities. If only
  some of the three are NaN, the row is real and is kept. ``NaN`` ``UVW`` in a
  tree without the other two is refused, because the two cases cannot be told
  apart.
* **Mixed integration times.** A partition whose export marks its integration
  time as mixed is refused for now.

The table is written to a private directory beside ``outpath``, every ``MAIN``
value is read back with python-casacore, and the table is then renamed into
place. A refusal or failure leaves an existing ``outpath`` as it was, even with
``overwrite``, so there must be room for both tables.

Other content, such as pointing, weather and custom columns, is left out and
named in a logged warning. What the *export* dropped cannot be recovered
either. xradio, for instance, adds an index to field and spectral window names,
records one channel width and one integration time per partition, and drops
custom columns.

For exact native restoration, capture a preservation bundle while the source
MSv2 still exists, then keep it with the exported Zarr state::

    from msutils import (capture_native_preservation, native_logical_id, to_msv2,
                         verify_native_preservation)

    capture_native_preservation("source.ms", "state.zarr", "state.native")
    to_msv2("state.zarr", "restored.ms", fidelity="exact-native-v1",
             preservation="state.native")

    # Re-validate the restored MS against the state it came from.
    ids = verify_native_preservation("state.zarr", "state.native")
    assert native_logical_id("restored.ms") == ids.native_logical_id

This opt-in path uses ``msutils[exact-native]`` (arcae 0.5.9). Its versioned
bundle (schema ``msutils-native-preservation/v3``) contains typed descriptors,
managers, keywords, subtable relationships and row counts in a manifest, and
the fixed-shape native cells as a Zarr v3 payload in their exact casacore
types. Native cells are preserved in full, so the
bundle can be large. The exact writer restores those bundle payloads; it does
not read the MSv4 visibility arrays into the target. It binds the Zarr tree by
its logical ID (:func:`msutils.logical_id`), so lossless rechunking or
recompression of either tree keeps the bundle valid, but this API does not
prove that the tree was exported from the captured MSv2. Callers must
establish that provenance during export. The bundle and Zarr together are the
reusable state; a Zarr hierarchy alone is insufficient for exact native
restoration. :func:`msutils.native_logical_id` gives the native MS's own
identity, which the bundle records and a restored MS reproduces; see
:doc:`reconstruction` and :doc:`logical_identity`.

Capture and verification read every defined cell, in row ranges through
``getcol``, and capture also inventories and hashes the source tree before
and after reading it. Both runtime and bundle size therefore scale with the
complete native MS, not just its metadata; plan capacity and storage before
using this mode on a large MS.

The exact mode accepts fixed-shape columns whose cells are all defined or all
undefined, including uniformly defined zero-length cells. It preserves the
native dtype of typed empty keyword arrays and the type of scalar keywords. A
bare empty keyword list is accepted only when native TaQL confirms a string
array; ambiguous numeric lists refuse. Record columns such as
``SOURCE.SOURCE_MODEL`` are accepted, with their nested field names and order,
scalar types, array dtypes and shapes, and exact values. casacore reports every
record cell as defined and reads an unwritten one as the empty record ``{}``,
so the two are preserved alike. A ``uChar`` inside a record, or a record with
fields named both ``shape`` and ``array``, refuses, because python-casacore
cannot write it back unchanged. Mixed definedness, ragged cells, external table
references and managers outside Standard, Incremental, TiledColumn and
TiledShape refuse with a structured ``NativePreservationRefusal`` identifying
the table, column and row, and the field path inside a record, where possible.
The baseline experiment's mixed-definedness ``CUSTOM_VARIABLE`` still refuses.
References must belong to the subtables named by the MAIN table. Table, column
and keyword names must be identifiers (letters, digits and underscores,
starting with a letter or underscore). Typed metadata arrays are limited to 64
MiB and eight dimensions. One record cell holds about 48 MiB of array data at
most; see :doc:`reconstruction`. This profile does not discover nested
referenced tables. A future native-cell adapter can widen that boundary.

Reconstruction writes to a private sibling, reopens every table with
python-casacore, checks native descriptors, keywords, managers, definedness
and cell bytes, and publishes a new destination with an atomic no-replace
rename. Any failure removes the private candidate. Exact mode refuses an
existing output even if ``overwrite=True`` was supplied; mapped mode keeps
its existing overwrite behavior. The mapped ``weight_spectrum`` and
``rowchunk`` options are not accepted in exact mode. Atomic no-replace
publication currently requires Linux ``renameat2`` with
``RENAME_NOREPLACE`` support; unsupported systems refuse before publishing.

Existing ``fixed-shape-defined-or-empty/v1`` content keeps its native ID and
manager comparison: only ``StandardStMan.SPEC.IndexLength`` is excluded from
the raw ``getdminfo()`` record. Sources using newly supported
first-axis-empty keyword arrays, zero-length cells or tiled managers use
profile and native model v2. An array with shape ``(2, 0)`` was already
accepted by v1 and keeps its v1 ID. Any record column selects profile and
native model v3, which msutils 3.2.0 and earlier refuse.
Models v2 and v3 compare manager type, name, column bindings and declared
settings, including bucket size, cache configuration and ``DEFAULTTILESHAPE``.
They exclude outer ``SEQNR`` and physical fields casacore regenerates: Standard
``IndexLength``, tiled ``HYPERCUBES`` and nested ``SEQNR``, and TiledShape
``IndexSize``. The bundle retains the complete raw manager record as evidence
and for target creation. Casacore may choose different actual tile shapes;
byte-for-byte table-file fidelity is outside this data-only profile. See
:doc:`reconstruction` for the version boundary.
