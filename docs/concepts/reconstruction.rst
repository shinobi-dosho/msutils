MSv2 reconstruction
====================

``msutils`` exposes mapped MSv4-to-MSv2 materialisation and an opt-in,
bounded exact-native profile. The earlier executable probes against arcae
0.5.9 remain capability evidence for the longer-term writer. They establish
which native table operations can support the reconstruction design in
`issue #47 <https://github.com/shinobi-dosho/msutils/issues/47>`_, and which
cases must still refuse.

The intended capability is deliberately narrower than a generic format
conversion:

.. code-block:: text

   native MSv2
       -> normalized MSv4/Zarr + a versioned native-preservation manifest
       -> fresh native MSv2

Only an unmodified bundle produced by the matching exporter is in the first
profile.  The preservation manifest is required because normalized MSv4 does
not retain all native row identities, columns, cell states, descriptors and
subtable relationships.

Pinned probe environment
------------------------

The Phase 0 tests are in ``tests/test_arcae_reconstruction_probes.py`` and run
when the ``reconstruction`` extra is installed:

.. code-block:: console

   $ uv sync --extra reconstruction --group dev
   $ uv run --extra reconstruction pytest -q \
       tests/test_arcae_reconstruction_probes.py -rxX

The compatibility baseline is:

* arcae 0.5.9 (``f4713756c2519a317ac76540ddef4da827f4c73f``);
* Python 3.11–3.13, matching the project test matrix;
* local directory-backed Measurement Sets.

Capability matrix
-----------------

``supported`` means the pinned executable probe demonstrates the primitive;
it does not by itself broaden the public exact-native profile. ``gated`` means
that profile must refuse the case until a later probe and implementation
demonstrate it.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Capability
     - Status
     - Evidence or boundary
   * - Fresh MAIN creation
     - supported
     - ``Table.ms_from_descriptor`` creates MAIN and the required default
       subtables.
   * - Optional subtable creation
     - supported
     - A WEATHER table can be created, linked and reopened through ``::``.
   * - Bounded row allocation
     - supported
     - Repeated positive ``addrows`` calls preserve the requested row count.
   * - One-call allocation above a C ``int``
     - gated
     - The pinned Cython binding converts the count to ``int``; reconstruction
       must split larger counts into bounded calls.
   * - Indexed scalar and fixed-shape writes
     - supported
     - Non-contiguous row selections round-trip without changing destination
       row order.
   * - Boolean, string, complex and special floats
     - supported
     - Value and descriptor probes cover flags, scalar strings, complex64
       data, signed zero, NaN and infinities. Arcae 0.5.9 exposes a native
       BOOLEAN column to NumPy as ``uint8`` rather than ``bool``.
   * - Explicit descriptors and data managers
     - supported
     - Fixed-shape tiled columns reopen with their declared descriptors and
       manager group.
   * - Bounded storage-manager cache request
     - supported
     - Fresh creation accepts the pinned ``cache_size`` API while performing
       fixed-shape writes.
   * - Detecting undefined variable-shape cells
     - supported for refusal
     - ``row_shapes`` reports the undefined cell as null, so the first profile
       can reject it without reading fabricated data.
   * - Reconstructing undefined or ragged cells
     - gated
     - ``putcol`` accepts rectangular NumPy arrays; there is no general
       null-aware/ragged writer in the pinned API.
   * - Zero-length array cells
     - supported in exact-native profile v2
     - Uniformly defined zero-length cells keep their native type, shape and
       definedness. Bounded casacore cell writes handle this case.
   * - Empty typed keyword arrays
     - supported in exact-native profile v2
     - python-casacore's typed empty arrays retain their native dtype and
       shape. A bare empty list is accepted only when TaQL confirms a string
       keyword; TaQL promotes narrow numeric types, so an ambiguous numeric
       list refuses. Arcae's JSON descriptors cannot carry an empty array:
       ``ms_descriptor`` omits it and table creation refuses one, so
       python-casacore writes these keywords.
   * - Scalar keyword types
     - supported in bundle schema v3
     - Numeric scalar keywords of tables and columns, also inside records, keep
       their casacore type, such as ``Float`` for ``MS_VERSION``. See `Types of
       scalar keywords`_.
   * - Record-valued columns
     - supported in exact-native profile v3
     - Scalar record columns such as ``SOURCE.SOURCE_MODEL`` keep their nested
       fields and scalar types. Arcae 0.5.9 cannot read or write record
       cells, so casacore writes them.
   * - Relocating a staged MS with linked optional subtables
     - supported
     - After a parent-directory rename, the optional-subtable keyword resolves
       to the published path and the table reopens through ``::``.
   * - Arbitrary source data-manager records
     - gated
     - Standard, Incremental, TiledColumn and TiledShape managers are
       supported. Virtual and plugin-specific managers remain refused.

The strict expected-failure probes are intentional capability sentinels.  An
unexpected pass fails the suite so that the matrix and reconstruction boundary
must be reviewed rather than silently becoming broader.

Exact-native bundle (schema v2)
-------------------------------

:func:`~msutils.capture_native_preservation` writes a new directory holding
exactly two entries:

.. code-block:: text

   <bundle>/
     manifest.json        descriptors, info, managers, keywords, references,
                          column records and the three logical IDs
     native.zarr/         Zarr v3: one group per table, one array per defined column
       MAIN/DATA/...
       ANTENNA/...        a group even when the table has no rows

Nothing else may sit inside the bundle; keep sidecars next to it. Each
defined column is one array of shape ``[rows, *cell_shape]`` in the column's
own casacore type:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - casacore ``valueType``
     - Payload ``data_type``
     - Note
   * - ``boolean``
     - ``bool``
     - never widened to bytes
   * - ``uchar``
     - ``uint8``
     - python-casacore reads it as ``uint16``; capture narrows it, refusing a
       value above 255 (``cell-dtype``)
   * - ``short``, ``int``, ``uint``, ``int64``
     - ``int16``, ``int32``, ``uint32``, ``int64``
     -
   * - ``float``, ``double``
     - ``float32``, ``float64``
     - NaN payloads and signed zeros kept bit for bit
   * - ``complex``, ``dcomplex``
     - ``complex64``, ``complex128``
     - written with ``write_empty_chunks`` so signed zeros survive
   * - ``string``
     - ``string`` (``vlen-utf8``)
     - variable length, including embedded NULs
   * - ``record``
     - ``string`` (``vlen-utf8``)
     - canonical typed text, one string per row; see `Record columns`_
   * - anything else
     - --
     - refused before any cell is read (``column-type``)

An undefined column has no array, only its manifest record; a table with no
rows is an empty group. Payload arrays carry no attributes or dimension
names -- the manifest is the only authority for metadata. ``block_rows`` is
now just the payload's chunking: ``None`` (the default) sizes chunks to about
64 MiB decoded (4096 rows for strings), and a chunk above 2 GiB decoded is
refused with ``chunk-size``. A chunk of records holds at most 32 rows, whatever
``block_rows`` says. Capture reads cells in row ranges with
``getcol``, finds definedness with one TaQL ``ISDEFINED`` query per table,
checks shape uniformity with ``getcolshapestring``, and reads the staged
payload back and compares its digests with those streamed from casacore
before it publishes anything (``payload-readback``).

Record columns
~~~~~~~~~~~~~~

A record column holds a nested set of named fields in each row. CASA stores a
calibrator's component list this way, in ``SOURCE.SOURCE_MODEL``. The payload
holds one string per row: JSON that lists the fields in casacore's order, each
in a typed envelope. The native logical ID is computed from the same strings.

These are preserved, and a change to any of them changes the ID: field names
(including case) and field order, nesting, the casacore type of every scalar
(``Bool``, ``Short``, ``Int``, ``uInt``, ``Int64``, ``Float``, ``Double``,
``Complex``, ``DComplex`` or ``String``), the dtype and shape of every array,
and every value bit for bit.

There is one exception. python-casacore turns a signalling NaN in a ``Float``
or ``Complex`` scalar into the quiet NaN with the same sign and payload as it
reads the record, so capture cannot see the difference: both give the same ID,
and the quiet one is restored. Arrays and the wider scalars keep signalling
NaNs exactly.

python-casacore reads every integer in a record as ``int`` and every ``Float``
as ``float``, and would write them back as ``Int64`` and ``Double``. The stored
types come instead from casacore's printed form of the record
(``table.toascii``), which capture checks field by field against the values it
read. If the two disagree anywhere, capture refuses with ``record-type``.

**casacore reports every record cell as defined.** A cell that was never
written reads as the empty record ``{}`` (under IncrementalStMan, as the
previous row's record), so it cannot be told apart from a written one: both
give the same ID and restore to the same content. A record column is undefined
only in a table without rows.

Some records refuse because python-casacore cannot write them back unchanged
or their types cannot be read reliably:

* a ``uChar`` scalar or array, or any type not listed above;
* a record with fields named both ``shape`` and ``array``, which
  python-casacore takes for a string array;
* a NUL in a field name or string, text that is not UTF-8, or a line feed
  inside an element of a string array (one in an ordinary string is fine);
* records nested more than 32 deep, or an array of more than eight dimensions;
* a record whose canonical text is above 64 MiB (``record-size``). Numeric and
  boolean arrays are stored in that text as base64, which is a third larger
  than the data, so the effective limit is about 48 MiB of array data in one
  record, counting all its arrays together.

The refusal names the table, column and row. When one nested field is at fault
it also gives that field's path, in both the message and
``NativePreservationRefusal.field``::

    record-value at SOURCE/SOURCE_MODEL/1 field 'cl_0'/'names': string array
    element holds '\n', which cannot be preserved

When the record as a whole is at fault, no field is named and ``field`` is
``()``. That includes a record whose text is too large, even if a single array
makes it so; only an array that is above 64 MiB by itself is refused by name.

Types of scalar keywords
~~~~~~~~~~~~~~~~~~~~~~~~

python-casacore reads a keyword that holds one number as ``int``, ``float`` or
``complex``, and writes those as ``Int64``, ``Double`` and ``DComplex``. msutils
3.2.0 and earlier restored keywords that way, so ``MS_VERSION``, normally a
``Float``, came back as ``Double``.

Capture now takes the stored type of each from casacore's ``SHOW TABLE``, checks
it against the value, and records it in the table's ``keyword_types``. Restoring
writes that type, and verification reads it back (``verify-keyword-types``). A
type that cannot be read or written back, such as ``uChar``, refuses capture
with ``keyword-type``. Planning refuses recorded types that do not fit the
keyword values (``bundle-keyword-types``).

**No logical ID covers these types.** Two Measurement Sets that differ only in
the type of a scalar keyword have the same native logical ID. Covering them
would have changed the ID of practically every Measurement Set. For the same
reason, an ID held independently does not detect a bundle whose recorded types
were edited to others that fit the values.

A schema-v2 bundle has no such record. It still restores, with the widest type
as before, and a logged warning names the keywords affected. Recapture it from
the source MS to keep their types.

Files no table references
~~~~~~~~~~~~~~~~~~~~~~~~~

A bundle holds MAIN and the subtables its keywords reference. An MS directory
can hold more: CASA, for example, leaves ionosphere images there
(``.IGS_TEC.im``). Such files are not part of the MS as casacore reads it. They
are not captured, and no logical ID covers them.

Capture lists them under ``not_preserved`` in the manifest, each with its path,
number of files and size, and logs a warning. Restoring logs it again, because
the new MS will lack them. Copy them separately if you need them. A schema-v2
bundle has no such list, so nothing is reported for it.

Binding by logical identity
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The manifest records three IDs, all ``msutils-logical-hash/v1`` (see
:doc:`logical_identity`):

``msv4.logical_id``
    :func:`~msutils.logical_id` of the MSv4 tree. It is a pairing binding
    only: the exact writer never reads MSv4 values.
``payload.logical_id``
    :func:`~msutils.logical_id` of ``native.zarr``, with one array digest per
    column recorded in the column's ``digest``.
``native_logical_id``
    The logical hash of a versioned virtual tree of the
    native MS: one group per table whose attributes are its rows, descriptor,
    info, canonical storage managers,
    keywords, references and column records, and one array per defined
    column. :func:`~msutils.native_logical_id` computes it from a live MSv2
    with only the base install, so it is equal for the source at capture, for
    the bundle, and for a faithfully materialised target.

Sources accepted by the original ``fixed-shape-defined-or-empty/v1`` profile
keep their ``msutils-native-model/v1`` IDs and existing schema-v2 bundles
remain readable. Sources with newly supported first-axis-empty keyword arrays
(the shape returned by ``getdesc()`` starts with zero), uniformly defined
zero-length cells, or TiledColumn/TiledShape managers use
``fixed-shape-defined-or-empty/v2`` and ``msutils-native-model/v2``. Any source
with a record column uses ``fixed-shape-defined-or-empty/v3`` and
``msutils-native-model/v3``; v3 compares storage managers as v2 does, and a
source without a record column never selects it. The
manifest pairs the versions, and planning rejects a mismatched pair or one
inconsistent with the content. ``NativePreservationIds`` and
``ReconstructionPlan`` expose both versions.
An empty array of shape ``(2, 0)`` was already accepted by v1 and keeps its
v1 ID; the new profile does not reclassify previously accepted sources.

Models v2 and v3 retain manager type, name, column bindings and declared
settings, including ``DEFAULTTILESHAPE``. They exclude regenerated physical bookkeeping:
outer manager ``SEQNR``, Standard ``IndexLength``, tiled ``HYPERCUBES`` and
nested ``SEQNR``, and TiledShape ``IndexSize``. The bundle keeps the raw source
manager record for creation and provenance. Casacore may rebuild actual tile
shapes or renumber managers, so these IDs cover logical native content and
declared manager settings rather than byte-identical physical layout. Unknown
manager types or fields refuse.

A source may retain an inactive hypercolumn after casacore removes its data
column. The descriptor, including that stale definition, remains part of native
identity. Exact restoration supports the qualified case of one missing data
column in a three-dimensional hypercolumn, without coordinate or ID columns
or surviving manager bindings. It creates a private zero-row table with a
temporary array descriptor, removes that column, and checks exact column order,
typed descriptor and canonical manager identity before adding rows or writing
values. No placeholder values or columns survive. Other orphan forms refuse;
no hypercolumn definitions are discarded or excluded from hashing.

Because the bindings are logical, **either tree may be rechunked,
recompressed, resharded or re-encoded losslessly** (any layout the reading
policy admits) and the pair stays valid. Changing one value, attribute,
keyword or structural detail changes an ID and refuses, except the type of a
scalar keyword (see above).

Planning and restoring recompute everything, in this order:

1. the bundle root and manifest file, the version, the two permitted root
   entries and the manifest structure, none of which read either tree's values;
2. the MSv4 tree's reading policy and ID (``zarr-changed``, or ``zarr-empty``
   for a tree without arrays), before the payload because the MSv4 tree is the
   likelier of the two to have changed since capture;
3. the payload's reading policy and exact structure (``payload-structure``);
4. every payload column digest (``payload-changed``), then the payload and
   native IDs (``bundle-integrity``);
5. that every payload record decodes to one the writer can restore
   (``payload-record``).

:func:`~msutils.verify_native_preservation` runs exactly these checks without
writing anything and returns the three IDs.

Verification then compares the target's cells with the digests *planned*
from the payload, not with a fresh read of it, so a payload modified between
planning and writing is refused (``verify-payload-changed``), and a differing
cell is named by table, column and row (``verify-cell``), and for a record by
the first differing field as well. The target's own
native logical ID must equal the bundle's (``verify-native-id``), a final
guard against the structural checks and the native model drifting apart.

New and renamed refusal codes: ``bundle-version``, ``bundle-extra-entry``,
``payload-structure``, ``payload-changed``, ``payload-readback``,
``bundle-integrity``, ``column-type``, ``chunk-size`` (was ``block-size``),
``verify-payload-changed``, ``verify-native-id``, and every ``zarr-*`` code
of the reading policy, prefixed ``msv4:`` or ``payload:`` in the reason.
``zarr-changed`` now means the MSv4 tree's *logical* content changed.
Record columns add ``record-read``, ``record-type``, ``record-value``,
``record-size`` and ``payload-record``. Scalar keyword types add
``keyword-type``, ``bundle-keyword-types`` and ``verify-keyword-types``.

Cost
~~~~

Planning reads the whole payload once, its record columns a second time to
decode them, and the whole MSv4 tree once. The
writer reads the payload again. On success, verification reads the target
once. Only when a column's digest mismatches does it read more: it re-reads
that column of the payload to tell a payload changed after planning from a
bad write, and then streams that column of both the target and the payload
again to name the first differing row. Capture and
:func:`~msutils.native_logical_id` hold read locks while hashing every file
of the source MS twice (before and after, to detect concurrent writers) and
reading every defined cell once.

A record column is read one row at a time, for definedness and again for
content, and casacore's printed form of up to 32 rows at a time goes through a
private temporary file. Capture, verification and
:func:`~msutils.native_logical_id` therefore need a writable temporary
directory (``TMPDIR``) when an MS has one. This is negligible for a subtable
and slow for a record column in a very large table.

Binding to an independently held ID
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The bundle checks itself: its payload against its manifest, and its native
ID against both. A manifest re-edited *consistently* with a tampered payload
therefore passes, which is outside this integrity check's threat model.
A caller that holds the native logical ID independently -- such as a state
store that recorded it at capture -- should pass it::

    to_msv2("state.zarr", "restored.ms", fidelity="exact-native-v1",
            preservation="state.native",
            expected_native_logical_id=recorded_id)

A mismatch with the bundle's verified ID refuses with ``native-id-mismatch``
before anything is written.

Untrusted bundles
~~~~~~~~~~~~~~~~~

Planning or verifying a bundle, or an MSv4 tree, from an untrusted source
can exhaust memory rather than refuse. A variable-length string chunk
cannot be sized before it is decoded: a small zstd-compressed chunk can
expand into a very large amount of memory. The ceilings on elements per
chunk and on chunk file size do not bound the decoded size of the strings
themselves. See :doc:`logical_identity`.

Bundle versions
~~~~~~~~~~~~~~~

Capture writes schema ``msutils-native-preservation/v3``. Schema v2, written by
msutils 3.1.0 and 3.2.0, lacks the types of scalar keywords and the list of
files not preserved, and is still read.
Those releases refuse a v3 bundle with ``bundle-version``.

Bundles written by pre-release ``main`` (schema
``msutils-native-preservation/v1``: per-block ``.npy`` files bound by a byte
ledger of the Zarr files) are refused with ``bundle-version``; recapture them
from the source MS. Schema v1 was never part of a release. The public
fidelity name remains ``exact-native-v1``. The bundle schema is versioned
separately from the profile/model pair described above, and the two numbers are
unrelated.

Both trees must be Zarr v3. :func:`~msutils.to_msv4` (xradio 1.2) and
xarray-ms exports write Zarr v3 on the supported stack; a Zarr v2 MSv4 tree is
refused with ``zarr-format`` and must be re-exported with ``zarr_format=3``
before a bundle can be bound to it.

Dependency boundary
-------------------

The ``exact-native`` extra pins arcae 0.5.9 for bounded column-value writes.
Schema creation, descriptors, storage managers, table and column keywords,
subtable references and table info still use python-casacore. Arcae 0.5.9 can
create generic tables and set keywords, but its JSON transport drops the type
of an empty keyword array, and it has no table-info setter. Those handles close
before each table is reopened by arcae with one instance and a cache size of
one. Writes select explicit native row indices, process columns serially,
and use bounded row batches. Casacore writes defined zero-element cells and
record cells, which arcae cannot write. Undefined columns remain unwritten. There is
no writer fallback; an untested arcae version refuses with ``arcae-version``.

Capture and mandatory independent read-back verification use python-casacore,
already a base dependency of ``msutils``. The payload and the logical IDs of
Zarr trees need zarr from the ``msv4`` extra (``zarr>=3.1``), which
``exact-native`` includes. :func:`~msutils.native_logical_id` needs only the
base install. The reconstruction plan and preservation bundle remain
backend-neutral. Exact restoration does not import dask-ms or depend on an
xarray-ms semantic writer. The fidelity/profile, schema and native model
versions and logical IDs are unchanged by this backend migration.

The separate ``reconstruction`` extra uses the same arcae pin for the Phase 0
capability probes above. The restoration gate additionally exercises every
accepted type in scalar, fixed-array and uniform variable-array columns,
including integer extrema, signed zeros, NaN payloads, Unicode and embedded
NUL strings, with independent bytewise casacore read-back.

dask-ms 0.3 alpha assessment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before the direct arcae migration, for
`issue #55 <https://github.com/shinobi-dosho/msutils/issues/55>`_, the existing
restoration checks were also run against dask-ms 0.3.0a1, arcae
0.4.0a14 and rarg-python-patterns 0.0.5 on Python 3.13. The experiment used an
isolated package overlay and temporarily bypassed ``DaskMsWriter``'s version
check; the writer at the time refused every version except 0.2.32.

Eight of the nine selected checks passed with the alpha's default settings.
The final check failed opening a FEED table with ``Too many open files``.
Repeating in a fresh process with
``daskms.config.config.set({"casa.ninstances": 1})`` passed all nine: exact
round-trip identity, row order across batches, restoration after hiding the
source, the bitwise dtype matrix, lossless relayout of either Zarr tree,
post-planning payload changes and verification's first-differing-row report.
This demonstrates compatibility of the exercised writes when table-instance
concurrency is bounded; it does not establish support for the new backend.

That assessment kept the pin unchanged. The alpha requires
``arcae>=0.4.0a14,<0.5``, which conflicts with the independent
``reconstruction`` probe's pin, 0.5.4 at the time.
It identified the dependency conflict and unbounded table handles as
migration constraints. ``msutils`` already declares python-casacore directly
and requires Python 3.11 or later. The assessed writer used the public
``xds_to_table`` API, with no dependency on ``TableProxy`` or the removed
dask-ms modules, and the native payload uses zarr directly rather than
dask-ms's Zarr storage layer.
