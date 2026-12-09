API reference
=============

Generated from the source docstrings. See :doc:`../concepts/formats` and
:doc:`../concepts/performance` for the design behind these modules.

Top-level package
-----------------

Everything below is re-exported on the package root, so
``msutils.msinfo(...)`` and ``msutils.info.msinfo(...)`` are the same
function. The sections that follow document each definition once, at the
module that defines it.

.. automodule:: msutils

Metadata
--------

.. automodule:: msutils.info
   :members: msinfo, detect_format

.. automodule:: msutils.info._model
   :members: MSInfo, Observation, Field, Scan, SpectralWindow, Polarization,
             DataDescription, Antenna, Column, Registry

Readers
~~~~~~~

.. automodule:: msutils.info._msv2
   :members: read, LEVELS

.. automodule:: msutils.info._msv4
   :members: read, ENGINES

Column operations
-----------------

.. automodule:: msutils._ms
   :members: addcol, delcol, renamecol, copycol, sumcols, addnoise,
             compute_vis_noise, verify_antpos

Subsetting and averaging
------------------------

.. automodule:: msutils.subset
   :members: subset, average

Flags
-----

.. automodule:: msutils.flagstats
   :members: flagstats, FlagStats, FlagCount, save_statistics, plot_statistics

.. automodule:: msutils.flags
   :members: flag_backup, flag_restore, flag_versions, flag_delete, FlagVersion

Diagnostics
-----------

.. automodule:: msutils.diagnostics
   :members: du, check, taql, DiskUsage, StorageGroup, CheckReport

Format conversion
-----------------

.. automodule:: msutils.convert
   :members: to_msv4, to_msv2, PARTITION_KEYS

Exact-native preservation and logical identity
----------------------------------------------

See :doc:`../concepts/reconstruction` and :doc:`../concepts/logical_identity`.

.. autofunction:: msutils.convert.capture_native_preservation

.. autofunction:: msutils.convert.native_logical_id

.. autofunction:: msutils.convert.verify_native_preservation

.. autoclass:: msutils._native_preservation.NativePreservationIds

.. autoclass:: msutils._native_preservation.NativePreservationRefusal

.. automodule:: msutils.logical
   :members: logical_id, LogicalIdRefusal, LOGICAL_HASH, BLOCK_ELEMENTS

Calibration gains
-----------------

``msutils.gains`` is imported on its own (``import msutils.gains as gains``) and
is not re-exported on the package root. See :doc:`../concepts/gains` for the
model and the design of each operation; the ``gainutils`` console script
mirrors these functions.

.. automodule:: msutils.gains

Reading and writing
~~~~~~~~~~~~~~~~~~~

.. autofunction:: msutils.gains._io.read_gains

.. autofunction:: msutils.gains._io.write_gains

.. autofunction:: msutils.gains._io.detect_format

.. autofunction:: msutils.gains._quartical.quartical_terms

The model
~~~~~~~~~

.. autoclass:: msutils.gains._model.GainTable
   :members: fields, spws, resolve_field, select, map

.. autoclass:: msutils.gains._model.GainBlock
   :members: shape, key, parameterised, masked, masked_params, with_gains,
             with_params

.. autodata:: msutils.gains._model.AXES

.. autodata:: msutils.gains._stats.STATISTICS

Flux-density bootstrap
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: msutils.gains.fluxscale.fluxscale

.. autoclass:: msutils.gains.fluxscale.FluxscaleResult
   :members: flux_jy, to_dict, render, save

.. autoclass:: msutils.gains.fluxscale.FluxDensity
   :members: render

Normalisation
~~~~~~~~~~~~~

.. autofunction:: msutils.gains.normalise.normalise

.. autoclass:: msutils.gains.normalise.NormaliseResult
   :members: to_dict, render, save

.. autoclass:: msutils.gains.normalise.NormalisedBlock

.. autodata:: msutils.gains.normalise.AXIS_CHOICES

.. autodata:: msutils.gains.normalise.SCOPES

Smoothing
~~~~~~~~~

.. autofunction:: msutils.gains.smooth.smooth

.. autoclass:: msutils.gains.smooth.SmoothResult
   :members: to_dict, render, save

.. autoclass:: msutils.gains.smooth.SmoothedBlock

.. autodata:: msutils.gains.smooth.KERNELS

Deprecated
----------

.. automodule:: msutils._compat
   :members: summary
