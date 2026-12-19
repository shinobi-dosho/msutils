Installation
============

msutils requires Python 3.11 or newer. ``python-casacore`` is pulled in
automatically — its wheels bundle the casacore libraries, so there is nothing
to build.

.. code-block:: console

    $ pip install msutils

That base install covers :func:`~msutils.msinfo`, every column operation,
:func:`~msutils.subset`, flag versions, :func:`~msutils.flagstats` and the
diagnostics — everything that runs on casacore and TaQL — plus the
``gainutils`` operations on CASA calibration tables.

Optional extras
---------------

Heavier stacks are opt-in, and each is imported only by the function that
needs it:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Extra
     - Brings in
     - Enables
   * - ``plots``
     - matplotlib
     - PNG summary plots for :func:`~msutils.flagstats`
   * - ``average``
     - codex-africanus
     - :func:`~msutils.average`
   * - ``gains``
     - xarray, zarr (as ``msv4``)
     - reading and writing QuartiCal gain stores in :mod:`msutils.gains`;
       CASA caltables need only the base install
   * - ``msv4``
     - xarray, zarr (3.1 or newer)
     - reading MSv4 processing sets; :func:`~msutils.logical_id`
   * - ``xarray-ms``
     - xarray-ms
     - reading an MSv2 through the MSv4 schema
   * - ``reconstruction``
     - arcae 0.5.9
     - running the experimental MSv2 reconstruction capability probes
   * - ``convert``
     - xradio
     - writing MSv2 → MSv4
   * - ``materialize``
     - arcae (0.5.9 or newer), xarray, zarr
     - writing MSv4 → MSv2 with :func:`~msutils.to_msv2`
   * - ``exact-native``
     - arcae 0.5.9, xarray, zarr
     - bounded exact-native MSv4/Zarr → MSv2 restoration with a v2 preservation
       bundle

.. code-block:: console

    $ pip install "msutils[plots]"
    $ pip install "msutils[all]"        # everything

Note that *reading* MSv4 needs only ``msv4`` (xarray + zarr); xradio is
required just to *write* a processing set. :func:`~msutils.logical_id` needs
the ``msv4`` extra, while :func:`~msutils.native_logical_id` works on the base
install.

From source
-----------

.. code-block:: console

    $ git clone https://github.com/shinobi-dosho/msutils.git
    $ cd msutils
    $ uv sync --all-extras --group dev
    $ uv run pytest

See :doc:`contributing` for the full development setup.
