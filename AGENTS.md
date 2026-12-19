# msutils -- agent notes

`msutils` is a library and CLI of everyday Measurement Set operations, plus
`gainutils` for calibration gain tables. It does not calibrate or image.
Read first:

- [`CONTRIBUTING.md`](CONTRIBUTING.md): scope, setup, tests, lint, docs build,
  PR process, commit messages and trailers.
- The module docstring of whatever you change; they carry its design rules
  (`_tables.py`, `info/_model.py`, `info/_msv2.py`, `logical.py`,
  `gains/__init__.py` and the `gains/` modules).
- [`docs/concepts/`](docs/concepts/): `performance.rst` (TaQL aggregation,
  cost levels), `formats.rst` (MSv2/MSv4, engines, conversion),
  `reconstruction.rst`, and `logical_identity.rst` (the normative hash spec).
- [Organisation conventions](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md).
  This file wins where they disagree.

## Core rules

- **Aggregate in TaQL, not in Python.** Main-table metadata comes from one
  `GROUPBY` pass: extend `_AGGREGATES` in `info/_msv2.py` (bulk columns go in
  `_DATA_AGGREGATES`, read only at `level="data"`), never add another pass.
- **Tables go through `_tables.py`** (`open_table`, `query`,
  `closing_table`), which close on exit; `open_table` passes `ack=False`.
  Bind tables as `$1`, never interpolate a path into TaQL.
- **Bulk columns are read and written per `DATA_DESC_ID`, in row chunks.**
  `DATA_DESC_ID` is not `SPECTRAL_WINDOW_ID`; map through `DATA_DESCRIPTION`.
- **The base install stays numpy + python-casacore + click.** Everything
  else is an extra imported inside the function that needs it;
  `tests/test_import.py` enforces this.
- **casacore/TaQL stays the default MSv2 engine.**
- **`MSInfo`** (`info/_model.py`): `Registry` integer keys are ids, not
  positions. Derived values are `@property`s listed in `_derived`, never
  stored. Times are MJD seconds. Bump `SCHEMA_VERSION` on any breaking JSON
  change. Build nothing new on the deprecated `summary()`.
- **Logical identity.** `logical.py` is the only implementation of
  `msutils-logical-hash/v1`. Never update a golden vector in
  `tests/test_logical.py`; a changed ID needs a new algorithm version. The
  reading policy may widen; digest inputs may not. `write_empty_chunks`
  stays `True` in `_PayloadSink`.

## gainutils rules

- Operations are `GainTable -> GainTable` (`GainTable.map`) and never touch
  IO or a format; formats go through `read_gains`/`write_gains`.
- Reductions start from `GainBlock.masked()` and go through
  `_stats.amplitude_statistic`. If an operation needs a different reduction,
  add an argument there, not a copy.
- Never filter a phase as a number. Anything that averages solutions filters
  the complex gain for direction and the amplitude for magnitude, as
  `smooth` does.
- Match antennas by name, never by position.
- A block is a field's whole solution, not a QuartiCal storage chunk.
- For a parameterised term, `params` are authoritative: carry and write
  both. Classify parameters by name (`gains/_params.py`), not by term type.
- Never write in place: take an output path and refuse an existing one.
- Results are dataclasses with `to_dict()`/`save()`, not log lines.

## Repo layout

```
src/msutils/
  info/            msinfo and the MSInfo model (_model, _msv2, _msv4, _render)
  _ms.py           column ops: addcol, delcol, renamecol, copycol, sumcols, addnoise
  subset.py        subset() and average()
  flags.py         flag version backup/restore
  flagstats.py     TaQL flag statistics (+ _flagrender.py, _flagplot.py)
  diagnostics.py   du(), check(), taql()
  convert.py       MSv4 conversion (+ _msv4plan.py, _msv4convert.py, _native_preservation.py)
  logical.py       msutils-logical-hash/v1
  _tables.py       open_table / query / closing_table
  _compat.py       the deprecated summary()
  cli.py           `msutils` console script
  gains/           gainutils: _model, _casa, _quartical, _io, _params, _stats,
                   fluxscale, normalise, smooth; cli.py is `gainutils`
tests/             msfactory.py and gainfactory.py build fixtures;
                   test_regressions.py holds the 2.x audit bugs
```

## Conventions

- **Attribution.** Commits end with `Assisted-by: <LLM> <MODEL>` (e.g.
  `Assisted-by: Claude Opus 5`), replacing any default `Co-authored-by:`
  trailer for the assistant. PR descriptions carry no trailer, badge or
  "Generated with" line.
- **Review against the tree.** Verify a claim that something "doesn't exist"
  or "is unused" against the repo, not just the diff.
