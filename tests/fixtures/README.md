# Reference fixtures

Every subdirectory holds one reference case in two files.

## `meta.json`

| field | meaning |
|---|---|
| `source` | code that produced the data (`kadanoffbaym`, `feynman`, `nqist`, `pomerol`, `pyed`) |
| `version` | version or commit of the source |
| `hamiltonian` | description of the case |
| `mode_order` | factor identifiers in the mode order of the source |
| `beta` | inverse temperature |
| `frequencies` | Matsubara or real frequencies of the frequency-domain arrays |
| `conventions` | the conventions the source uses, as `name -> text` |
| `atol`, `rtol` | tolerance of the comparison: `|a - b| <= atol + rtol |b|` |

## `data.json`

A JSON object mapping an array name to its values. Real arrays are
lists of numbers, complex arrays are lists of `[re, im]` pairs,
matrices are lists of rows. The loader is `tests/common/fixture.rs`.
