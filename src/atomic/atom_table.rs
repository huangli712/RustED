//
// Project : RustED (风荷)
// File    : src/atomic/atom_table.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : embedded EDRIXS atomic data table (Slater integrals and edges)
//
// Source
// ------
// EDRIXS 0.4.0, the package `edrixs.atom_data`, the files
// `edrixs/atom_data/<Symbol>.json`:
//
//     https://github.com/anx_vm/edrixs
//
// EDRIXS is free software under the GNU General Public License as
// published by the Free Software Foundation, either version 3 of the
// License or (at your option) any later version, as its metadata states.
// RustED is under the same license.
//
// The numbers are those of the Cowan code (rcn31): relativistic
// Hartree-Fock values of the free ions, in eV.
//
// Format
// ------
// The record of an element, its configurations and its edges, a line
// each:
//
//     element Ni
//     data 3d8 0.0 12.234 7.598 | 0.083
//     edge L3 852.7 | 0.55
//
// A line `data` holds the key of a configuration, its `slater` list, a
// bar and its `soc` list, as the file holds them: the zeros EDRIXS pads
// on the right are not written. A line `edge` holds the name of an edge,
// its `ene`, a bar and its `gamma`: one number each, or two for a merged
// edge such as `L23`, which holds `L2` then `L3`. Two edges, `O45` of
// `U` and of `Pu`, hold two energies and one width. Every entry of the
// files is kept.
//
// Check
// -----
// The table was written from these files by a script over the package
// `edrixs.atom_data`, since removed from the repository. A second run of
// the script read the table back and compared it with the files value by
// value; on 2026-12-09 it reported `0 differences` over 62 elements,
// 11,876 configurations and 1,411 edges.
//

/// The table of atomic data from EDRIXS, the lines of the file
/// `atom_table.txt` beside this source, read by
/// `src/atomic/atom_data.rs`.
pub(super) const TEXT: &str = include_str!("atom_table.txt");
