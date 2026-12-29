//
// Project : RustED (风荷)
// File    : src/testing/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the helpers of the unit tests by topic: spaces, fixtures,
//           closeness checks, operators, models, states and spectra,
//           reference values and the replay of the thermal enumeration
//
mod actions;
mod allocations;
mod close;
mod fixtures;
mod models;
mod operators;
mod reference;
mod replay;
mod space;
mod states;

pub(crate) use actions::{action_of_matrix, action_within, general_action, hermitian_action};

pub(crate) use allocations::{Allocations, Stage};
pub(crate) use allocations::{allocations, forget_allocations, note};

pub(crate) use close::{
    agree, agree_complex, agree_real, assert_close, assert_vectors_close, close, close_loosely,
    deviation, matrices_agree, near, strong, values_close, within_relative,
};

pub(crate) use fixtures::{along, entry, list, number, numbers, table, tables, text};

pub(crate) use models::{
    atom, chain, coherent_levels, empty_level, flux_ring, hubbard, hubbard_ring, images, ion,
    mixed, pairs, quarter_level, reversal, ring_particle_hole, ring_symmetries, ring_translation,
    spinless, square, structured, symmetries_of, translations, trap,
};

pub(crate) use operators::{
    absorption, adjoint, applied, column, dense_block, dense_lowest, diagonal, diagonal_of,
    diagonal_of_sparse, diagonal_product, eigenvalues, excitation, hermiticity, hopping,
    mixed_with_boson_operator, number_operator, number_sum, overlap, product, product_by,
    product_with, ring_current, spectral, spin_exchange, splus, sz, total_number,
};

pub(crate) use reference::{
    eta, gauss, hermitian, lehmann, lehmann_sum, matrix_star, none, pair, random, reproduces, star,
    supported,
};

pub(crate) use replay::{against_replay, replay};

pub(crate) use space::{
    blocks, c, cd, fermions, hubbard_site, mixed_with_boson, modes, sector, sector_of_two, space,
    spin_up_fermions, three,
};

pub(crate) use states::{
    agree_lowest, agree_within, assert_agree, assert_lowest, block_spectrum, dense, dense_spectrum,
    distinct, eigen, fock_blocks, ground_states, hamiltonian_block, held_of, kept, mixed_blocks,
    multiplets_of, number_blocks, ordered_diagonal, random_eigenbases, rotated, sharded_chain,
    sparse, spectra, spectrum, table_bytes, thermal, thermal_states, whole, whole_spectrum,
};
