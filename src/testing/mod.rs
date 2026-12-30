//
// Project : RustED (风荷)
// File    : src/testing/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the helpers of the unit tests by topic: spaces, blocks, operators,
//           models, symmetries, references, states, closeness checks, actions,
//           fixtures and the replay of the thermal enumeration
//

mod actions;
mod blocks;
mod close;
mod fixtures;
mod models;
mod operators;
mod reference;
mod replay;
mod space;
mod states;
mod symmetry;

pub(crate) use space::{
    fermions, hubbard_site, mixed, mixed_with_boson, modes, sector_of_two, space,
};

pub(crate) use blocks::{
    blocks, fock_blocks, mixed_blocks, multiplets_of, number_blocks, sharded_chain, structured,
};

pub(crate) use operators::{
    absorption, applied, c, cd, column, column_matrix, dense_block, dense_lowest, diagonal,
    diagonal_of, diagonal_of_sparse, diagonal_product, eigen, eigenvalues, excitation, hermiticity,
    hopping, mixed_with_boson_operator, number_operator, number_sum, operator_block, overlap, pair,
    product_by, product_with, ring_current, sample_operators, splus, sx, sz, total_number,
};

pub(crate) use models::{
    atom, chain, coherent_levels, empty_level, hubbard, hubbard_ring, ion, quarter_level, spinless,
    square, trap,
};

pub(crate) use symmetry::{
    images, ring_particle_hole, ring_symmetries, ring_translation, translations,
};

pub(crate) use reference::{
    dense_rixs, eta, gauss, hermitian, lehmann, lehmann_sum, none, ordered_diagonal, random,
    supported,
};

pub(crate) use states::{
    atom_blocks, dense_spectrum, ground_states, hamiltonian_block, held_of, kept,
    random_eigenbases, sparse, spectra, spectrum, table_bytes, thermal, thermal_states,
    thermodynamics, whole_matrix, whole_spectrum,
};

pub(crate) use close::{
    agree, agree_complex, agree_lowest, agree_real, agree_within, agree_within_peak, assert_lowest,
    assert_vectors_close, close, close_loosely, deviation, distinct, matrices_agree,
    matrices_close, slices_agree, slices_close, strong, values_close, within_relative,
};

pub(crate) use actions::{action_within, general_action, hermitian_action};

pub(crate) use fixtures::{along, entry, list, number, numbers, tables};

pub(crate) use replay::{against_replay, replay};
