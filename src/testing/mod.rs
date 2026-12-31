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
    fermions, hubbard_site, hubbard_sites, mixed, mixed_with_boson, modes, sector, space,
    whole_sector,
};

pub(crate) use blocks::{
    blocks, fock_blocks, mixed_blocks, multiplets_of, number_blocks, sharded_chain, structured,
    whole_block,
};

pub(crate) use operators::{
    absorption, applied, c, cd, column, column_matrix, dense_block, dense_lowest,
    dense_lowest_with_vectors, diagonal, diagonal_of, diagonal_of_sparse, diagonal_product, eigen,
    eigenvalues, excitation, hermiticity_violation, hopping, mixed_with_boson_operator,
    number_operator, number_sum, one, operator_block, overlap, pair, product_by, product_with,
    ring_current, sample_operators, sminus, splus, sx, sz, sz_pair, total_number, zeeman,
};

pub(crate) use models::{
    atom, chain, coherent_levels, core_shell_atom, empty_level, hubbard, hubbard_ring, ion,
    quarter_level, spinless, square, trap, two_site_ring,
};

pub(crate) use symmetry::{
    images, pairs_of, ring_particle_hole, ring_symmetries, ring_translation, sectors_of_sz,
    translations,
};

pub(crate) use reference::{
    block_diagonal, defects, dense_rixs, gauss, hermitian, lehmann, lehmann_sum,
    lorentzian_half_width, ordered_diagonal, random, random_unit, sambe_matrix, supported_vector,
    zero_hybridization,
};

pub(crate) use states::{
    atom_blocks, dense_spectrum, ground_states, hamiltonian_block, held_of, kept,
    random_eigenbases, rows_bytes, sparse, spectra, spectrum, spectrum_of, table_bytes, thermal,
    thermal_on, thermal_states, thermodynamics, whole_matrix, whole_spectrum,
};

pub(crate) use close::{
    assert_close, assert_close_loosely, assert_close_within, assert_columns_orthonormal,
    assert_complexes_close, assert_lowest, assert_lowest_eigenvalues, assert_lowest_with_vectors,
    assert_reals_close, assert_vectors_close, assert_within_relative, close_within_peak, deviation,
    distinct, eigenvalues_close, matrices_close, matrix_lists_close, reals_close, slices_close,
    strong, values_close,
};

pub(crate) use actions::{action_within, general_action, hermitian_action};

pub(crate) use fixtures::fixture;

pub(crate) use fixtures::{along, entry, list, number, numbers, table, table_of, tables, text};

pub(crate) use replay::{against_replay, replay};
