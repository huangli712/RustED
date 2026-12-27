//
// Project : RustED (风荷)
// File    : src/assembly/representation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the representations of an operator on one block
//

use std::sync::OnceLock;

use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::assembly::rows::FockRows;
use crate::blocks::{ImageBasis, Orbit2Basis, OrbitBasis};

/// The action of an operator on the vectors of a block: the product of
/// the block with a vector and the dimension of the block. A Fock block
/// is applied through its transition table, as a sparse matrix or row
/// by row from the states of the sector, whatever the allowances hold.
/// A block projected by the orbits of a translation, of two
/// translations or by the images of an involution is applied as its
/// compression `T^dag O T`: the vector
/// is lifted to the states of the sector, the operator is applied to it
/// row by row there, and the image is restricted to the block; nothing
/// dense is generated.
///
/// The representations are the same operator up to rounding only: the
/// sparse matrix sums the entries of a row in the order of their
/// columns, the rows path the terms in the order of the expression. The
/// product of the sparse matrix is that of the transition table bit for
/// bit; the product of the rows path differs from it by the rounding of
/// the summation, the compression from the products with the dense
/// transform by the rounding of its passes.
pub(crate) enum Action<'a> {
    /// The sparse matrix of the block, from its transition table, with
    /// its diagonal formed on the first call.
    Table {
        /// The sparse matrix.
        matrix: Csr,

        /// The diagonal of the matrix, formed on the first call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// The block applied row by row.
    Rows(FockRows<'a>),

    /// A momentum block of a Fock sector: the orbits the momentum
    /// holds, the operator compressed into them.
    Orbits {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The orbits held, borrowed from the block.
        basis: &'a OrbitBasis,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// A momentum block of a Fock sector under two translations: the
    /// orbits their momentum holds, the operator compressed into them.
    Orbits2 {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The orbits held, borrowed from the block.
        basis: &'a Orbit2Basis,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// A parity block of a Fock sector: the images of the involution,
    /// the operator compressed into its eigenspace.
    Images {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The images and their phases, borrowed from the block.
        basis: &'a ImageBasis,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// A block projected by a transform kept in its dense form: the
    /// operator compressed into the block through that transform.
    Transformed {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The transform, borrowed from the block.
        transform: &'a DenseMat,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },
}
