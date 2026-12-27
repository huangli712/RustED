//
// Project : RustED (风荷)
// File    : tests/empty_blocks.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a block without a state is refused by every entry that takes
//           blocks
//

//! An empty sector is a legitimate object: `Sector::new` gives it for a
//! charge no state carries, and the projection of a symmetry is empty for
//! an irreducible representation the sector does not hold. A block
//! without a state is refused by every entry point that computes with
//! blocks, before anything is computed, by its position in the list,
//! whatever else the call gives.

use fir::complex::Complex;
use fir::parallel::Shard;

use rusted::blocks::BlockBasis;
use rusted::dynamics::DynamicsThermalOpts;
use rusted::error::Error;
use rusted::greens::LehmannLowOpts;
use rusted::hilbert::{Charge, FactorId, Sector};
use rusted::operators::{Elem, Expr};
use rusted::sampling::{DynamicsLowOpts, DynamicsZeroOpts};
use rusted::thermal::{FtlmOpts, LtlmOpts, TpqOpts};
use rusted::transport::TransportOpts;

use rusted::dynamics::{dynamics_low, dynamics_thermal, dynamics_thermal_part, dynamics_zero};
use rusted::greens::lehmann_low;
use rusted::models::hubbard_chain;
use rusted::thermal::{canonical_tpq, ftlm, ftlm_part, ftlm_tail, ltlm};
use rusted::transport::conductivity;

/// The message of the refusal of the block at `at` by `caller`.
fn refusal(caller: &str, at: usize) -> String {
    format!("{caller}: the block {at} holds no state")
}

/// Every entry taking blocks refuses a list holding a block without a
/// state, alone or behind a block that holds one, and nothing else is
/// computed.
#[test]
fn every_entry_refuses_a_block_without_a_state() {
    fn refused<T>(found: Result<T, Error>, expected: &str) {
        match found {
            Err(Error::InvalidInput(message)) => assert_eq!(message, expected),
            Err(other) => panic!("{expected} was expected, got {other:?}"),
            Ok(_) => panic!("{expected} was expected"),
        }
    }
    let chain = hubbard_chain(2, 1.0, 4.0, 0.0).expect("the chain");
    let (space, h) = (chain.space, chain.hamiltonian);
    let charges = [Charge::NFermion(2), Charge::NFermion(space.n_factors() + 1)];
    let held = BlockBasis::Fock(Sector::new(&space, &charges[..1]).expect("a sector"));
    let void = BlockBasis::Fock(Sector::new(&space, &charges[1..]).expect("an empty sector"));
    assert!(!held.is_empty() && void.is_empty());
    let number = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
    let (omega, betas) = ([-0.5, 0.0, 0.5], [2.0]);
    for (blocks, at) in [
        (vec![void.clone()], 0),
        (vec![held.clone(), void.clone()], 1),
    ] {
        let (blocks, said) = (blocks.as_slice(), |caller: &str| refusal(caller, at));
        refused(
            ftlm(&h, &space, blocks, &betas, &[], &FtlmOpts::default()),
            &said("ftlm"),
        );
        refused(
            ftlm_part(
                &h,
                &space,
                blocks,
                &betas,
                &[],
                &FtlmOpts::default(),
                Shard::whole(),
            ),
            &said("ftlm_part"),
        );
        refused(
            ftlm_tail(
                &h,
                &space,
                blocks,
                &vec![0.0; blocks.len()],
                (0.0, 1.0),
                2.0,
                &FtlmOpts::default(),
            ),
            &said("ftlm_tail"),
        );
        refused(
            ltlm(&h, &space, blocks, &betas, &[], &LtlmOpts::default()),
            &said("ltlm"),
        );
        refused(
            canonical_tpq(&h, &space, blocks, &betas, &[], &TpqOpts::default()),
            &said("canonical_tpq"),
        );
        refused(
            dynamics_thermal(
                &h,
                &space,
                blocks,
                &betas,
                &number,
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            &said("dynamics_thermal"),
        );
        refused(
            dynamics_thermal_part(
                &h,
                &space,
                blocks,
                &betas,
                &number,
                None,
                &omega,
                &DynamicsThermalOpts::default(),
                Shard::whole(),
            ),
            &said("dynamics_thermal_part"),
        );
        refused(
            dynamics_low(
                &h,
                &space,
                blocks,
                &betas,
                &number,
                None,
                &omega,
                &DynamicsLowOpts::default(),
            ),
            &said("dynamics_low"),
        );
        refused(
            dynamics_zero(
                &h,
                &space,
                blocks,
                &number,
                None,
                &omega,
                &DynamicsZeroOpts::default(),
            ),
            &said("dynamics_zero"),
        );
        refused(
            conductivity(
                &h,
                &space,
                blocks,
                &number,
                &number,
                1.0,
                &omega,
                &TransportOpts::default(),
            ),
            &said("conductivity"),
        );
        refused(
            lehmann_low(&h, &space, blocks, 2.0, &LehmannLowOpts::default()),
            &said("lehmann_low"),
        );
    }
}
