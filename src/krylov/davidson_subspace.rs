//
// Project : RustED
// File    : src/krylov/davidson_subspace.rs
// Purpose : the Davidson basis, its images and the projected operator
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::slice_dotc;

/// The vectors `V` of the subspace of the Davidson method with their
/// images `A V` by the operator and the projection `V^dag A V`, a row and
/// a column of it added as a vector comes.
pub(super) struct Subspace {
    /// The vectors, orthonormal and orthogonal to the deflation.
    pub(super) vectors: Vec<Vec<Complex>>,

    /// Their images by the operator.
    pub(super) images: Vec<Vec<Complex>>,

    /// The projection of the operator on the subspace, with room for
    /// more vectors than it holds: the leading square of its length is
    /// the one in use.
    projection: DenseMat,
}

impl Subspace {
    /// The empty subspace.
    pub(super) fn new() -> Subspace {
        Subspace {
            vectors: Vec::new(),
            images: Vec::new(),
            projection: DenseMat::zeros(4),
        }
    }

    /// Number of vectors of the subspace.
    pub(super) fn len(&self) -> usize {
        self.vectors.len()
    }

    /// The vectors, a basis for the orthogonalizations.
    pub(super) fn basis(&self) -> &[Vec<Complex>] {
        &self.vectors
    }

    /// Add the orthonormal `vector` with its `image`, with its row and
    /// its column of the projection.
    pub(super) fn push(&mut self, vector: Vec<Complex>, image: Vec<Complex>) {
        let j = self.vectors.len();
        if j == self.projection.nrows() {
            let mut larger = DenseMat::zeros(2 * j);
            for r in 0..j {
                for c in 0..j {
                    larger.set(r, c, self.projection.get(r, c));
                }
            }
            self.projection = larger;
        }
        for c in 0..j {
            let entry = slice_dotc(&vector, &self.images[c]);
            self.projection.set(j, c, entry);
            self.projection.set(c, j, entry.conj());
        }
        self.projection.set(j, j, slice_dotc(&vector, &image));
        self.vectors.push(vector);
        self.images.push(image);
    }

    /// The projection `V^dag A V` on the vectors of the subspace.
    pub(super) fn projection(&self) -> DenseMat {
        let k = self.len();
        let mut t = DenseMat::zeros(k);
        for r in 0..k {
            for c in 0..k {
                t.set(r, c, self.projection.get(r, c));
            }
        }
        t
    }

    /// The Ritz vector `V y` of the column `i` of the eigenvectors `y`
    /// of the projection.
    pub(super) fn combination(&self, y: &DenseMat, i: usize) -> Vec<Complex> {
        let mut v = vec![Complex::ZERO; self.vectors[0].len()];
        for (j, basis) in self.vectors.iter().enumerate() {
            let c = y.get(j, i);
            for (x, &b) in v.iter_mut().zip(basis) {
                *x += c * b;
            }
        }
        v
    }

    /// The Ritz vector of the column `i` with its image `(A V) y`.
    pub(super) fn combinations(&self, y: &DenseMat, i: usize) -> (Vec<Complex>, Vec<Complex>) {
        let mut v = vec![Complex::ZERO; self.vectors[0].len()];
        let mut image = vec![Complex::ZERO; self.vectors[0].len()];
        for (j, (basis, av)) in self.vectors.iter().zip(&self.images).enumerate() {
            let c = y.get(j, i);
            for (x, &b) in v.iter_mut().zip(basis) {
                *x += c * b;
            }
            for (o, &a) in image.iter_mut().zip(av) {
                *o += c * a;
            }
        }
        (v, image)
    }

    /// Keep the `kept` lowest Ritz vectors, the columns of the
    /// eigenvectors `y` of the projection: every new vector is a
    /// combination of all the old ones, so the new columns of `V` and of
    /// `A V` are formed in temporary slots and moved into the first
    /// positions once all are formed; the projection is formed again.
    pub(super) fn restart(&mut self, y: &DenseMat, kept: usize) {
        let mut vectors = Vec::with_capacity(kept);
        let mut images = Vec::with_capacity(kept);
        for i in 0..kept {
            let (v, image) = self.combinations(y, i);
            vectors.push(v);
            images.push(image);
        }
        for (slot, v) in self.vectors.iter_mut().zip(vectors) {
            *slot = v;
        }
        for (slot, image) in self.images.iter_mut().zip(images) {
            *slot = image;
        }
        self.vectors.truncate(kept);
        self.images.truncate(kept);
        for r in 0..kept {
            for c in 0..kept {
                let entry = slice_dotc(&self.vectors[r], &self.images[c]);
                self.projection.set(r, c, entry);
            }
        }
    }
}
