//
// Project : RustED (风荷)
// File    : tools/external/pomerol/two_particle.cpp
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the fermionic two-particle Green's function of a periodic
//           Hubbard cluster by Pomerol on the Matsubara axis
//
// Usage: two_particle --x X --y Y [--t T] [--tp TP] [--U U] [--mu MU]
//        --beta BETA [--n-min N] [--n-max N] [--channels LIST]
//
// The Hamiltonian is the one of gw_imfreq.cpp. The channels are
// `i,j,k,l;i,j,k,l;...` in the Pomerol indices, and the function is the
// one of TwoParticleGF,
//
//   chi_ijkl(n1, n2, n3) = int_0^beta Tr[T_tau rho c_i(t1) c_j(t2)
//     c^dag_k(t3) c^dag_l(0)] exp(i w_n1 t1 + i w_n2 t2 - i w_n3 t3)
//     dt1 dt2 dt3,
//
// with w_n = (2 n + 1) pi / beta; the fourth frequency is
// w_n1 + w_n2 - w_n3.
//
// Every Lehmann term is kept (the coefficient tolerance 1e-16) and the
// energy resonances are resolved at 1e-14, where the example programs
// take 1e-5 and 1e-12. To show that the result does not depend on that
// resolution, every channel is computed a second time at 1e-6 and the
// largest distance is written to consistency.txt.
//
// Written to the working directory: case.txt (the parameters),
// spectrum.dat (the sorted eigenvalues), consistency.txt (i, j, k, l,
// the largest distance) and, per channel, chi_<i>_<j>_<k>_<l>.dat (n1,
// n2, n3, Re chi, Im chi). The Pomerol index of a mode is
// `2 * site + spin`, the spin 0 being down.

#include <pomerol.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Pomerol;

namespace {

// The command line as `--option value` pairs.
std::map<std::string, std::string> options(int argc, char* argv[]) {
    std::map<std::string, std::string> parsed;
    for(int i = 1; i + 1 < argc; i += 2)
        parsed[argv[i]] = argv[i + 1];
    return parsed;
}

// A real option, `fallback` when absent.
double real(std::map<std::string, std::string> const& parsed,
            std::string const& key,
            double fallback) {
    std::map<std::string, std::string>::const_iterator found = parsed.find(key);
    return found == parsed.end() ? fallback : std::atof(found->second.c_str());
}

// An integer option, `fallback` when absent.
long integer(std::map<std::string, std::string> const& parsed,
             std::string const& key,
             long fallback) {
    std::map<std::string, std::string>::const_iterator found = parsed.find(key);
    return found == parsed.end() ? fallback : std::atol(found->second.c_str());
}

// The channels of the `--channels` option: `i,j,k,l` separated by `;`.
std::vector<std::vector<unsigned long> > channels(std::string const& text) {
    std::vector<std::vector<unsigned long> > found;
    std::istringstream stream(text);
    std::string item;
    while(std::getline(stream, item, ';')) {
        if(item.empty())
            continue;
        std::istringstream numbers(item);
        std::vector<unsigned long> indices;
        std::string number;
        while(std::getline(numbers, number, ','))
            indices.push_back(std::strtoul(number.c_str(), 0, 10));
        if(indices.size() != 4)
            throw std::runtime_error("Need 4 indices per channel");
        found.push_back(indices);
    }
    return found;
}

// The Matsubara frequency `i w_n`.
ComplexType matsubara(long n, double beta) {
    return ComplexType(0.0, M_PI / beta * (2.0 * n + 1.0));
}

} // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = pMPI::rank(MPI_COMM_WORLD);

    std::map<std::string, std::string> parsed = options(argc, argv);
    size_t size_x = static_cast<size_t>(integer(parsed, "--x", 2));
    size_t size_y = static_cast<size_t>(integer(parsed, "--y", 1));
    double t = real(parsed, "--t", 1.0);
    double tp = real(parsed, "--tp", 0.0);
    double U = real(parsed, "--U", 4.0);
    double beta = real(parsed, "--beta", 10.0);
    long n_min = integer(parsed, "--n-min", -2);
    long n_max = integer(parsed, "--n-max", 2);
    // the default of prog/hubbard2d_model.hpp is U/2
    double mu = parsed.count("--mu") != 0 ? real(parsed, "--mu", 0.0) : U / 2;
    // the default channels: the pairs, the spin flips and the
    // density-density-like correlations on and between the sites, and the
    // channel `0,0,0,0`, which is antisymmetric in its two annihilators
    // and in its two creation operators without vanishing
    std::string list = parsed.count("--channels") != 0
                           ? parsed["--channels"]
                           : "0,1,0,1;0,1,1,0;0,2,0,2;0,2,2,0;0,1,3,2;1,3,1,3;0,0,0,0";
    std::vector<std::vector<unsigned long> > selected = channels(list);
    // every Lehmann term is kept and the energy resonances are resolved
    // finely; the example programs take 1e-5 and 1e-12
    double pole_resolution = 1e-14;
    double coefficient_tolerance = 1e-16;
    // the coarser resolution of the consistency check
    double coarse_resolution = 1e-6;

    size_t L = size_x * size_y;
    std::vector<std::string> names(L);
    for(size_t i = 0; i < L; ++i)
        names[i] = "S" + std::to_string(i);

    LatticePresets::RealExpr HExpr;
    for(size_t i = 0; i < L; ++i)
        HExpr += LatticePresets::CoulombS(names[i], U, -mu);
    for(size_t y = 0; y < size_y; ++y) {
        for(size_t x = 0; x < size_x; ++x) {
            size_t pos = y * size_x + x;
            if(size_x > 1) {
                size_t right = y * size_x + (x + 1) % size_x;
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[right]),
                                                 std::max(names[pos], names[right]),
                                                 -t);
            }
            if(size_y > 1) {
                size_t up = ((y + 1) % size_y) * size_x + x;
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[up]),
                                                 std::max(names[pos], names[up]),
                                                 -t);
            }
            if(std::abs(tp) > 1e-10 && size_x > 1 && size_y > 1) {
                size_t right = ((y + 1) % size_y) * size_x + (x + 1) % size_x;
                size_t left = ((y + size_y - 1) % size_y) * size_x + (x + 1) % size_x;
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[right]),
                                                 std::max(names[pos], names[right]),
                                                 tp);
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[left]),
                                                 std::max(names[pos], names[left]),
                                                 tp);
            }
        }
    }

    IndexClassification<std::string, unsigned short, LatticePresets::spin> IndexInfo =
        MakeIndexClassification(HExpr);
    auto HS = MakeHilbertSpace(IndexInfo, HExpr);
    HS.compute();

    StatesClassification S;
    S.compute(HS);

    Hamiltonian H(S);
    H.prepare(HExpr, HS, MPI_COMM_WORLD);
    H.compute(MPI_COMM_WORLD);

    DensityMatrix rho(S, H, beta);
    rho.prepare();
    rho.compute();

    // every mode takes part in the channels
    std::set<ParticleIndex> f;
    for(ParticleIndex ind = 0; ind < IndexInfo.getIndexSize(); ++ind)
        f.insert(ind);
    FieldOperatorContainer Operators(IndexInfo, HS, S, H, f);
    Operators.prepareAll(HS);
    // the default tolerance of 1e-8 would drop matrix elements
    Operators.computeAll(1e-16);

    // the Matsubara indices of the three frequencies
    std::vector<FreqTuple3> freqs;
    for(long n1 = n_min; n1 <= n_max; ++n1)
        for(long n2 = n_min; n2 <= n_max; ++n2)
            for(long n3 = n_min; n3 <= n_max; ++n3)
                freqs.push_back(FreqTuple3(matsubara(n1, beta),
                                           matsubara(n2, beta),
                                           matsubara(n3, beta)));

    std::ofstream consistency;
    if(rank == 0) {
        RealVectorType evals(H.getEigenValues());
        std::sort(evals.data(), evals.data() + evals.size());
        std::ofstream spectrum("spectrum.dat");
        spectrum << std::setprecision(17);
        for(long i = 0; i < evals.size(); ++i)
            spectrum << evals[i] << '\n';

        std::ofstream parameters("case.txt");
        parameters << std::setprecision(17);
        parameters << "size_x " << size_x << '\n'
                   << "size_y " << size_y << '\n'
                   << "t " << t << '\n'
                   << "tp " << tp << '\n'
                   << "U " << U << '\n'
                   << "mu " << mu << '\n'
                   << "beta " << beta << '\n'
                   << "n_min " << n_min << '\n'
                   << "n_max " << n_max << '\n'
                   << "pole_resolution " << pole_resolution << '\n'
                   << "coefficient_tolerance " << coefficient_tolerance << '\n';

        consistency.open("consistency.txt");
        consistency << std::setprecision(17);
    }

    for(size_t c = 0; c < selected.size(); ++c) {
        std::vector<unsigned long> const& ind = selected[c];
        AnnihilationOperator const& C1 = Operators.getAnnihilationOperator(ind[0]);
        AnnihilationOperator const& C2 = Operators.getAnnihilationOperator(ind[1]);
        CreationOperator const& CX3 = Operators.getCreationOperator(ind[2]);
        CreationOperator const& CX4 = Operators.getCreationOperator(ind[3]);

        TwoParticleGF G4(S, H, C1, C2, CX3, CX4, rho);
        G4.PoleResolution = pole_resolution;
        G4.CoefficientTolerance = coefficient_tolerance;
        G4.prepare();
        std::vector<ComplexType> values = G4.compute(true, freqs, MPI_COMM_WORLD);

        // the same channel at the coarser resolution
        TwoParticleGF coarse(S, H, C1, C2, CX3, CX4, rho);
        coarse.PoleResolution = coarse_resolution;
        coarse.CoefficientTolerance = coefficient_tolerance;
        coarse.prepare();
        std::vector<ComplexType> other = coarse.compute(true, freqs, MPI_COMM_WORLD);
        if(rank != 0)
            continue;

        double distance = 0.0;
        for(size_t k = 0; k < values.size(); ++k)
            distance = std::max(distance, std::abs(values[k] - other[k]));
        consistency << ind[0] << ' ' << ind[1] << ' ' << ind[2] << ' ' << ind[3] << ' '
                    << distance << '\n';

        std::ostringstream name;
        name << "chi_" << ind[0] << '_' << ind[1] << '_' << ind[2] << '_' << ind[3]
             << ".dat";
        std::ofstream out(name.str().c_str());
        out << std::setprecision(17);
        size_t k = 0;
        for(long n1 = n_min; n1 <= n_max; ++n1) {
            for(long n2 = n_min; n2 <= n_max; ++n2) {
                for(long n3 = n_min; n3 <= n_max; ++n3) {
                    out << n1 << ' ' << n2 << ' ' << n3 << ' ' << values[k].real() << ' '
                        << values[k].imag() << '\n';
                    ++k;
                }
            }
        }
    }

    if(rank == 0)
        consistency.close();
    MPI_Finalize();
    return 0;
}
