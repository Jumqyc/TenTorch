// The Ising category: one nontrivial sector of quantum dimension the square root of two.
#include "ising.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <vector>

namespace sym {

namespace {

constexpr int64_t kTrivial = 0;
constexpr int64_t kSigma = 1;
constexpr int64_t kPsi = 2;

// The index of a channel of sigma x sigma inside the 2x2 Hadamard, in the order outcomes returns.
int64_t channel(const Sector& sector) { return sector.at(0) == kPsi ? 1 : 0; }

std::complex<double> phase(double angle) { return std::polar(1.0, angle); }

}  // namespace

IsingCategory::IsingCategory(c10::Device device) : FusionCategory("IsingCategory", device) {}

std::vector<Outcome> IsingCategory::compute_outcomes(const Sector& a, const Sector& b) const {
  if (a.at(0) == kTrivial) return {{b, 1}};
  if (b.at(0) == kTrivial) return {{a, 1}};
  if (a.at(0) == kPsi && b.at(0) == kPsi) return {{{kTrivial}, 1}};
  if (a.at(0) == kPsi || b.at(0) == kPsi) return {{{kSigma}, 1}};
  return {{{kTrivial}, 1}, {{kPsi}, 1}};
}

at::Tensor IsingCategory::F_symbol(const Sector& a, const Sector& b, const Sector& c,
                                   const Sector& d) const {
  const std::vector<FIndex> rows = f_rows(a, b, c, d);
  const std::vector<FIndex> columns = f_columns(a, b, c, d);
  const int64_t side = static_cast<int64_t>(rows.size());
  const int64_t other = static_cast<int64_t>(columns.size());
  at::Tensor value = at::zeros({side, other}, at::TensorOptions().dtype(dtype()));
  if (side == 0 || other == 0) return value;
  if (a.at(0) == kSigma && b.at(0) == kSigma && c.at(0) == kSigma && d.at(0) == kSigma) {
    // The Hadamard matrix, the only recoupling of this category that is not the identity.
    const double entry = 1.0 / std::sqrt(2.0);
    const double hadamard[2][2] = {{entry, entry}, {entry, -entry}};
    for (int64_t i = 0; i < side; ++i) {
      for (int64_t j = 0; j < other; ++j) {
        value[i][j] = hadamard[channel(rows.at(static_cast<size_t>(i)).sector)]
                              [channel(columns.at(static_cast<size_t>(j)).sector)];
      }
    }
    return value;
  }
  // Every other matrix has one entry per coupling, and each of those is the identity.
  return value.fill_(1.0);
}

at::Tensor IsingCategory::R_symbol(const Sector& b, const Sector& c) const {
  const std::vector<RIndex> rows = r_rows(b, c);
  const int64_t size = static_cast<int64_t>(rows.size());
  at::Tensor value = at::zeros({size, size}, at::TensorOptions().dtype(dtype()));
  for (int64_t at = 0; at < size; ++at) {
    const int64_t outcome = rows.at(static_cast<size_t>(at)).sector.at(0);
    c10::complex<double> value_at(1.0, 0.0);
    if (b.at(0) == kSigma && c.at(0) == kSigma) {
      value_at = outcome == kTrivial ? phase(-std::numbers::pi / 8.0)
                                     : phase(3.0 * std::numbers::pi / 8.0);
    } else if (b.at(0) == kPsi && c.at(0) == kPsi) {
      value_at = -1.0;
    } else if (b.at(0) == kSigma && c.at(0) == kPsi) {
      value_at = phase(std::numbers::pi / 8.0);
    } else if (b.at(0) == kPsi && c.at(0) == kSigma) {
      value_at = phase(-std::numbers::pi / 8.0);
    }
    value[at][at] = value_at;
  }
  return value;
}

double IsingCategory::q_dim(Sector a) const {
  return a.at(0) == kSigma ? std::sqrt(2.0) : 1.0;
}

Sector IsingCategory::dual(Sector a) const { return a; }

Sector IsingCategory::trivial() const { return {kTrivial}; }

// $\sigma$ is self-dual with $\nu = 1$, and so are $1$ and $\psi$.
double IsingCategory::frobenius_schur_sign(const Sector&) const { return 1.0; }

c10::ScalarType IsingCategory::dtype() const { return at::kComplexDouble; }

const std::shared_ptr<FusionCategory>& ising_category() {
  static const std::shared_ptr<FusionCategory> instance = std::make_shared<IsingCategory>();
  return instance;
}

}  // namespace sym
