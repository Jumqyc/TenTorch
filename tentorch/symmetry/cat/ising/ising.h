// The Ising category: one nontrivial sector of quantum dimension the square root of two.
#pragma once

#include "../cat.h"

namespace sym {

/**
 * @brief The Ising category, $\sigma \otimes \sigma = 1 \oplus \psi$, $\psi \otimes \psi = 1$,
 * $\sigma \otimes \psi = \sigma$.
 * @details It is not the category of representations of a group, so it has no Clebsch-Gordan
 * tensor, and unlike `FibonacciCategory` it has two nontrivial sectors.  The only recoupling that
 * is not the identity is $F^{\sigma\sigma\sigma}_{\sigma}$, the Hadamard matrix on the two
 * channels of $\sigma \otimes \sigma$; the braiding $R_{\sigma\sigma}$ is diagonal in those
 * channels with phases $e^{-i\pi/8}$ and $e^{3i\pi/8}$, and $\psi$ is a fermion, $R_{\psi\psi} = -1$.
 */
class IsingCategory : public FusionCategory {
 public:
  explicit IsingCategory(c10::Device device = default_device());

  at::Tensor F_symbol(const Sector& a, const Sector& b, const Sector& c,
                      const Sector& d) const override;
  at::Tensor R_symbol(const Sector& b, const Sector& c) const override;
  double q_dim(Sector a) const override;
  Sector dual(Sector a) const override;
  Sector trivial() const override;
  double frobenius_schur_sign(const Sector& a) const override;
  c10::ScalarType dtype() const override;

 protected:
  std::vector<Outcome> compute_outcomes(const Sector& a, const Sector& b) const override;
};

// The Ising category the engine runs on.
const std::shared_ptr<FusionCategory>& ising_category();

}  // namespace sym
