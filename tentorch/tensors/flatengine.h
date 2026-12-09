// The per-leg tensor engine: a tensor is one dense block per assignment of a sector to every leg,
// with the legs oriented and a total charge.  There are no sides to a tensor: a leg already says
// which space it indexes, so the codomain and the domain of the tree engine are gone, and with them
// the layout, which now is a permutation of the legs and nothing else.
#pragma once

#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "../symmetry/cat/cat.h"
#include "../symmetry/tree/tree.h"

namespace sym
{
  class Tensor;
}

namespace sym::flat
{

  /**
   * @brief A tensor with one dense block per assignment of a sector to every leg.
   * @details `key` holds one block index per leg; the data of a block are a dense array whose axes
   * are the multiplicities, one per leg, in the same order.  A key is kept only when its sectors
   * close to the total charge: $\sum_i q_i = q$.
   */
  struct Tensor
  {
    std::shared_ptr<const Group> cat;
    std::vector<Leg> legs;
    Sector qtotal;
    std::map<std::vector<int64_t>, at::Tensor> blocks;

    /// The number of legs.
    int64_t nlegs() const { return static_cast<int64_t>(legs.size()); }
    /// The block a leg carries one sector in.
    int64_t block_of_leg(int64_t leg, const Sector &sector) const;
    /// The sectors a key carries, in the order of the legs.
    std::vector<Sector> sectors_of(const std::vector<int64_t> &key) const;
  };

  /**
   * @brief A tensor whose blocks are random complex numbers.
   * @param cat The group; its fusion must be a map.
   * @param legs The legs, in the order the data axes read them.
   * @param qtotal The charge the tensor carries.
   * @param seed The seed of the generator.
   * @return The tensor; every block the legs allow is filled.
   */
  Tensor random(const std::shared_ptr<const Group> &cat,
                std::vector<Leg> legs,
                const Sector &qtotal,
                int64_t seed = 0);

  /**
   * @brief The same entries with the legs in another order.
   * @param tensor The tensor.
   * @param order Target leg `k` is the leg `order[k]`; a permutation of the legs.
   * @return The tensor whose data axes run in the new order; no entry changes.
   * @throws std::invalid_argument When `order` is not a permutation of the legs.
   */
  Tensor permute(const Tensor &tensor, const std::vector<int64_t> &order);

  /// The squared norm of the entries.
  double norm(const Tensor &tensor);

  /// `sum conj(left) * right` over the blocks both hold; the legs must be the same ones.
  double inner(const Tensor &left, const Tensor &right);

  /// The conjugate of the tensor: every leg meets its dual, the charge turns over, the entries
  /// conjugate.
  Tensor conj(const Tensor &tensor);

  /// The tensor scaled by a number, a copy.
  Tensor operator*(const Tensor &tensor, double scale);

  /// The tensor scaled by a complex number, a copy.
  Tensor operator*(const Tensor &tensor, std::complex<double> scale);

  /// `left += right`, over the blocks both hold.
  Tensor &operator+=(Tensor &left, const Tensor &right);

  /// `left -= right`, over the blocks both hold.
  Tensor &operator-=(Tensor &left, const Tensor &right);

  /// `tensor *= scalar`.
  Tensor &operator*=(Tensor &tensor, double scalar);

  /// `tensor /= scalar`.
  Tensor &operator/=(Tensor &tensor, double scalar);

  /**
   * @brief The per-leg form of a tensor of the tree basis, for the comparison with it.
   * @param tensor The tree-basis tensor; its group must be abelian.
   * @return The tensor with one dense block per tree: a codomain leg keeps its space, a domain leg
   * meets its dual, and the data of every tree are unchanged.
   */
  Tensor flatten(const ::sym::Tensor &tensor);

} // namespace sym::flat
