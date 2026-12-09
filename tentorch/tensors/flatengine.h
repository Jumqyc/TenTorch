// The per-leg tensor engine: one dense block per assignment of a sector to every leg, each leg with
// the side it is read from, and a total charge.  There is no fusion tree and no layout: a reading
// is a permutation of the legs and a choice of their sides, and neither carries a coefficient.
#pragma once

#include <complex>
#include <cstdint>
#include <functional>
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
   * @brief The block a leg carries one sector in.
   * @param leg The leg.
   * @param sector The sector, which the leg has to carry.
   * @return The number of the block.
   * @throws std::out_of_range When the leg carries no block in that sector.
   */
  inline int64_t block_of(const Leg &leg, const Sector &sector)
  {
    for (int64_t block = 0; block < leg.nblocks(); ++block)
      if (leg.sector(block) == sector) return block;
    throw std::out_of_range("the leg carries no block with this sector");
  }

  /**
   * @brief A tensor with one dense block per assignment of a sector to every leg.
   * @details `key` holds one block index per leg; the data of a block are a dense array whose axes
   * are the multiplicities, one per leg.  A key is kept only when its sectors close to the total
   * charge: a leg on the codomain side contributes its sector, a leg on the domain side its dual.
   */
  struct Tensor
  {
    std::shared_ptr<const Group> cat;
    std::vector<Leg> legs;
    std::vector<bool> above;
    Sector qtotal;
    std::map<std::vector<int64_t>, at::Tensor> blocks;

    /// The number of legs.
    int64_t nlegs() const { return static_cast<int64_t>(legs.size()); }
    /// The block a leg carries one sector in.
    int64_t block_of_leg(int64_t leg, const Sector &sector) const;
    /// The sectors a key carries, in the order of the legs.
    std::vector<Sector> sectors_of(const std::vector<int64_t> &key) const;
    /// The charge a leg contributes: its sector above, its dual below.
    Sector contribution(int64_t leg, const Sector &sector) const;
  };

  /**
   * @brief A tensor whose blocks are all zero.
   * @param cat The group.
   * @param legs The legs, in the order the data axes read them.
   * @param above True for each leg on the codomain side.
   * @param qtotal The charge the tensor carries.
   * @return The tensor with every block the legs allow allocated.
   */
  Tensor empty(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
               std::vector<bool> above, const Sector &qtotal);

  /**
   * @brief A tensor whose blocks are built one at a time by a callback.
   * @param cat The group.
   * @param legs The legs, in the order the data axes read them.
   * @param above True for each leg on the codomain side.
   * @param qtotal The charge the tensor carries.
   * @param entry The callback: it gets the sector of every leg and returns the dense entries of that
   * block, shaped by the multiplicities of the legs in the order they are given.
   * @return The tensor.
   * @throws std::invalid_argument When the callback returns a block of another shape.
   */
  Tensor entered(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
                 std::vector<bool> above, const Sector &qtotal,
                 const std::function<at::Tensor(const std::vector<Sector> &)> &entry);

  /**
   * @brief A tensor whose blocks are random complex numbers.
   * @param cat The group; its fusion must be a map.
   * @param legs The legs, in the order the data axes read them.
   * @param above True for each leg on the codomain side.
   * @param qtotal The charge the tensor carries.
   * @param seed The seed of the generator.
   * @return The tensor; every block the legs allow is filled.
   */
  Tensor random(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
                std::vector<bool> above, const Sector &qtotal, int64_t seed = 0);

  /**
   * @brief The same entries with the legs in another order; the sides travel with the legs.
   * @param tensor The tensor.
   * @param order Target leg `k` is the leg `order[k]`; a permutation of the legs.
   * @return The tensor whose data axes run in the new order; no entry changes.
   * @throws std::invalid_argument When `order` is not a permutation of the legs.
   */
  Tensor permute(const Tensor &tensor, const std::vector<int64_t> &order);

  /**
   * @brief The same entries read with `above` legs on the codomain and `below` on the domain.
   * @param tensor The tensor.
   * @param above The leg numbers to read as codomain, in the order they are to appear.
   * @param below The leg numbers to read as domain, in the order they are to appear.
   * @return The tensor in the new reading: a leg that changes side meets its dual, and the data move
   * by the permutation of the axes alone.
   * @throws std::invalid_argument When the two lists do not name every leg once.
   */
  Tensor layout(const Tensor &tensor, const std::vector<int64_t> &above,
                const std::vector<int64_t> &below);

  /// The squared norm of the entries.
  double norm(const Tensor &tensor);

  /// `sum conj(left) * right` over the blocks both hold; the legs must be the same ones.
  std::complex<double> inner(const Tensor &left, const Tensor &right);

  /// The conjugate of the tensor: the sides turn over, the charge turns over, the entries conjugate.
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
   * @return The tensor with one dense block per tree: a codomain leg stays above, a domain leg stays
   * below, and the data of every tree are unchanged.
   */
  Tensor flatten(const ::sym::Tensor &tensor);

} // namespace sym::flat
