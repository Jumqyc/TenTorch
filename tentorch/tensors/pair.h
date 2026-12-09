// The two-tensor reading: the order two operands have to hold their summed legs in for a block
// product, and the relabelling that takes a side to it.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "tensor.h"

namespace sym
{

  /**
   * @brief The two operands of a contraction brought to the layout the block product reads.
   * @param left The tensor whose unpaired legs survive on the codomain.
   * @param right The tensor whose unpaired legs survive on the domain.
   * @param left_legs The legs of `left` that are summed, numbered as `legs()` numbers them.
   * @param right_legs The legs of `right` that are summed, one per entry of `left_legs`.
   * @return `left` with the summed legs last on the domain, `right` with them first on the codomain,
   * both in the order the pairs are given; a side that already sits that way is returned unchanged.
   * @throws std::invalid_argument When the two tensors are over different groups or scalar
   * types, when the lists differ in length, when a number is out of range or named twice, or when
   * the legs of a pair name different spaces.
   * @details `contract` calls this itself.  A caller that sums a charge that leaves more than one
   * charge needs it out of its own loop, so that the two tensors are laid out once for all of them.
   * A side whose summed legs do not already stand last on the domain or first on the codomain is
   * re-expressed in that tree basis by one relabelling, which the associator alone carries.
   */
  std::pair<Tensor, Tensor> paired(const Tensor &left,
                                   const Tensor &right,
                                   const std::vector<int64_t> &left_legs,
                                   const std::vector<int64_t> &right_legs);

  /**
   * @brief The readings `paired` puts the two operands in, without laying them out.
   * @param left_nlegs Number of legs of the first tensor.
   * @param left_legs The legs of the first tensor that are summed, in the pair order.
   * @param right_nlegs Number of legs of the second tensor.
   * @param right_legs The legs of the second tensor that are summed, in the pair order.
   * @return The legs the first tensor reads as codomain and as domain, then the same for the second.
   */
  std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>
  pair_readings(int64_t left_nlegs,
                const std::vector<int64_t> &left_legs,
                int64_t right_nlegs,
                const std::vector<int64_t> &right_legs);

} // namespace sym
