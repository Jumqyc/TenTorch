// Contractions of the per-leg tensors: the dense product of two blocks over the axes the two legs
// share, a two-tensor contraction, and an n-way einsum that walks the blocks in one call.
#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "flatengine.h"

#include "layout.h"

namespace sym::flat
{

  /**
   * @brief The dense product of two blocks over a list of axes.
   * @param left The first block, contiguous.
   * @param left_axes The axes of `left` that are summed, in order.
   * @param right The second block, contiguous.
   * @param right_axes The axes of `right` that are summed, paired with `left_axes`.
   * @return The block over the unsummed axes of `left` then those of `right`, contiguous.
   * @throws std::invalid_argument When a pair of axes has two sizes or an axis repeats.
   */
  at::Tensor contract_blocks(const at::Tensor &left,
                             const std::vector<int64_t> &left_axes,
                             const at::Tensor &right,
                             const std::vector<int64_t> &right_axes);

  /**
   * @brief The contraction of two tensors over one leg each, paired by duality.
   * @param left The first tensor.
   * @param right The second tensor.
   * @param left_legs The legs of `left` that are summed.
   * @param right_legs The legs of `right` that are summed, each the dual of the matching one.
   * @return The tensor over the other legs of both, added in the order they are written.
   * @throws std::invalid_argument When a pair of legs is not dual or the lists do not pair up.
   */
  Tensor contract(const Tensor &left,
                  const Tensor &right,
                  const std::vector<int64_t> &left_legs,
                  const std::vector<int64_t> &right_legs);

  /**
   * @brief The n-way contraction of an equation over per-leg tensors.
   * @param spec The equation: comma-separated label groups and the output labels after `->`; the
   * case of a letter carries no meaning, a label names one leg, and a pair of labels is summed.
   * @param operands The tensors, one per group.
   * @return The tensor over the labels the output keeps, in the order written.
   * @throws std::invalid_argument When a group names a different number of legs, a summed label
   * appears in more than two operands, or a pair of summed legs is not dual.
   */
  Tensor einsum(const std::string &spec, const std::vector<Tensor> &operands);

  /// The number of configurations of an equation, and the entries its steps read and write.
  std::tuple<int64_t, int64_t, int64_t> plan_stats(const std::string &spec,
                                                  const std::vector<Tensor> &operands);

} // namespace sym::flat
