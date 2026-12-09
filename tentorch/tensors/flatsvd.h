// The decompositions of a per-leg tensor along a split of its legs: every block is decomposed on its
// own, and the bond leg carries one sector per charge the far side of the split can carry.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "flatengine.h"

namespace sym::flat
{

  /**
   * @brief The factors of a split: a tensor over the left legs and the bond, the singular values, and
   * a tensor over the bond and the right legs.
   * @details `first` carries the charge of the split tensor and `second` the trivial one; `first`
   * contracted with `second` over the bond gives the tensor back when the values are absorbed into
   * one of them.
   */
  struct Split
  {
    Tensor first;
    at::Tensor values;
    Tensor second;
  };

  /**
   * @brief The singular value decomposition of `tensor` along a split of its legs.
   * @param tensor The tensor to split.
   * @param left The legs that go on the left, in the order they are to appear; every other leg goes
   * on the right, in the tensor's order.
   * @param max_bond The most multiplets the bond may carry, over all of its sectors; no cap when
   * omitted.
   * @param tol The singular values at or below it are dropped.
   * @param absorb 0 keeps the values in `values` alone, 1 multiplies them into `first`, 2 into
   * `second`, 3 splits them as square roots into both.
   * @return The two factors and the singular values, one entry per copy of the bond, zero where a
   * block supplied fewer values than its sector holds.
   * @throws std::invalid_argument When a leg is out of range or named twice, or `absorb` is not 0 to
   * 3, or `max_bond` is below one.
   */
  Split svd(const Tensor &tensor,
            const std::vector<int64_t> &left,
            std::optional<int64_t> max_bond = std::nullopt,
            double tol = 0.0,
            int64_t absorb = 0);

  /// The singular value decomposition with every leg above the split on the left.
  Split svd(const Tensor &tensor,
            std::optional<int64_t> max_bond = std::nullopt,
            double tol = 0.0,
            int64_t absorb = 0);

  /// The singular values of the same split, without truncation.
  at::Tensor svdvals(const Tensor &tensor, const std::vector<int64_t> &left);

  /// Two factors of a tensor along a split of its legs.
  struct Decomposition
  {
    Tensor first;
    Tensor second;
  };

  /**
   * @brief The QR decomposition of `tensor` along a split of its legs.
   * @param tensor The tensor to split.
   * @param left The legs that go on the left, in the order they are to appear; every other leg goes
   * on the right, in the tensor's order.
   * @return `first` over the left legs and the bond, whose columns are orthonormal, and `second`
   * over the bond and the right legs, upper triangular.
   */
  Decomposition qr(const Tensor &tensor, const std::vector<int64_t> &left);

  /**
   * @brief The RQ decomposition of `tensor` along a split of its legs.
   * @param tensor The tensor to split.
   * @param left The legs that go on the left, in the order they are to appear; every other leg goes
   * on the right, in the tensor's order.
   * @return `first` over the left legs and the bond, upper triangular, and `second` over the bond
   * and the right legs, whose rows are orthonormal.
   */
  Decomposition rq(const Tensor &tensor, const std::vector<int64_t> &left);

} // namespace sym::flat
