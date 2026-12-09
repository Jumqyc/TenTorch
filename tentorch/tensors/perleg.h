// A prototype of the per-leg storage and of one hand-written kernel: a tensor is a block per
// assignment of a sector to every leg, the data are dense over the multiplicities, and the action
// of the DMRG window is one call that walks the configurations inside the loop.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tensor.h"

namespace sym
{

  /**
   * @brief Time the per-leg contraction of the DMRG action and return its squared norm.
   * @param left, site, follow, right, vector The five operands, in the order of the equation
   * `EIa,IPqj,jRsk,Fkb,AQbs->EPfr`.
   * @param repeats How many times the contraction runs.
   * @return The mean seconds of one contraction and the squared norm of its result.
   */
  std::pair<double, double> perleg_action_seconds(const Tensor &left,
                                                  const Tensor &site,
                                                  const Tensor &follow,
                                                  const Tensor &right,
                                                  const Tensor &vector,
                                                  int64_t repeats);

} // namespace sym
