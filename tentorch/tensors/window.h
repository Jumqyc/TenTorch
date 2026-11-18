// The sites of a chain whose operator places a two site window on every bond.
#pragma once

#include <vector>

#include "tensor.h"

namespace sym
{

  /**
   * @brief The three site tensors of the chain of a two site window.
   * @details The chain writes $H = \sum_i w_i$ for a window $w$ of two sites: the bond carries an
   * operator channel of $w$ and one copy that has not started a window yet, so the window is placed
   * once and exactly once.  The bond of the head is the trivial leg, and so is the bond of the tail,
   * so the chain closes at both ends.
   */
  struct WindowChain
  {
    Tensor head;
    Tensor middle;
    Tensor tail;
  };

  /**
   * @brief The sites of the chain that places `window` on every bond.
   * @param window The operator over the codomain (out) and the domain (in) of two sites, of
   *   trivial charge.
   * @return The head, the middle and the tail sites, over the codomain (bond, out) and the domain
   *   (in, bond) each.
   * @throws std::invalid_argument When the window does not have four legs or does not carry the
   *   trivial charge.
   */
  WindowChain window_chain(const Tensor &window);

}
