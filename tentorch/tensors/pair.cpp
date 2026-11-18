// The two-tensor reading: checking two operands over one space, and bringing both to the order a
// block product multiplies them in.
#include "pair.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../symmetry/tree/tree.h"

namespace sym
{

  namespace
  {

    // The legs a list leaves out, in their original order.
    std::vector<int64_t> without(int64_t total, const std::vector<int64_t> &taken)
    {
      std::vector<bool> named(static_cast<size_t>(total), false);
      for (const int64_t leg : taken) named.at(static_cast<size_t>(leg)) = true;
      std::vector<int64_t> out;
      out.reserve(static_cast<size_t>(total) - taken.size());
      for (int64_t leg = 0; leg < total; ++leg)
        if (!named.at(static_cast<size_t>(leg))) out.push_back(leg);
      return out;
    }

    // One side's list of summed legs: in range and named once.
    void check_side(const Tensor &tensor, const std::vector<int64_t> &legs, const char *side)
    {
      std::vector<bool> named(static_cast<size_t>(tensor.nlegs()), false);
      for (const int64_t leg : legs)
      {
        if (leg < 0 || leg >= tensor.nlegs())
          throw std::invalid_argument("the leg " + std::to_string(leg) + " of the " + side +
                                      " tensor is out of range of its " +
                                      std::to_string(tensor.nlegs()) + " legs");
        if (named.at(static_cast<size_t>(leg)))
          throw std::invalid_argument("the leg " + std::to_string(leg) + " of the " + side +
                                      " tensor is summed twice");
        named.at(static_cast<size_t>(leg)) = true;
      }
    }

    // Everything the two operands of a product must agree on before their blocks can meet.
    void check_pairs(const Tensor &left,
                     const Tensor &right,
                     const std::vector<int64_t> &left_legs,
                     const std::vector<int64_t> &right_legs)
    {
      if (!same_group(*left.cat(), *right.cat()))
        throw std::invalid_argument("a contraction needs both tensors over one category");
      if (left.dtype() != right.dtype())
        throw std::invalid_argument("a contraction needs both tensors of one scalar type");
      if (left_legs.size() != right_legs.size())
        throw std::invalid_argument("the two legs of a contraction must be given in pairs, got " +
                                    std::to_string(left_legs.size()) + " and " +
                                    std::to_string(right_legs.size()));
      check_side(left, left_legs, "first");
      check_side(right, right_legs, "second");
      // A summed leg is one index of both factors, so the two legs of a pair index one space.
      const std::vector<Leg> left_all = left.legs();
      const std::vector<Leg> right_all = right.legs();
      for (size_t at = 0; at < left_legs.size(); ++at)
      {
        const Leg &one = left_all.at(static_cast<size_t>(left_legs.at(at)));
        const Leg &other = right_all.at(static_cast<size_t>(right_legs.at(at)));
        if (!(one == other))
          throw std::invalid_argument(
            "the pair at position " + std::to_string(at) + " joins the leg " +
            std::to_string(left_legs.at(at)) + " of the first tensor, over " +
            render_list(one.sectors()) + ", to the leg " + std::to_string(right_legs.at(at)) +
            " of the second, over " + render_list(other.sectors()) +
            ", and the two do not name one space");
      }
    }

    // The two operands at the layout the block product reads; `check_pairs` has to have run.
    std::pair<Tensor, Tensor> laid_out(const Tensor &left,
                                       const Tensor &right,
                                       const std::vector<int64_t> &left_legs,
                                       const std::vector<int64_t> &right_legs)
    {
      // A block product sums the columns of the left factor against the rows of the right one, so the
      // summed legs come to the last legs of the domain of the first tensor and the first legs of the
      // codomain of the second, in the order the pairs come in.  The legs left open of the second
      // tensor follow in the reverse of their own order, which is where its boundary holds them.  A
      // tensor that already sits that way is not rewritten, and a side that has to reorder its legs
      // into that order reads them again, which is a recoupling and no exchange: a contraction is a
      // composition, so no two strands of one operand cross.
      std::vector<int64_t> open = without(right.nlegs(), right_legs);
      std::reverse(open.begin(), open.end());
      return {left.transpose(without(left.nlegs(), left_legs), left_legs),
              right.transpose(right_legs, open)};
    }

  } // namespace

  std::pair<Tensor, Tensor> paired(const Tensor &left,
                                   const Tensor &right,
                                   const std::vector<int64_t> &left_legs,
                                   const std::vector<int64_t> &right_legs)
  {
    check_pairs(left, right, left_legs, right_legs);
    return laid_out(left, right, left_legs, right_legs);
  }

} // namespace sym
