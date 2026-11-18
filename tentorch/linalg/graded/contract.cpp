#include "contract.h"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../symmetry/tree/tree.h"
#include "../../tensors/pair.h"

namespace sym
{

  void require_single_closing(const FusionCategory &cat,
                              const Sector &above,
                              const Sector &below,
                              const Sector &charge,
                              const std::string &subject,
                              const std::string &what)
  {
    if (cat.n_symbol(above, cat.dual(below), charge) > 1)
      throw std::invalid_argument(subject + " " + render(above) + " and " + render(below) +
                                  " close to " + render(charge) +
                                  " in more than one way, which " + what + " does not recouple yet");
  }

  Tensor contract(const Tensor &left,
                  const Tensor &right,
                  const std::vector<int64_t> &left_legs,
                  const std::vector<int64_t> &right_legs,
                  const Sector &charge)
  {
    // The operands are read in the order the product multiplies them in before a charge is looked
    // at, so that a legs list the two sides disagree on is refused as one.
    const auto [above, under] = paired(left, right, left_legs, right_legs);
    const FusionCategory &cat = *left.cat();
    if (cat.n_symbol(left.qtotal(), right.qtotal(), charge) == 0)
      throw std::invalid_argument("the charge " + render(charge) + " is not an outcome of " +
                                  render(left.qtotal()) + " and " + render(right.qtotal()));
    require_single_closing(cat, left.qtotal(), right.qtotal(), charge, "the charges", "a contraction");

    // The product of a tensor of charge q with one of charge r carries q (x) r, and a sum over the
    // legs between them keeps that charge.
    Tensor out(above.cat(), above.codomain(), under.domain(), charge, left.dtype(), left.device());
    for (const auto &key : above.keys())
      require_single_closing(cat, key.codomain, key.domain, above.qtotal());
    for (const auto &key : under.keys())
      require_single_closing(cat, key.codomain, key.domain, under.qtotal());
    for (const auto &key : out.keys())
      require_single_closing(cat, key.codomain, key.domain, charge);

    // The blocks of the second tensor, grouped by the root its codomain fuses to: that root is the
    // one the summed legs carry, so it has to equal the root of the domain of the first tensor.
    std::map<Sector, std::vector<std::pair<Sector, const at::Tensor *>>> rows;
    for (const auto &[key, block] : under.blocks())
      rows[key.codomain].push_back({key.domain, &block});

    for (const auto &[key, left_block] : above.blocks())
    {
      const auto found = rows.find(key.domain);
      if (found == rows.end()) continue;
      for (const auto &[domain_root, right_block] : found->second)
      {
        // The charges decide whether a pair of blocks can land in the result at all; the pairs that
        // cannot are zero, and a product of zero is what a fusion path that is not allowed carries.
        if (cat.n_symbol(key.codomain, cat.dual(domain_root), charge) == 0) continue;
        if (left_block.size(1) != right_block->size(0))
          throw std::logic_error("the two blocks over the roots " + render(key.domain) +
                                 " do not line up: " + std::to_string(left_block.size(1)) +
                                 " against " + std::to_string(right_block->size(0)));
        out.block(key.codomain, domain_root).addmm_(left_block, *right_block);
      }
    }
    return out;
  }

  Tensor contract(const Tensor &left,
                  const Tensor &right,
                  const std::vector<int64_t> &left_legs,
                  const std::vector<int64_t> &right_legs)
  {
    if (!(right.qtotal() == left.cat()->trivial()))
      throw std::invalid_argument("the second tensor of a contraction must carry the trivial charge");
    return contract(left, right, left_legs, right_legs, left.qtotal());
  }

} // namespace sym
