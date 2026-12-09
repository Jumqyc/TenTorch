// The decompositions of a per-leg tensor: every block is a dense matrix once the legs are put in
// their order, and the bond leg collects the singular triples sector by sector.
#include "flatsvd.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layout.h"

namespace sym::flat
{

  namespace
  {

    // The right legs of a split: every leg the left list leaves out, in the tensor's order.
    std::vector<int64_t> right_of(const Tensor &tensor, const std::vector<int64_t> &left)
    {
      std::vector<bool> named(static_cast<size_t>(tensor.nlegs()), false);
      for (const int64_t leg : left)
      {
        if (leg < 0 || leg >= tensor.nlegs()) throw std::invalid_argument("the split names a leg that does not exist");
        if (named.at(static_cast<size_t>(leg))) throw std::invalid_argument("the split names a leg twice");
        named.at(static_cast<size_t>(leg)) = true;
      }
      std::vector<int64_t> right;
      for (int64_t leg = 0; leg < tensor.nlegs(); ++leg)
        if (!named.at(static_cast<size_t>(leg))) right.push_back(leg);
      return right;
    }

    Sector combine(const Group &cat, const Sector &a, const Sector &b)
    {
      const std::vector<Outcome> &outcomes = cat.outcomes(a, b);
      if (outcomes.size() != 1) throw std::invalid_argument("the per-leg engine needs a fusion that is a map");
      return outcomes.front().sector;
    }

    // The charge the legs of one side of a split carry in a block.
    Sector charge_of(const Tensor &tensor, const std::vector<int64_t> &legs,
                     const std::vector<int64_t> &block_key)
    {
      Sector out = tensor.cat->trivial();
      for (const int64_t leg : legs)
        out = combine(*tensor.cat, out,
                      tensor.contribution(leg, tensor.legs.at(static_cast<size_t>(leg))
                                                 .sector(block_key.at(static_cast<size_t>(leg)))));
      return out;
    }

    // The multiplicities a side of a block carries, one per leg.
    std::vector<int64_t> shape_of(const Tensor &tensor, const std::vector<int64_t> &legs,
                                  const std::vector<int64_t> &block_key)
    {
      std::vector<int64_t> shape;
      for (const int64_t leg : legs)
        shape.push_back(tensor.legs.at(static_cast<size_t>(leg))
                          .multiplicity(block_key.at(static_cast<size_t>(leg))));
      return shape;
    }

    int64_t product_of(const std::vector<int64_t> &shape)
    {
      int64_t total = 1;
      for (const int64_t size : shape) total *= size;
      return total;
    }

    std::vector<int64_t> block_key_of(const std::vector<int64_t> &legs,
                                      const std::vector<int64_t> &block_key)
    {
      std::vector<int64_t> out;
      for (const int64_t leg : legs) out.push_back(block_key.at(static_cast<size_t>(leg)));
      return out;
    }

    Leg bond_leg(const std::shared_ptr<const Group> &cat, const std::map<Sector, int64_t> &multiplets)
    {
      if (multiplets.empty()) return Leg(cat, {cat->trivial()}, {1});
      std::vector<Sector> sectors;
      std::vector<int64_t> counts;
      for (const auto &[sector, count] : multiplets)
      {
        sectors.push_back(sector);
        counts.push_back(count);
      }
      return Leg(cat, std::move(sectors), std::move(counts));
    }

    // One block of the split: its singular triples and where its kept ones land on the bond.
    struct Factor
    {
      Sector bond = {};
      at::Tensor u;
      at::Tensor values;
      at::Tensor vh;
      int64_t kept = 0;
      int64_t offset = 0;
      std::vector<int64_t> left_key;
      std::vector<int64_t> right_key;
    };

  } // namespace

  Split svd(const Tensor &tensor,
            const std::vector<int64_t> &left,
            const std::optional<int64_t> max_bond,
            const double tol,
            const int64_t absorb)
  {
    if (max_bond.has_value() && *max_bond < 1)
      throw std::invalid_argument("a bond needs at least one multiplet");
    if (absorb < 0 || absorb > 3)
      throw std::invalid_argument("the values are absorbed in 0, 1, 2 or 3 ways, not " +
                                  std::to_string(absorb));
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<Factor> factors;
    for (const auto &[key, data] : tensor.blocks)
    {
      std::vector<int64_t> order = left;
      order.insert(order.end(), right.begin(), right.end());
      const std::vector<int64_t> left_shape = shape_of(tensor, left, key);
      const std::vector<int64_t> right_shape = shape_of(tensor, right, key);
      const at::Tensor matrix =
        data.permute(order).contiguous().reshape({product_of(left_shape), product_of(right_shape)});
      auto [u, values, vh] = at::linalg_svd(matrix, false);
      Factor factor;
      factor.bond = charge_of(tensor, right, key);
      factor.u = std::move(u);
      factor.values = std::move(values);
      factor.vh = std::move(vh);
      factor.left_key = block_key_of(left, key);
      factor.right_key = block_key_of(right, key);
      factors.push_back(std::move(factor));
    }
    // Rank every singular value of every block together, drop the small ones and cap the survivors.
    struct Candidate
    {
      double value = 0.0;
      size_t factor = 0;
      int64_t index = 0;
    };
    std::vector<Candidate> candidates;
    for (size_t at = 0; at < factors.size(); ++at)
    {
      const at::Tensor host = factors.at(at).values.to(at::kCPU).to(at::kDouble).contiguous();
      const double *values = host.data_ptr<double>();
      for (int64_t index = 0; index < static_cast<int64_t>(host.numel()); ++index)
        candidates.push_back(Candidate{values[index], at, index});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate &a, const Candidate &b) { return a.value > b.value; });
    while (!candidates.empty() && candidates.back().value <= tol) candidates.pop_back();
    if (max_bond.has_value() && static_cast<int64_t>(candidates.size()) > *max_bond)
      candidates.resize(static_cast<size_t>(*max_bond));
    for (const Candidate &candidate : candidates)
      factors.at(candidate.factor).kept = std::max(factors.at(candidate.factor).kept, candidate.index + 1);
    std::map<Sector, int64_t> multiplets;
    for (const Factor &factor : factors)
      if (factor.kept > 0) multiplets[factor.bond] += factor.kept;
    std::map<Sector, int64_t> next;
    for (Factor &factor : factors)
    {
      factor.offset = next[factor.bond];
      next[factor.bond] += factor.kept;
    }
    const Leg bond = bond_leg(tensor.cat, multiplets);
    std::vector<Leg> first_legs;
    std::vector<bool> first_above;
    for (const int64_t leg : left)
    {
      first_legs.push_back(tensor.legs.at(static_cast<size_t>(leg)));
      first_above.push_back(tensor.above.at(static_cast<size_t>(leg)));
    }
    first_legs.push_back(bond);
    first_above.push_back(true);
    std::vector<Leg> second_legs{bond};
    std::vector<bool> second_above{false};
    for (const int64_t leg : right)
    {
      second_legs.push_back(tensor.legs.at(static_cast<size_t>(leg)));
      second_above.push_back(tensor.above.at(static_cast<size_t>(leg)));
    }
    Tensor first = empty(tensor.cat, std::move(first_legs), std::move(first_above), tensor.qtotal);
    Tensor second = empty(tensor.cat, std::move(second_legs), std::move(second_above),
                          tensor.cat->trivial());
    at::Tensor values = at::zeros({bond.multiplets()}, at::TensorOptions().dtype(at::kComplexDouble));
    std::map<Sector, int64_t> placed;
    int64_t run = 0;
    for (const auto &[sector, count] : multiplets)
    {
      placed[sector] = run;
      run += count;
    }
    for (const Factor &factor : factors)
    {
      if (factor.kept == 0) continue;
      const int64_t bond_block = block_of(bond, factor.bond);
      const int64_t bond_count = bond.multiplicity(bond_block);
      const std::vector<int64_t> left_shape = shape_of(tensor, left, [&]
      {
        std::vector<int64_t> full(static_cast<size_t>(tensor.nlegs()), 0);
        for (size_t at = 0; at < left.size(); ++at) full.at(static_cast<size_t>(left.at(at))) = factor.left_key.at(at);
        for (size_t at = 0; at < right.size(); ++at) full.at(static_cast<size_t>(right.at(at))) = factor.right_key.at(at);
        return full;
      }());
      const std::vector<int64_t> right_shape = shape_of(tensor, right, [&]
      {
        std::vector<int64_t> full(static_cast<size_t>(tensor.nlegs()), 0);
        for (size_t at = 0; at < left.size(); ++at) full.at(static_cast<size_t>(left.at(at))) = factor.left_key.at(at);
        for (size_t at = 0; at < right.size(); ++at) full.at(static_cast<size_t>(right.at(at))) = factor.right_key.at(at);
        return full;
      }());
      at::Tensor u = factor.u.narrow(1, 0, factor.kept);
      at::Tensor vh = factor.vh.narrow(0, 0, factor.kept);
      const at::Tensor kept_values = factor.values.narrow(0, 0, factor.kept);
      if (absorb == 3)
      {
        u = u * kept_values.sqrt();
        vh = kept_values.sqrt().unsqueeze(1) * vh;
      }
      else if (absorb == 1)
      {
        u = u * kept_values;
      }
      else if (absorb == 2)
      {
        vh = kept_values.unsqueeze(1) * vh;
      }
      std::vector<int64_t> first_key = factor.left_key;
      first_key.push_back(bond_block);
      std::vector<int64_t> u_shape = left_shape;
      u_shape.push_back(factor.kept);
      at::Tensor &first_block = first.blocks.at(first_key);
      first_block.narrow(first_block.dim() - 1, factor.offset, factor.kept).copy_(u.reshape(u_shape));
      std::vector<int64_t> second_key{bond_block};
      second_key.insert(second_key.end(), factor.right_key.begin(), factor.right_key.end());
      std::vector<int64_t> vh_shape{factor.kept};
      vh_shape.insert(vh_shape.end(), right_shape.begin(), right_shape.end());
      at::Tensor &second_block = second.blocks.at(second_key);
      second_block.narrow(0, factor.offset, factor.kept).copy_(vh.reshape(vh_shape));
      values.narrow(0, placed.at(factor.bond) + factor.offset, factor.kept)
        .copy_(kept_values.to(at::kComplexDouble));
      (void)bond_count;
    }
    return Split{std::move(first), std::move(values), std::move(second)};
  }

  Split svd(const Tensor &tensor, const std::optional<int64_t> max_bond, const double tol,
            const int64_t absorb)
  {
    std::vector<int64_t> left;
    for (int64_t leg = 0; leg < tensor.nlegs(); ++leg)
      if (tensor.above.at(static_cast<size_t>(leg))) left.push_back(leg);
    return svd(tensor, left, max_bond, tol, absorb);
  }

  at::Tensor svdvals(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    return svd(tensor, left, std::nullopt, 0.0, 0).values;
  }

  namespace
  {

    // The two factors of a decomposition whose bond sectors are the right charges of the blocks.
    Decomposition assemble(const Tensor &tensor, const std::vector<int64_t> &left,
                           const std::vector<int64_t> &right,
                           const std::vector<std::vector<int64_t>> &left_keys,
                           const std::vector<std::vector<int64_t>> &right_keys,
                           const std::vector<Sector> &bond_sectors,
                           const std::vector<at::Tensor> &first_blocks,
                           const std::vector<at::Tensor> &second_blocks,
                           const std::vector<int64_t> &kept)
    {
      std::map<Sector, int64_t> multiplets;
      for (size_t at = 0; at < kept.size(); ++at)
        if (kept.at(at) > 0) multiplets[bond_sectors.at(at)] += kept.at(at);
      std::map<Sector, int64_t> next;
      std::vector<int64_t> offset(kept.size(), 0);
      for (size_t at = 0; at < kept.size(); ++at)
      {
        offset.at(at) = next[bond_sectors.at(at)];
        next[bond_sectors.at(at)] += kept.at(at);
      }
      const Leg bond = bond_leg(tensor.cat, multiplets);
      std::vector<Leg> first_legs;
      std::vector<bool> first_above;
      for (const int64_t leg : left)
      {
        first_legs.push_back(tensor.legs.at(static_cast<size_t>(leg)));
        first_above.push_back(tensor.above.at(static_cast<size_t>(leg)));
      }
      first_legs.push_back(bond);
      first_above.push_back(true);
      std::vector<Leg> second_legs{bond};
      std::vector<bool> second_above{false};
      for (const int64_t leg : right)
      {
        second_legs.push_back(tensor.legs.at(static_cast<size_t>(leg)));
        second_above.push_back(tensor.above.at(static_cast<size_t>(leg)));
      }
      Tensor first = empty(tensor.cat, std::move(first_legs), std::move(first_above), tensor.qtotal);
      Tensor second = empty(tensor.cat, std::move(second_legs), std::move(second_above),
                            tensor.cat->trivial());
      for (size_t at = 0; at < kept.size(); ++at)
      {
        if (kept.at(at) == 0) continue;
        const int64_t bond_block = block_of(bond, bond_sectors.at(at));
        std::vector<int64_t> first_key = left_keys.at(at);
        first_key.push_back(bond_block);
        std::vector<int64_t> second_key{bond_block};
        second_key.insert(second_key.end(), right_keys.at(at).begin(), right_keys.at(at).end());
        at::Tensor &first_block = first.blocks.at(first_key);
        const int64_t first_dim = first_block.dim() - 1;
        first_block.narrow(first_dim, offset.at(at), kept.at(at)).copy_(first_blocks.at(at));
        at::Tensor &second_block = second.blocks.at(second_key);
        second_block.narrow(0, offset.at(at), kept.at(at)).copy_(second_blocks.at(at));
      }
      return Decomposition{std::move(first), std::move(second)};
    }

    // The blocks of a split, once each: the left and right keys and the matrix every block makes.
    struct Block
    {
      std::vector<int64_t> left_key;
      std::vector<int64_t> right_key;
      Sector bond = {};
      at::Tensor matrix;
      std::vector<int64_t> left_shape;
      std::vector<int64_t> right_shape;
    };

    std::vector<Block> blocks_of(const Tensor &tensor, const std::vector<int64_t> &left,
                                 const std::vector<int64_t> &right)
    {
      std::vector<Block> blocks;
      for (const auto &[key, data] : tensor.blocks)
      {
        Block block;
        std::vector<int64_t> order = left;
        order.insert(order.end(), right.begin(), right.end());
        block.left_shape = shape_of(tensor, left, key);
        block.right_shape = shape_of(tensor, right, key);
        block.bond = charge_of(tensor, right, key);
        block.matrix = data.permute(order).contiguous().reshape(
          {product_of(block.left_shape), product_of(block.right_shape)});
        block.left_key = block_key_of(left, key);
        block.right_key = block_key_of(right, key);
        blocks.push_back(std::move(block));
      }
      return blocks;
    }

  } // namespace

  Decomposition qr(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<Block> blocks = blocks_of(tensor, left, right);
    std::vector<std::vector<int64_t>> left_keys;
    std::vector<std::vector<int64_t>> right_keys;
    std::vector<Sector> bond_sectors;
    std::vector<at::Tensor> first_blocks;
    std::vector<at::Tensor> second_blocks;
    std::vector<int64_t> kept;
    for (Block &block : blocks)
    {
      auto [q, r] = at::linalg_qr(block.matrix, "reduced");
      std::vector<int64_t> q_shape = block.left_shape;
      q_shape.push_back(q.size(1));
      std::vector<int64_t> r_shape{r.size(0)};
      r_shape.insert(r_shape.end(), block.right_shape.begin(), block.right_shape.end());
      left_keys.push_back(block.left_key);
      right_keys.push_back(block.right_key);
      bond_sectors.push_back(block.bond);
      first_blocks.push_back(q.reshape(q_shape));
      second_blocks.push_back(r.reshape(r_shape));
      kept.push_back(q.size(1));
    }
    return assemble(tensor, left, right, left_keys, right_keys, bond_sectors, first_blocks, second_blocks, kept);
  }

  Decomposition rq(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<Block> blocks = blocks_of(tensor, left, right);
    std::vector<std::vector<int64_t>> left_keys;
    std::vector<std::vector<int64_t>> right_keys;
    std::vector<Sector> bond_sectors;
    std::vector<at::Tensor> first_blocks;
    std::vector<at::Tensor> second_blocks;
    std::vector<int64_t> kept;
    for (Block &block : blocks)
    {
      // The RQ of a matrix is the QR of its transpose, turned back around.
      auto [q, r] = at::linalg_qr(block.matrix.transpose(0, 1), "reduced");
      at::Tensor first = r.transpose(0, 1);
      at::Tensor second = q.transpose(0, 1);
      std::vector<int64_t> first_shape = block.left_shape;
      first_shape.push_back(first.size(1));
      std::vector<int64_t> second_shape{second.size(0)};
      second_shape.insert(second_shape.end(), block.right_shape.begin(), block.right_shape.end());
      left_keys.push_back(block.left_key);
      right_keys.push_back(block.right_key);
      bond_sectors.push_back(block.bond);
      first_blocks.push_back(first.reshape(first_shape));
      second_blocks.push_back(second.reshape(second_shape));
      kept.push_back(second.size(0));
    }
    return assemble(tensor, left, right, left_keys, right_keys, bond_sectors, first_blocks, second_blocks, kept);
  }

} // namespace sym::flat