// The decompositions of a per-leg tensor: the legs on one side of a split fix the rows of a block
// matrix, and the charge of the other side fixes where its columns land on the bond.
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

    // One block of a group: where its columns sit in the group's stacked matrix.
    struct Part
    {
      std::vector<int64_t> right_key;
      std::vector<int64_t> right_shape;
      int64_t rows = 0;
      int64_t cols = 0;
      int64_t offset = 0;  // the first column in the stacked matrix
    };

    // The blocks that share a left sector tuple and a bond sector: one stacked matrix, one
    // decomposition.  Its rows are the multiplicities of the left legs, its columns the
    // multiplicities of every right block of the group laid side by side.
    struct Group
    {
      std::vector<int64_t> left_key;
      std::vector<int64_t> left_shape;
      Sector bond = {};
      std::vector<Part> parts;
      at::Tensor u;
      at::Tensor values;
      at::Tensor vh;
      int64_t rows = 0;
      int64_t cols = 0;
      int64_t kept = 0;
      int64_t offset = 0;  // the first multiplet of the group inside its bond sector
    };

    // The order a group is laid out in: by its left sector tuple, then by its bond sector.
    std::vector<int64_t> ordered_groups(const std::vector<Group> &groups)
    {
      std::vector<int64_t> order(groups.size());
      for (size_t at = 0; at < order.size(); ++at) order.at(at) = static_cast<int64_t>(at);
      std::stable_sort(order.begin(), order.end(), [&](const int64_t a, const int64_t b)
      {
        const std::vector<int64_t> &one = groups.at(static_cast<size_t>(a)).left_key;
        const std::vector<int64_t> &other = groups.at(static_cast<size_t>(b)).left_key;
        if (one != other) return std::lexicographical_compare(one.begin(), one.end(), other.begin(), other.end());
        return groups.at(static_cast<size_t>(a)).bond < groups.at(static_cast<size_t>(b)).bond;
      });
      return order;
    }

    // The stacked matrix a group decomposes: the blocks' matrices side by side.
    at::Tensor stacked(const Tensor &tensor, const std::vector<int64_t> &left,
                       const std::vector<int64_t> &right, Group &group)
    {
      at::Tensor matrix = at::zeros({group.rows, group.cols}, at::TensorOptions().dtype(at::kComplexDouble));
      for (Part &part : group.parts)
      {
        std::vector<int64_t> left_key = group.left_key;
        std::vector<int64_t> full(static_cast<size_t>(tensor.nlegs()), 0);
        for (size_t at = 0; at < left.size(); ++at) full.at(static_cast<size_t>(left.at(at))) = left_key.at(at);
        for (size_t at = 0; at < right.size(); ++at) full.at(static_cast<size_t>(right.at(at))) = part.right_key.at(at);
        std::vector<int64_t> order = left;
        order.insert(order.end(), right.begin(), right.end());
        const std::vector<int64_t> left_shape = shape_of(tensor, left, full);
        const std::vector<int64_t> right_shape = shape_of(tensor, right, full);
        const at::Tensor data = tensor.blocks.at(full);
        const at::Tensor block = data.permute(order).contiguous().reshape(
          {product_of(left_shape), product_of(right_shape)});
        matrix.narrow(1, part.offset, part.cols).copy_(block);
      }
      return matrix;
    }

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
    // Group the blocks by their left sector tuple and their bond sector.
    std::vector<Group> groups;
    std::map<std::pair<std::vector<int64_t>, Sector>, int64_t> index;
    for (const auto &[key, data] : tensor.blocks)
    {
      const std::vector<int64_t> left_key = block_key_of(left, key);
      const Sector bond = charge_of(tensor, right, key);
      const auto found = index.find({left_key, bond});
      int64_t group = 0;
      if (found == index.end())
      {
        group = static_cast<int64_t>(groups.size());
        index.emplace(std::make_pair(left_key, bond), group);
        Group fresh;
        fresh.left_key = left_key;
        fresh.left_shape = shape_of(tensor, left, key);
        fresh.bond = bond;
        fresh.rows = product_of(fresh.left_shape);
        groups.push_back(std::move(fresh));
      }
      else group = found->second;
      Part part;
      part.right_key = block_key_of(right, key);
      part.right_shape = shape_of(tensor, right, key);
      part.rows = groups.at(static_cast<size_t>(group)).rows;
      part.cols = product_of(part.right_shape);
      part.offset = groups.at(static_cast<size_t>(group)).cols;
      groups.at(static_cast<size_t>(group)).cols += part.cols;
      groups.at(static_cast<size_t>(group)).parts.push_back(std::move(part));
    }
    for (Group &group : groups)
    {
      const at::Tensor matrix = stacked(tensor, left, right, group);
      auto [u, values, vh] = at::linalg_svd(matrix, false);
      group.u = u;
      group.values = values;
      group.vh = vh;
    }
    // Rank every singular value of every group together, drop the small ones and cap the
    // survivors; a group's kept values are a leading run of its own descending values.
    struct Candidate
    {
      double value = 0.0;
      size_t group = 0;
      int64_t rank = 0;
    };
    std::vector<Candidate> candidates;
    for (size_t at = 0; at < groups.size(); ++at)
    {
      const at::Tensor host = groups.at(at).values.to(at::kCPU).to(at::kDouble).contiguous();
      const double *values = host.data_ptr<double>();
      for (int64_t rank = 0; rank < static_cast<int64_t>(host.numel()); ++rank)
        candidates.push_back(Candidate{values[rank], at, rank});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate &a, const Candidate &b) { return a.value > b.value; });
    while (!candidates.empty() && candidates.back().value <= tol) candidates.pop_back();
    if (max_bond.has_value() && static_cast<int64_t>(candidates.size()) > *max_bond)
      candidates.resize(static_cast<size_t>(*max_bond));
    for (const Candidate &candidate : candidates)
      groups.at(candidate.group).kept = std::max(groups.at(candidate.group).kept, candidate.rank + 1);
    // The bond sectors collect the groups that share a far-side charge, in a fixed order.
    const std::vector<int64_t> order = ordered_groups(groups);
    std::map<Sector, int64_t> multiplets;
    std::map<Sector, int64_t> next;
    for (const int64_t at : order)
    {
      Group &group = groups.at(static_cast<size_t>(at));
      group.offset = next[group.bond];
      next[group.bond] += group.kept;
      if (group.kept > 0) multiplets[group.bond] += group.kept;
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
    for (const int64_t at : order)
    {
      Group &group = groups.at(static_cast<size_t>(at));
      if (group.kept == 0) continue;
      const int64_t bond_block = block_of(bond, group.bond);
      at::Tensor u = group.u.narrow(1, 0, group.kept);
      at::Tensor vh = group.vh.narrow(0, 0, group.kept);
      const at::Tensor kept_values = group.values.narrow(0, 0, group.kept);
      if (absorb == 3)
      {
        u = u * kept_values.sqrt();
        vh = kept_values.sqrt().unsqueeze(1) * vh;
      }
      else if (absorb == 1) u = u * kept_values;
      else if (absorb == 2) vh = kept_values.unsqueeze(1) * vh;
      std::vector<int64_t> first_key = group.left_key;
      first_key.push_back(bond_block);
      at::Tensor &first_block = first.blocks.at(first_key);
      std::vector<int64_t> u_shape = group.left_shape;
      u_shape.push_back(group.kept);
      first_block.narrow(first_block.dim() - 1, group.offset, group.kept).copy_(u.reshape(u_shape));
      for (const Part &part : group.parts)
      {
        std::vector<int64_t> second_key{bond_block};
        second_key.insert(second_key.end(), part.right_key.begin(), part.right_key.end());
        at::Tensor &second_block = second.blocks.at(second_key);
        std::vector<int64_t> piece_shape{group.kept};
        piece_shape.insert(piece_shape.end(), part.right_shape.begin(), part.right_shape.end());
        const at::Tensor piece = vh.narrow(1, part.offset, part.cols).contiguous().reshape(piece_shape);
        second_block.narrow(0, group.offset, group.kept).copy_(piece);
      }
      values.narrow(0, placed.at(group.bond) + group.offset, group.kept)
        .copy_(kept_values.to(at::kComplexDouble));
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

    // The blocks of a split, grouped by their left sector tuple and their bond sector, with the
    // stacked matrix of each group.
    std::vector<Group> grouped(const Tensor &tensor, const std::vector<int64_t> &left,
                               const std::vector<int64_t> &right)
    {
      std::vector<Group> groups;
      std::map<std::pair<std::vector<int64_t>, Sector>, int64_t> index;
      for (const auto &[key, data] : tensor.blocks)
      {
        const std::vector<int64_t> left_key = block_key_of(left, key);
        const Sector bond = charge_of(tensor, right, key);
        const auto found = index.find({left_key, bond});
        int64_t group = 0;
        if (found == index.end())
        {
          group = static_cast<int64_t>(groups.size());
          index.emplace(std::make_pair(left_key, bond), group);
          Group fresh;
          fresh.left_key = left_key;
          fresh.left_shape = shape_of(tensor, left, key);
          fresh.bond = bond;
          fresh.rows = product_of(fresh.left_shape);
          groups.push_back(std::move(fresh));
        }
        else group = found->second;
        Part part;
        part.right_key = block_key_of(right, key);
        part.right_shape = shape_of(tensor, right, key);
        part.rows = groups.at(static_cast<size_t>(group)).rows;
        part.cols = product_of(part.right_shape);
        part.offset = groups.at(static_cast<size_t>(group)).cols;
        groups.at(static_cast<size_t>(group)).cols += part.cols;
        groups.at(static_cast<size_t>(group)).parts.push_back(std::move(part));
      }
      for (Group &group : groups) group.u = stacked(tensor, left, right, group);
      return groups;
    }

    // The two factors and the bond they share, placed on the groups' offsets.
    Decomposition assembled(const Tensor &tensor, const std::vector<int64_t> &left,
                            const std::vector<int64_t> &right, const std::vector<int64_t> &order,
                            std::vector<Group> &groups,
                            const std::vector<at::Tensor> &firsts,
                            const std::vector<at::Tensor> &seconds)
    {
      std::map<Sector, int64_t> multiplets;
      std::map<Sector, int64_t> next;
      for (const int64_t at : order)
      {
        Group &group = groups.at(static_cast<size_t>(at));
        group.offset = next[group.bond];
        next[group.bond] += group.kept;
        if (group.kept > 0) multiplets[group.bond] += group.kept;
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
      std::map<Sector, int64_t> placed;
      int64_t run = 0;
      for (const auto &[sector, count] : multiplets)
      {
        placed[sector] = run;
        run += count;
      }
      for (const int64_t at : order)
      {
        Group &group = groups.at(static_cast<size_t>(at));
        if (group.kept == 0) continue;
        const int64_t bond_block = block_of(bond, group.bond);
        std::vector<int64_t> first_key = group.left_key;
        first_key.push_back(bond_block);
        at::Tensor &first_block = first.blocks.at(first_key);
        const at::Tensor &one = firsts.at(static_cast<size_t>(at));
        std::vector<int64_t> one_shape = group.left_shape;
        one_shape.push_back(group.kept);
        first_block.narrow(first_block.dim() - 1, group.offset, group.kept)
          .copy_(one.narrow(0, 0, group.kept).reshape(one_shape));
        for (const Part &part : group.parts)
        {
          std::vector<int64_t> second_key{bond_block};
          second_key.insert(second_key.end(), part.right_key.begin(), part.right_key.end());
          at::Tensor &second_block = second.blocks.at(second_key);
          std::vector<int64_t> piece_shape{group.kept};
          piece_shape.insert(piece_shape.end(), part.right_shape.begin(), part.right_shape.end());
          second_block.narrow(0, group.offset, group.kept)
            .copy_(seconds.at(static_cast<size_t>(at)).narrow(1, part.offset, part.cols)
                     .contiguous().reshape(piece_shape));
        }
      }
      return Decomposition{std::move(first), std::move(second)};
    }

  } // namespace

  Decomposition qr(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<Group> groups = grouped(tensor, left, right);
    std::vector<at::Tensor> firsts;
    std::vector<at::Tensor> seconds;
    for (Group &group : groups)
    {
      auto [q, r] = at::linalg_qr(group.u, "reduced");
      group.kept = q.size(1);
      firsts.push_back(std::move(q));
      seconds.push_back(std::move(r));
    }
    const std::vector<int64_t> order = ordered_groups(groups);
    return assembled(tensor, left, right, order, groups, firsts, seconds);
  }

  Decomposition rq(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<Group> groups = grouped(tensor, left, right);
    std::vector<at::Tensor> firsts;
    std::vector<at::Tensor> seconds;
    for (Group &group : groups)
    {
      auto [q, r] = at::linalg_qr(group.u.transpose(0, 1), "reduced");
      group.kept = q.size(1);
      firsts.push_back(r.transpose(0, 1));
      seconds.push_back(q.transpose(0, 1));
    }
    const std::vector<int64_t> order = ordered_groups(groups);
    return assembled(tensor, left, right, order, groups, firsts, seconds);
  }

} // namespace sym::flat
