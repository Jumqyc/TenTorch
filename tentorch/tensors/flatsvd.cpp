// The decompositions of a per-leg tensor: the legs of a split are a matrix once the blocks are laid
// in their charge sector, and the bond of each sector carries the kept singular or triangular
// factors of that sector's matrix.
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

    Leg bond_leg(const std::shared_ptr<const Group> &cat, const std::map<::sym::Sector, int64_t> &multiplets)
    {
      if (multiplets.empty()) return Leg(cat, {cat->trivial()}, {1});
      std::vector<::sym::Sector> sectors;
      std::vector<int64_t> counts;
      for (const auto &[sector, count] : multiplets)
      {
        sectors.push_back(sector);
        counts.push_back(count);
      }
      return Leg(cat, std::move(sectors), std::move(counts));
    }

    // One block of a sector's matrix: its place among the left rows and the right columns.
    struct Part
    {
      std::vector<int64_t> key;
      std::vector<int64_t> row_shape;
      std::vector<int64_t> column_shape;
      int64_t row = 0;
      int64_t column = 0;
    };

    // The blocks of one bond sector, laid as one matrix: the rows of every left block at their
    // offsets, the columns of every right block at theirs.
    struct SectorBlock
    {
      ::sym::Sector bond = {};
      std::vector<Part> parts;
      std::vector<std::vector<int64_t>> left_keys;
      std::vector<std::vector<int64_t>> right_keys;
      std::vector<int64_t> left_offsets;
      std::vector<int64_t> right_offsets;
      at::Tensor matrix;
      at::Tensor u;
      at::Tensor values;
      at::Tensor vh;
      int64_t rows = 0;
      int64_t columns = 0;
      int64_t kept = 0;
    };

  } // namespace

  namespace
  {

    // The sectors of a split, each with its matrix laid out.
    std::vector<SectorBlock> sectors_of(const Tensor &tensor, const std::vector<int64_t> &left,
                                   const std::vector<int64_t> &right)
    {
      std::vector<SectorBlock> sectors;
      std::map<::sym::Sector, int64_t> index;
      std::map<std::pair<Sector, std::vector<int64_t>>, int64_t> left_row;
      std::map<std::pair<Sector, std::vector<int64_t>>, int64_t> right_column;
      for (const auto &[key, data] : tensor.blocks)
      {
        const ::sym::Sector bond = charge_of(tensor, right, key);
        const std::vector<int64_t> left_key = block_key_of(left, key);
        const std::vector<int64_t> right_key = block_key_of(right, key);
        const std::vector<int64_t> left_shape = shape_of(tensor, left, key);
        const std::vector<int64_t> right_shape = shape_of(tensor, right, key);
        auto found = index.find(bond);
        int64_t at = 0;
        if (found == index.end())
        {
          at = static_cast<int64_t>(sectors.size());
          index.emplace(bond, at);
          SectorBlock fresh;
          fresh.bond = bond;
          sectors.push_back(std::move(fresh));
        }
        else at = found->second;
        SectorBlock &sector = sectors.at(static_cast<size_t>(at));
        const auto row = left_row.find({bond, left_key});
        if (row == left_row.end())
        {
          left_row.emplace(std::make_pair(bond, left_key), static_cast<int64_t>(sector.left_keys.size()));
          sector.left_keys.push_back(left_key);
          sector.left_offsets.push_back(sector.rows);
          sector.rows += product_of(left_shape);
        }
        const auto column = right_column.find({bond, right_key});
        if (column == right_column.end())
        {
          right_column.emplace(std::make_pair(bond, right_key), static_cast<int64_t>(sector.right_keys.size()));
          sector.right_keys.push_back(right_key);
          sector.right_offsets.push_back(sector.columns);
          sector.columns += product_of(right_shape);
        }
        Part part;
        part.key = key;
        part.row_shape = left_shape;
        part.column_shape = right_shape;
        part.row = sector.left_offsets.at(static_cast<size_t>(
          left_row.at({bond, left_key})));
        part.column = sector.right_offsets.at(static_cast<size_t>(
          right_column.at({bond, right_key})));
        sector.parts.push_back(std::move(part));
      }
      for (SectorBlock &sector : sectors)
      {
        sector.matrix = at::zeros({sector.rows, sector.columns},
                                  at::TensorOptions().dtype(at::kComplexDouble));
        for (const Part &part : sector.parts)
        {
          const std::vector<int64_t> &left_key = [&]
          {
            for (size_t at = 0; at < sector.left_keys.size(); ++at)
              if (sector.left_offsets.at(at) == part.row) return sector.left_keys.at(at);
            throw std::logic_error("a block lost its left key");
          }();
          const std::vector<int64_t> &right_key = [&]
          {
            for (size_t at = 0; at < sector.right_keys.size(); ++at)
              if (sector.right_offsets.at(at) == part.column) return sector.right_keys.at(at);
            throw std::logic_error("a block lost its right key");
          }();
          std::vector<int64_t> full(static_cast<size_t>(tensor.nlegs()), 0);
          for (size_t at = 0; at < left.size(); ++at) full.at(static_cast<size_t>(left.at(at))) = left_key.at(at);
          for (size_t at = 0; at < right.size(); ++at) full.at(static_cast<size_t>(right.at(at))) = right_key.at(at);
          std::vector<int64_t> order = left;
          order.insert(order.end(), right.begin(), right.end());
          const at::Tensor block = tensor.blocks.at(full).permute(order).contiguous().reshape(
            {product_of(part.row_shape), product_of(part.column_shape)});
          sector.matrix.narrow(0, part.row, product_of(part.row_shape))
            .narrow(1, part.column, product_of(part.column_shape)).copy_(block);
        }
      }
      return sectors;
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
    std::vector<SectorBlock> sectors = sectors_of(tensor, left, right);
    for (SectorBlock &sector : sectors)
    {
      auto [u, values, vh] = at::linalg_svd(sector.matrix, false);
      sector.u = u;
      sector.values = values;
      sector.vh = vh;
    }
    // The values of every sector are ranked together, across sectors.
    struct Candidate
    {
      double value = 0.0;
      size_t sector = 0;
      int64_t rank = 0;
    };
    std::vector<Candidate> candidates;
    for (size_t at = 0; at < sectors.size(); ++at)
    {
      const at::Tensor host = sectors.at(at).values.to(at::kCPU).to(at::kDouble).contiguous();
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
      sectors.at(candidate.sector).kept =
        std::max(sectors.at(candidate.sector).kept, candidate.rank + 1);
    std::map<::sym::Sector, int64_t> multiplets;
    for (const SectorBlock &sector : sectors)
      if (sector.kept > 0) multiplets[sector.bond] += sector.kept;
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
    std::map<::sym::Sector, int64_t> placed;
    int64_t run = 0;
    for (const auto &[sector, count] : multiplets)
    {
      placed[sector] = run;
      run += count;
    }
    for (const SectorBlock &sector : sectors)
    {
      if (sector.kept == 0) continue;
      const int64_t bond_block = block_of(bond, sector.bond);
      at::Tensor u = sector.u.narrow(1, 0, sector.kept);
      at::Tensor vh = sector.vh.narrow(0, 0, sector.kept);
      const at::Tensor kept_values = sector.values.narrow(0, 0, sector.kept);
      if (absorb == 3)
      {
        u = u * kept_values.sqrt();
        vh = kept_values.sqrt().unsqueeze(1) * vh;
      }
      else if (absorb == 1) u = u * kept_values;
      else if (absorb == 2) vh = kept_values.unsqueeze(1) * vh;
      for (const Part &part : sector.parts)
      {
        const int64_t part_rows = product_of(part.row_shape);
        const int64_t part_columns = product_of(part.column_shape);
        std::vector<int64_t> first_key;
        std::vector<int64_t> second_key{bond_block};
        for (size_t at = 0; at < sector.left_keys.size(); ++at)
          if (sector.left_offsets.at(at) == part.row)
          {
            first_key = sector.left_keys.at(at);
            break;
          }
        for (size_t at = 0; at < sector.right_keys.size(); ++at)
          if (sector.right_offsets.at(at) == part.column)
          {
            second_key.insert(second_key.end(), sector.right_keys.at(at).begin(),
                              sector.right_keys.at(at).end());
            break;
          }
        first_key.push_back(bond_block);
        std::vector<int64_t> u_shape = part.row_shape;
        u_shape.push_back(sector.kept);
        at::Tensor &first_block = first.blocks.at(first_key);
        first_block.narrow(first_block.dim() - 1, 0, sector.kept)
          .copy_(u.narrow(0, part.row, part_rows).reshape(u_shape));
        std::vector<int64_t> piece_shape{sector.kept};
        piece_shape.insert(piece_shape.end(), part.column_shape.begin(), part.column_shape.end());
        at::Tensor &second_block = second.blocks.at(second_key);
        second_block.narrow(0, 0, sector.kept)
          .copy_(vh.narrow(1, part.column, part_columns).contiguous().reshape(piece_shape));
      }
      values.narrow(0, placed.at(sector.bond), sector.kept).copy_(kept_values.to(at::kComplexDouble));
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

    // The two factors and the bond they share: every sector's kept columns on the bond.
    Decomposition assembled(const Tensor &tensor, const std::vector<int64_t> &left,
                            const std::vector<int64_t> &right,
                            const std::vector<SectorBlock> &sectors,
                            const std::vector<at::Tensor> &firsts,
                            const std::vector<at::Tensor> &seconds)
    {
      std::map<::sym::Sector, int64_t> multiplets;
      for (size_t at = 0; at < sectors.size(); ++at)
        if (sectors.at(at).kept > 0) multiplets[sectors.at(at).bond] += sectors.at(at).kept;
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
      for (size_t at = 0; at < sectors.size(); ++at)
      {
        const SectorBlock &sector = sectors.at(at);
        if (sector.kept == 0) continue;
        const int64_t bond_block = block_of(bond, sector.bond);
        for (const Part &part : sector.parts)
        {
          const int64_t part_rows = product_of(part.row_shape);
          const int64_t part_columns = product_of(part.column_shape);
          std::vector<int64_t> first_key;
          std::vector<int64_t> second_key{bond_block};
          for (size_t one = 0; one < sector.left_keys.size(); ++one)
            if (sector.left_offsets.at(one) == part.row) { first_key = sector.left_keys.at(one); break; }
          for (size_t one = 0; one < sector.right_keys.size(); ++one)
            if (sector.right_offsets.at(one) == part.column)
            {
              second_key.insert(second_key.end(), sector.right_keys.at(one).begin(),
                                sector.right_keys.at(one).end());
              break;
            }
          first_key.push_back(bond_block);
          std::vector<int64_t> first_shape = part.row_shape;
          first_shape.push_back(sector.kept);
          at::Tensor &first_block = first.blocks.at(first_key);
          first_block.narrow(first_block.dim() - 1, 0, sector.kept)
            .copy_(firsts.at(at).narrow(1, 0, sector.kept).narrow(0, part.row, part_rows)
                     .reshape(first_shape));
          std::vector<int64_t> piece_shape{sector.kept};
          piece_shape.insert(piece_shape.end(), part.column_shape.begin(), part.column_shape.end());
          at::Tensor &second_block = second.blocks.at(second_key);
          second_block.narrow(0, 0, sector.kept)
            .copy_(seconds.at(at).narrow(1, part.column, part_columns)
                     .narrow(0, 0, sector.kept).contiguous().reshape(piece_shape));
        }
      }
      return Decomposition{std::move(first), std::move(second)};
    }

  } // namespace

  Decomposition qr(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<SectorBlock> sectors = sectors_of(tensor, left, right);
    std::vector<at::Tensor> firsts;
    std::vector<at::Tensor> seconds;
    for (SectorBlock &sector : sectors)
    {
      auto [q, r] = at::linalg_qr(sector.matrix, "reduced");
      sector.kept = q.size(1);
      firsts.push_back(std::move(q));
      seconds.push_back(std::move(r));
    }
    return assembled(tensor, left, right, sectors, firsts, seconds);
  }

  Decomposition rq(const Tensor &tensor, const std::vector<int64_t> &left)
  {
    const std::vector<int64_t> right = right_of(tensor, left);
    std::vector<SectorBlock> sectors = sectors_of(tensor, left, right);
    std::vector<at::Tensor> firsts;
    std::vector<at::Tensor> seconds;
    for (SectorBlock &sector : sectors)
    {
      auto [q, r] = at::linalg_qr(sector.matrix.transpose(0, 1), "reduced");
      sector.kept = q.size(1);
      firsts.push_back(r.transpose(0, 1));
      seconds.push_back(q.transpose(0, 1));
    }
    return assembled(tensor, left, right, sectors, firsts, seconds);
  }

} // namespace sym::flat
