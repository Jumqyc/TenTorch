// The per-leg engine: allocation of the blocks a tensor holds, the permutation and the reading of
// the legs, the conjugate and the scalar products, and the bridge from the tree basis.
#include "flatengine.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "layout.h"
#include "tensor.h"

namespace sym::flat
{

  namespace
  {

    // The one sector two sectors fuse to; a group whose fusion has several outcomes is not what this
    // engine holds.
    Sector combine(const Group &cat, const Sector &a, const Sector &b)
    {
      const std::vector<Outcome> &outcomes = cat.outcomes(a, b);
      if (outcomes.size() != 1)
        throw std::invalid_argument("the per-leg engine needs a group whose fusion is a map, not " +
                                    std::to_string(outcomes.size()) + " outcomes");
      return outcomes.front().sector;
    }

    // Every assignment of a block to every leg that closes to the total charge.
    void enumerate(const Group &cat,
                   const std::vector<Leg> &legs,
                   const std::vector<bool> &above,
                   const Sector &qtotal,
                   size_t leg,
                   std::vector<int64_t> &key,
                   Sector &total,
                   std::vector<std::vector<int64_t>> &keys)
    {
      if (leg == legs.size())
      {
        if (total == qtotal) keys.push_back(key);
        return;
      }
      for (int64_t block = 0; block < legs.at(leg).nblocks(); ++block)
      {
        const Sector &sector = legs.at(leg).sector(block);
        const Sector contribution = above.at(leg) ? sector : cat.dual(sector);
        const Sector before = total;
        total = combine(cat, total, contribution);
        key.push_back(block);
        enumerate(cat, legs, above, qtotal, leg + 1, key, total, keys);
        key.pop_back();
        total = before;
      }
    }

    Tensor allocate(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
                    std::vector<bool> above, const Sector &qtotal)
    {
      Tensor tensor;
      tensor.cat = cat;
      tensor.legs = std::move(legs);
      tensor.above = std::move(above);
      tensor.qtotal = qtotal;
      std::vector<int64_t> key;
      Sector total = cat->trivial();
      std::vector<std::vector<int64_t>> keys;
      enumerate(*cat, tensor.legs, tensor.above, qtotal, 0, key, total, keys);
      for (const std::vector<int64_t> &one : keys)
      {
        std::vector<int64_t> shape;
        for (size_t at = 0; at < tensor.legs.size(); ++at)
          shape.push_back(tensor.legs.at(at).multiplicity(one.at(at)));
        tensor.blocks.emplace(one, at::zeros(shape, at::TensorOptions().dtype(at::kComplexDouble)));
      }
      return tensor;
    }

  } // namespace

  int64_t Tensor::block_of_leg(const int64_t leg, const Sector &sector) const
  {
    return block_of(legs.at(static_cast<size_t>(leg)), sector);
  }

  std::vector<Sector> Tensor::sectors_of(const std::vector<int64_t> &key) const
  {
    std::vector<Sector> out;
    for (size_t at = 0; at < key.size(); ++at) out.push_back(legs.at(at).sector(key.at(at)));
    return out;
  }

  Sector Tensor::contribution(const int64_t leg, const Sector &sector) const
  {
    return above.at(static_cast<size_t>(leg)) ? sector : cat->dual(sector);
  }

  Tensor empty(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
               std::vector<bool> above, const Sector &qtotal)
  {
    return allocate(cat, std::move(legs), std::move(above), qtotal);
  }

  Tensor entered(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
                 std::vector<bool> above, const Sector &qtotal,
                 const std::function<at::Tensor(const std::vector<Sector> &)> &entry)
  {
    Tensor tensor = allocate(cat, std::move(legs), std::move(above), qtotal);
    for (auto &[key, block] : tensor.blocks)
    {
      std::vector<Sector> sectors;
      for (size_t at = 0; at < key.size(); ++at) sectors.push_back(tensor.legs.at(at).sector(key.at(at)));
      at::Tensor data = entry(sectors);
      if (data.sizes() != block.sizes())
        throw std::invalid_argument("the callback returned a block of another shape");
      block.copy_(data.to(block.dtype()));
    }
    return tensor;
  }

  Tensor random(const std::shared_ptr<const Group> &cat, std::vector<Leg> legs,
                std::vector<bool> above, const Sector &qtotal, const int64_t seed)
  {
    at::manual_seed(static_cast<uint64_t>(seed));
    Tensor tensor = allocate(cat, std::move(legs), std::move(above), qtotal);
    for (auto &[key, block] : tensor.blocks)
    {
      const at::Tensor real = at::rand(block.sizes(), at::TensorOptions().dtype(at::kDouble));
      const at::Tensor imag = at::rand(block.sizes(), at::TensorOptions().dtype(at::kDouble));
      block = real.to(at::kComplexDouble) + imag.to(at::kComplexDouble) * c10::complex<double>(0.0, 1.0);
    }
    return tensor;
  }

  Tensor permute(const Tensor &tensor, const std::vector<int64_t> &order)
  {
    const int64_t total = tensor.nlegs();
    if (static_cast<int64_t>(order.size()) != total)
      throw std::invalid_argument("the order of a permutation names " + std::to_string(order.size()) +
                                  " legs for tensors of " + std::to_string(total));
    std::vector<bool> seen(static_cast<size_t>(total), false);
    for (const int64_t leg : order)
    {
      if (leg < 0 || leg >= total || seen.at(static_cast<size_t>(leg)))
        throw std::invalid_argument("the order of a permutation must name every leg once");
      seen.at(static_cast<size_t>(leg)) = true;
    }
    Tensor out = tensor;
    out.legs.clear();
    out.above.clear();
    for (const int64_t leg : order)
    {
      out.legs.push_back(tensor.legs.at(static_cast<size_t>(leg)));
      out.above.push_back(tensor.above.at(static_cast<size_t>(leg)));
    }
    out.blocks.clear();
    for (const auto &[key, block] : tensor.blocks)
    {
      std::vector<int64_t> moved;
      for (const int64_t leg : order) moved.push_back(key.at(static_cast<size_t>(leg)));
      out.blocks.emplace(moved, block.permute(order));
    }
    return out;
  }

  Tensor layout(const Tensor &tensor, const std::vector<int64_t> &above,
                const std::vector<int64_t> &below)
  {
    const int64_t total = tensor.nlegs();
    std::vector<bool> named(static_cast<size_t>(total), false);
    for (const std::vector<int64_t> *side : {&above, &below})
      for (const int64_t leg : *side)
      {
        if (leg < 0 || leg >= total) throw std::invalid_argument("the layout names a leg that does not exist");
        if (named.at(static_cast<size_t>(leg))) throw std::invalid_argument("the layout names a leg twice");
        named.at(static_cast<size_t>(leg)) = true;
      }
    if (static_cast<int64_t>(above.size() + below.size()) != total)
      throw std::invalid_argument("the layout leaves a leg out");
    std::vector<int64_t> order = above;
    order.insert(order.end(), below.begin(), below.end());
    std::vector<Leg> legs;
    std::vector<bool> sides;
    for (size_t position = 0; position < order.size(); ++position)
    {
      const int64_t leg = order.at(position);
      const bool was_above = tensor.above.at(static_cast<size_t>(leg));
      const bool is_above = position < above.size();
      const Leg &old = tensor.legs.at(static_cast<size_t>(leg));
      legs.push_back(was_above == is_above ? old : old.conj());
      sides.push_back(is_above);
    }
    Tensor out = empty(tensor.cat, std::move(legs), std::move(sides), tensor.qtotal);
    for (const auto &[key, block] : tensor.blocks)
    {
      const std::vector<Sector> sectors = tensor.sectors_of(key);
      std::vector<int64_t> moved;
      for (size_t position = 0; position < order.size(); ++position)
      {
        const int64_t leg = order.at(position);
        const bool was_above = tensor.above.at(static_cast<size_t>(leg));
        const bool is_above = position < above.size();
        const Sector &sector = sectors.at(static_cast<size_t>(leg));
        moved.push_back(out.block_of_leg(static_cast<int64_t>(position),
                                         was_above == is_above ? sector : tensor.cat->dual(sector)));
      }
      at::Tensor &target = out.blocks.at(moved);
      target.add_(block.permute(order));
    }
    return out;
  }

  double norm(const Tensor &tensor)
  {
    double total = 0.0;
    for (const auto &[key, block] : tensor.blocks) total += block.abs().square().sum().item<double>();
    return total;
  }

  std::complex<double> inner(const Tensor &left, const Tensor &right)
  {
    c10::complex<double> total{0.0, 0.0};
    for (const auto &[key, block] : left.blocks)
    {
      const auto found = right.blocks.find(key);
      if (found == right.blocks.end()) continue;
      total += (block.conj() * found->second).sum().item<c10::complex<double>>();
    }
    return std::complex<double>(total.real(), total.imag());
  }

  Tensor conj(const Tensor &tensor)
  {
    Tensor out = tensor;
    out.qtotal = tensor.cat->dual(tensor.qtotal);
    for (size_t at = 0; at < out.above.size(); ++at) out.above.at(at) = !out.above.at(at);
    // The kernel reads block data through raw pointers, so the conjugate has to be materialised;
    // `at::Tensor::conj` alone is a lazy view whose flag a raw read would drop.
    for (auto &[key, block] : out.blocks) block = block.conj().resolve_conj();
    return out;
  }

  Tensor operator*(const Tensor &tensor, const double scale)
  {
    Tensor out = tensor;
    for (auto &[key, block] : out.blocks) block = block * scale;
    return out;
  }

  Tensor operator*(const Tensor &tensor, const std::complex<double> scale)
  {
    Tensor out = tensor;
    for (auto &[key, block] : out.blocks)
      block = block * c10::complex<double>(scale.real(), scale.imag());
    return out;
  }

  namespace
  {

    void require_same_space(const Tensor &left, const Tensor &right, const char *what)
    {
      if (!same_group(*left.cat, *right.cat) || left.legs.size() != right.legs.size() ||
          !(left.qtotal == right.qtotal) || left.above != right.above)
        throw std::invalid_argument(std::string("a ") + what +
                                    " needs both tensors with the same legs and the same charge");
      for (size_t at = 0; at < left.legs.size(); ++at)
        if (!(left.legs.at(at) == right.legs.at(at)))
          throw std::invalid_argument(std::string("a ") + what +
                                      " needs both tensors with the same legs and the same charge");
    }

  } // namespace

  Tensor &operator+=(Tensor &left, const Tensor &right)
  {
    require_same_space(left, right, "sum");
    for (const auto &[key, block] : right.blocks) left.blocks.at(key).add_(block);
    return left;
  }

  Tensor &operator-=(Tensor &left, const Tensor &right)
  {
    require_same_space(left, right, "difference");
    for (const auto &[key, block] : right.blocks) left.blocks.at(key).sub_(block);
    return left;
  }

  Tensor &operator*=(Tensor &tensor, const double scalar)
  {
    for (auto &[key, block] : tensor.blocks) block.mul_(scalar);
    return tensor;
  }

  Tensor &operator/=(Tensor &tensor, const double scalar)
  {
    if (scalar == 0.0) throw std::invalid_argument("a tensor cannot be divided by zero");
    for (auto &[key, block] : tensor.blocks) block.div_(scalar);
    return tensor;
  }

  namespace
  {

    // The per-leg form of a tree-basis tensor: a codomain leg stays above, a domain leg stays below,
    // and the data of a tree under a slice of the block are unchanged.
    Tensor from_tree(const sym::Tensor &tensor)
    {
      std::vector<bool> above(tensor.codomain().size(), true);
      above.resize(tensor.codomain().size() + tensor.domain().size(), false);
      std::vector<Leg> legs = tensor.codomain();
      for (const Leg &leg : tensor.domain()) legs.push_back(leg);
      Tensor out = allocate(tensor.cat(), std::move(legs), std::move(above), tensor.qtotal());
      const Group &cat = *tensor.cat();
      for (const BlockKey &key : tensor.keys())
      {
        const SideLayout &rows = layouts().side(cat, tensor.codomain(), key.codomain);
        const SideLayout &columns = layouts().side(cat, tensor.domain(), key.domain);
        const at::Tensor &block = tensor.block(key.codomain, key.domain, key.copy);
        for (size_t row = 0; row < rows.trees.size(); ++row)
        {
          const FusionTree &row_tree = rows.trees.at(row);
          std::vector<int64_t> row_key;
          std::vector<int64_t> row_shape;
          for (size_t at = 0; at < tensor.codomain().size(); ++at)
          {
            const Leg &one = tensor.codomain().at(at);
            const int64_t block_at = block_of(one, row_tree.sectors.at(at));
            row_key.push_back(block_at);
            row_shape.push_back(one.multiplicity(block_at));
          }
          for (size_t column = 0; column < columns.trees.size(); ++column)
          {
            const FusionTree &column_tree = columns.trees.at(column);
            std::vector<int64_t> flat_key = row_key;
            std::vector<int64_t> shape = row_shape;
            for (size_t at = 0; at < tensor.domain().size(); ++at)
            {
              const Leg &one = tensor.domain().at(at);
              const int64_t block_at = block_of(one, column_tree.sectors.at(at));
              flat_key.push_back(block_at);
              shape.push_back(one.multiplicity(block_at));
            }
            const int64_t row_span = rows.offsets.at(row + 1) - rows.offsets.at(row);
            const int64_t column_span = columns.offsets.at(column + 1) - columns.offsets.at(column);
            out.blocks.at(flat_key) += block.narrow(0, rows.offsets.at(row), row_span)
                                         .narrow(1, columns.offsets.at(column), column_span)
                                         .contiguous()
                                         .reshape(shape);
          }
        }
      }
      return out;
    }
  } // namespace

  Tensor flatten(const ::sym::Tensor &tensor) { return from_tree(tensor); }

} // namespace sym::flat
