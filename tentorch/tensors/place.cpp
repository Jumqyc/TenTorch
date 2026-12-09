// Running a chain of steps over a tensor: find the plan of a block, build it when it is not cached,
// keep it, and move the entries through it.
#include "tensor.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

#include "cache.h"
#include "regroup.h"

namespace sym
{

  namespace
  {
    // One step of a chain: the legs the tensor has after it and the kind of regrouping that takes the
    // tensor there.
    struct Rebase
    {
      enum class Kind
      {
        exchange,
        to_codomain,
        to_domain,
      };

      Kind kind = Kind::exchange;
      int64_t position = 0;
      std::vector<Leg> codomain;
      std::vector<Leg> domain;
      const std::vector<int64_t> *sides = nullptr;
    };

    // A chain of steps together with the legs the tensor has after each of them, built by the moves
    // that compose to it.
    // A chain of steps together with the legs the tensor has after each of them, built by the moves
    // that compose to it.
    struct Chain
    {
      std::vector<Rebase> steps;
      std::vector<Leg> codomain;
      std::vector<Leg> domain;
      // The leg numbers each slot of the two sides holds, so a move can name the leg it wants in the
      // place the leg stands now.
      std::vector<int64_t> codomain_labels;
      std::vector<int64_t> domain_labels;

      Chain(std::vector<Leg> codomain, std::vector<Leg> domain)
          : codomain(std::move(codomain)), domain(std::move(domain))
      {
        codomain_labels.resize(this->codomain.size());
        std::iota(codomain_labels.begin(), codomain_labels.end(), 0);
        domain_labels.resize(this->domain.size());
        std::iota(domain_labels.begin(), domain_labels.end(), static_cast<int64_t>(this->codomain.size()));
      }

      // Two adjacent codomain legs trade places: the trees are re-expressed in the recoupled basis.
      void exchange(int64_t position)
      {
        std::swap(codomain.at(static_cast<size_t>(position)), codomain.at(static_cast<size_t>(position + 1)));
        std::swap(codomain_labels.at(static_cast<size_t>(position)),
                  codomain_labels.at(static_cast<size_t>(position + 1)));
        add(Rebase::Kind::exchange, position);
      }

      // The last leg of one side is bent onto the end of the other side.  A leg carries the space it
      // indexes and not the side it sits on, so the leg that lands meets the dual of the one that left:
      // a bend conjugates it, and a leg bent twice is itself again.
      void fold(bool from_codomain)
      {
        if (from_codomain)
        {
          domain.push_back(codomain.back().conj());
          domain_labels.push_back(codomain_labels.back());
          codomain.pop_back();
          codomain_labels.pop_back();
        }
        else
        {
          codomain.push_back(domain.back().conj());
          codomain_labels.push_back(domain_labels.back());
          domain.pop_back();
          domain_labels.pop_back();
        }
        add(from_codomain ? Rebase::Kind::to_domain : Rebase::Kind::to_codomain, 0);
      }

      // The exchanges a bubble sort takes to leave the codomain holding the legs `wanted` names, in
      // that order.  A pure relabelling has no phase to apply, so every swap is the same move.
      void sort(const std::vector<int64_t> &wanted)
      {
        for (int64_t at = 0; at < static_cast<int64_t>(wanted.size()); ++at)
        {
          int64_t from = at;
          while (codomain_labels.at(static_cast<size_t>(from)) != wanted.at(static_cast<size_t>(at))) ++from;
          while (from > at)
          {
            exchange(from - 1);
            --from;
          }
          while (from < at)
          {
            exchange(from);
            ++from;
          }
        }
      }

    private:
      void add(Rebase::Kind kind, int64_t position)
      {
        Rebase step;
        step.kind = kind;
        step.position = position;
        step.codomain = codomain;
        step.domain = domain;
        step.sides = TensorCaches::instance().intern(codomain, domain);
        steps.push_back(std::move(step));
      }
    };

    // The regrouping of one block through one step: the cached plan, or the one this call builds.
    const Regrouping &plan_of(const Rebase &step, const std::shared_ptr<const Group> &group,
                              const std::vector<Leg> &codomain, const std::vector<Leg> &domain,
                              const BlockKey &key, const Sector &qtotal, TensorCaches &scratch)
    {
      const bool exchange = step.kind == Rebase::Kind::exchange;
      // An exchange is named by its position; a bend by the side it takes the leg from.
      const PlanQuery query{group, step.sides, key, qtotal, exchange ? 0 : 1,
                            exchange ? step.position
                                     : (step.kind == Rebase::Kind::to_domain ? 1 : 0)};
      if (const Regrouping *held = scratch.find(query)) return *held;
      return scratch.keep(query, exchange
                                     ? exchange_regrouping(group, codomain, domain, key, qtotal,
                                                           step.position, scratch)
                                     : bend_regrouping(group, codomain, domain, key, qtotal,
                                                       step.kind == Rebase::Kind::to_domain, scratch));
    }

    // Runs a chain of steps over every block of a tensor: the entries of a block are carried in
    // buffers from step to step, so the chain builds one tensor and not one per step.
    Tensor carried(const Tensor &tensor, const std::vector<Rebase> &steps)
    {
      if (steps.empty()) return tensor;
      const at::TensorOptions options = at::TensorOptions().dtype(tensor.dtype()).device(tensor.device());
      Tensor out(tensor.cat(), steps.back().codomain, steps.back().domain, tensor.qtotal(), tensor.dtype(),
                 tensor.device());
      TensorCaches &scratch = TensorCaches::instance();
      for (const auto &[start, block] : tensor.blocks())
      {
        // The entries of this block as they travel: the blocks of the legs the chain has reached, and
        // the buffers it borrows for the step it is on.
        std::map<BlockKey, at::Tensor> live;
        live.emplace(start, block.contiguous());
        // The legs of the step, which the chain owns: the entries only need to read them.
        const std::vector<Leg> *codomain = &tensor.codomain();
        const std::vector<Leg> *domain = &tensor.domain();
        for (size_t at = 0; at < steps.size(); ++at)
        {
          const Rebase &step = steps.at(at);
          const bool last = at + 1 == steps.size();
          std::map<BlockKey, at::Tensor> next;
          // The block a shift lands in: the result on the last step, a wiped buffer before it.
          const auto target_of = [&](const BlockKey &key, int64_t rows, int64_t columns) -> at::Tensor & {
            if (last) return out.block(key.codomain, key.domain, key.copy);
            const auto found = next.find(key);
            if (found != next.end()) return found->second;
            return next.emplace(key, scratch.borrow(options, rows, columns)).first->second;
          };
          for (const auto &[key, buffer] : live)
          {
            const Regrouping &plan =
              plan_of(step, tensor.cat(), *codomain, *domain, key, tensor.qtotal(), scratch);
            // Every target block of the plan, with the shape the plan recorded for it; an exchange
            // leaves a block the size it already has.
            std::vector<std::pair<BlockKey, std::pair<int64_t, int64_t>>> targets;
            for (const Shift &shift : plan.shifts)
              if (std::none_of(targets.begin(), targets.end(),
                               [&](const auto &seen) { return seen.first == shift.to; }))
                targets.emplace_back(shift.to, std::make_pair(shift.rows == 0 ? buffer.size(0) : shift.rows,
                                                              shift.columns == 0 ? buffer.size(1) : shift.columns));
            for (const auto &[target, shape] : targets)
              scratch.apply(plan, target, buffer, target_of(target, shape.first, shape.second));
          }
          codomain = &step.codomain;
          domain = &step.domain;
          // The buffer of the first step is the block of the tensor itself or a view of it, so it is
          // the one buffer the chain did not borrow.
          if (at > 0)
            for (auto &entry : live) scratch.give_back(std::move(entry.second));
          live = std::move(next);
        }
      }
      return out;
    }
  } // namespace

  namespace
  {
    // A layout names every leg once: a number that is out of range or repeated, or a leg that is
    // named on neither side, leaves the result without a meaning.
    void check_layout(const int64_t total,
                      const std::vector<int64_t> &above,
                      const std::vector<int64_t> &below)
    {
      std::vector<bool> named(static_cast<size_t>(total), false);
      for (const std::vector<int64_t> *side : {&above, &below})
        for (const int64_t leg : *side)
        {
          if (leg < 0 || leg >= total)
            throw std::invalid_argument("the leg " + std::to_string(leg) + " does not exist, the tensor has " +
                                        std::to_string(total) + " legs");
          if (named.at(static_cast<size_t>(leg)))
            throw std::invalid_argument("the leg " + std::to_string(leg) + " is named twice");
          named.at(static_cast<size_t>(leg)) = true;
        }
      if (static_cast<int64_t>(above.size() + below.size()) != total)
      {
        int64_t left_out = 0;
        while (named.at(static_cast<size_t>(left_out))) ++left_out;
        throw std::invalid_argument("the leg " + std::to_string(left_out) + " is named on neither side");
      }
    }

  } // namespace

  namespace
  {
    // The general route: lifting every domain leg puts the whole boundary in the codomain, the
    // exchanges take the reference reading to the wanted one, and the last folds put the legs named
    // below back on the domain, last named first.
    Tensor relabel(const Tensor &tensor,
                   const std::vector<int64_t> &above,
                   const std::vector<int64_t> &below)
    {
      std::vector<int64_t> wanted = above;
      wanted.insert(wanted.end(), below.rbegin(), below.rend());
      // A reading whose boundary runs over the legs in the order the tensor already carries them is
      // reached by folding alone: a fold moves the cut past one leg, so no tree is re-expressed and
      // the chain has one step per leg that changes side rather than one per leg plus a sort.
      const int64_t height = static_cast<int64_t>(tensor.codomain().size());
      const int64_t depth = static_cast<int64_t>(tensor.domain().size());
      const int64_t total = height + depth;
      std::vector<int64_t> boundary(static_cast<size_t>(total));
      for (int64_t at = 0; at < height; ++at) boundary.at(static_cast<size_t>(at)) = at;
      for (int64_t at = 0; at < depth; ++at)
        boundary.at(static_cast<size_t>(height + at)) = total - 1 - at;
      if (wanted == boundary)
      {
        Chain chain(tensor.codomain(), tensor.domain());
        const int64_t target = static_cast<int64_t>(above.size());
        if (target > height)
          for (int64_t at = 0; at < target - height; ++at) chain.fold(false);
        else
          for (int64_t at = 0; at < height - target; ++at) chain.fold(true);
        return carried(tensor, chain.steps);
      }
      Chain chain(tensor.codomain(), tensor.domain());
      for (int64_t at = 0; at < static_cast<int64_t>(tensor.domain().size()); ++at) chain.fold(false);
      chain.sort(wanted);
      for (int64_t at = 0; at < static_cast<int64_t>(below.size()); ++at) chain.fold(true);
      return carried(tensor, chain.steps);
    }
  } // namespace

  Tensor Tensor::layout(const std::vector<int64_t> &above, const std::vector<int64_t> &below) const
  {
    check_layout(nlegs(), above, below);
    // A tensor that already reads that way is the tensor itself: an operand a contraction leaves
    // where it stands costs no recoupling at all, which is the common case of a sweep.
    const int64_t height = static_cast<int64_t>(codomain_.size());
    bool same = static_cast<int64_t>(above.size()) == height &&
                static_cast<int64_t>(below.size()) == static_cast<int64_t>(domain_.size());
    for (int64_t at = 0; at < height && same; ++at) same = above.at(static_cast<size_t>(at)) == at;
    for (int64_t at = 0; at < static_cast<int64_t>(domain_.size()) && same; ++at)
      same = below.at(static_cast<size_t>(at)) == height + at;
    if (same) return *this;
    // Any other reading reorders legs: the trees of the legs that trade places are re-expressed, one
    // associator per exchange, and the multiplicities travel with their legs.
    return relabel(*this, above, below);
  }
} // namespace sym
