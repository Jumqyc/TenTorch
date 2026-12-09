// The legs, the fusion trees over them and the enumeration of the blocks of a tensor.
#include "tree.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sym
{

  // The sector as it is written in a message, `(0,)` for one component and `(0, 0)` for two.
  std::string render(const Sector &sector)
  {
    std::string out = "(";
    for (int64_t i = 0; i < sector.size(); ++i)
    {
      if (i != 0)
      {
        out += ", ";
      }
      out += std::to_string(sector[i]);
    }
    if (sector.size() == 1)
    {
      out += ",";
    }
    return out + ")";
  }

  std::string render_list(const std::vector<Sector> &sectors)
  {
    std::string out = "[";
    for (size_t i = 0; i < sectors.size(); ++i)
    {
      if (i != 0)
      {
        out += ", ";
      }
      out += render(sectors[i]);
    }
    return out + "]";
  }

  std::string render_copies(const std::vector<int64_t> &values)
  {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i)
    {
      if (i != 0)
      {
        out += ", ";
      }
      out += std::to_string(values[i]);
    }
    return out + "]";
  }

  namespace
  {
    // The blocks of a leg in the order the sector sorts, which is the order the leg stores.
    std::vector<int64_t> sector_order(const std::vector<Sector> &sectors)
    {
      std::vector<int64_t> order(sectors.size());
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(),
                [&sectors](int64_t a, int64_t b) { return sectors[a] < sectors[b]; });
      return order;
    }
  } // namespace

  Leg::Leg(std::shared_ptr<const Group> cat,
           std::vector<Sector> sectors,
           std::vector<int64_t> multiplicities)
      : cat_(std::move(cat)), sectors_(std::move(sectors)), multiplicities_(std::move(multiplicities))
  {
    if (cat_ == nullptr)
    {
      throw std::invalid_argument("A leg needs a group.");
    }
    if (sectors_.size() != multiplicities_.size())
    {
      throw std::invalid_argument("A leg needs one multiplicity per sector, got " +
                                  std::to_string(multiplicities_.size()) + " for " +
                                  std::to_string(sectors_.size()) + " sectors.");
    }
    for (int64_t multiplicity : multiplicities_)
    {
      if (multiplicity <= 0)
      {
        throw std::invalid_argument("A block multiplicity must be positive, got " +
                                    std::to_string(multiplicity) + ".");
      }
    }
    const std::vector<int64_t> order = sector_order(sectors_);
    std::vector<Sector> sorted_sectors;
    std::vector<int64_t> sorted_multiplicities;
    sorted_sectors.reserve(order.size());
    sorted_multiplicities.reserve(order.size());
    for (int64_t block : order)
    {
      sorted_sectors.push_back(std::move(sectors_[static_cast<size_t>(block)]));
      sorted_multiplicities.push_back(multiplicities_[static_cast<size_t>(block)]);
    }
    sectors_ = std::move(sorted_sectors);
    multiplicities_ = std::move(sorted_multiplicities);
    for (size_t block = 1; block < sectors_.size(); ++block)
    {
      if (sectors_[block] == sectors_[block - 1])
      {
        throw std::invalid_argument("A leg cannot hold the sector " + render(sectors_[block]) + " twice.");
      }
    }
    for (const Sector &sector : sectors_)
    {
      if (cat_->q_dim(sector) <= 0.0)
      {
        throw std::invalid_argument("The sector " + render(sector) + " has no components in " +
                                    cat_->name() + ".");
      }
    }
  }

  Leg Leg::trivial(int64_t multiplets, std::shared_ptr<const Group> cat)
  {
    if (multiplets <= 0)
    {
      throw std::invalid_argument("A trivial leg needs at least one component, got " +
                                  std::to_string(multiplets) + ".");
    }
    if (cat == nullptr)
    {
      throw std::invalid_argument("A trivial leg needs a group.");
    }
    return Leg(cat, {cat->trivial()}, {multiplets});
  }

  std::pair<Leg, std::vector<int64_t>> Leg::from_blocks(
      std::shared_ptr<const Group> cat,
      const std::vector<std::pair<Sector, int64_t>> &entries)
  {
    std::vector<Sector> sectors;
    std::vector<int64_t> multiplicities;
    sectors.reserve(entries.size());
    multiplicities.reserve(entries.size());
    for (const auto &entry : entries)
    {
      sectors.push_back(entry.first);
      multiplicities.push_back(entry.second);
    }
    Leg leg(cat, std::move(sectors), std::move(multiplicities));
    std::vector<int64_t> rank(entries.size());
    for (size_t k = 0; k < entries.size(); ++k)
    {
      const auto found = std::lower_bound(leg.sectors().begin(), leg.sectors().end(), entries[k].first);
      rank[k] = static_cast<int64_t>(found - leg.sectors().begin());
    }
    return {std::move(leg), std::move(rank)};
  }

  int64_t Leg::multiplets() const
  {
    return std::accumulate(multiplicities_.begin(), multiplicities_.end(), int64_t{0});
  }

  Leg Leg::conj() const
  {
    std::vector<Sector> duals;
    duals.reserve(sectors_.size());
    for (const Sector &sector : sectors_)
    {
      duals.push_back(cat_->dual(sector));
    }
    return Leg(cat_, std::move(duals), multiplicities_);
  }

  bool Leg::operator==(const Leg &other) const
  {
    return cat_ == other.cat_ && sectors_ == other.sectors_ && multiplicities_ == other.multiplicities_;
  }

  std::vector<Sector> reachable_charges(const Group &group, const std::vector<Leg> &legs)
  {
    std::vector<Sector> charges{group.trivial()};
    for (const Leg &leg : legs)
    {
      std::vector<Sector> next;
      std::set<Sector> seen;
      for (const Sector &charge : charges)
      {
        for (int64_t block = 0; block < leg.nblocks(); ++block)
        {
          for (const Outcome &outcome : group.outcomes(charge, leg.sector(block)))
          {
            if (seen.insert(outcome.sector).second)
            {
              next.push_back(outcome.sector);
            }
          }
        }
      }
      charges = std::move(next);
    }
    return charges;
  }

} // namespace sym
