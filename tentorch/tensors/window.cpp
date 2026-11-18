// The chain of a two site window: the operator that places a window on every bond.
#include "window.h"

#include <algorithm>
#include <complex>
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "layout.h"

namespace sym
{

  namespace
  {

    // One row of a side: a fusion tree and the multiplicity copy of each of its legs.
    struct Row
    {
      FusionTree tree;
      std::vector<int64_t> copies;
    };

    // The rows a side spans, in the order the layout gives them.
    std::vector<Row> rows_of_side(const FusionCategory &category,
                                 const std::vector<Leg> &legs,
                                 const Sector &root)
    {
      const SideLayout layout = layout_of(category, legs, root);
      std::vector<Row> rows;
      for (const FusionTree &tree : layout.trees)
      {
        std::vector<int64_t> sizes;
        for (std::size_t at = 0; at < legs.size(); ++at)
          sizes.push_back(legs[at].multiplicity(block_of(legs[at], tree.sectors[at])));
        int64_t spanning = 1;
        for (int64_t size : sizes) spanning *= size;
        for (int64_t flat = 0; flat < spanning; ++flat)
        {
          std::vector<int64_t> copies(legs.size(), 0);
          int64_t rest = flat;
          for (int64_t at = static_cast<int64_t>(legs.size()) - 1; at >= 0; --at)
          {
            copies[at] = rest % sizes[at];
            rest /= sizes[at];
          }
          rows.push_back(Row{tree, copies});
        }
      }
      return rows;
    }

    // The entries of a tensor, read by the sectors and copies of each side.
    using Key = std::tuple<std::vector<Sector>, std::vector<int64_t>, std::vector<Sector>, std::vector<int64_t>>;

    std::map<Key, std::complex<double>> entries_of(const Tensor &tensor)
    {
      std::map<Key, std::complex<double>> entries;
      const std::vector<Leg> &codomain = tensor.codomain(), &domain = tensor.domain();
      for (const BlockKey &key : tensor.keys())
      {
        const at::Tensor &block = tensor.block(key.codomain, key.domain, key.copy);
        const std::vector<Row> above = rows_of_side(*tensor.cat(), codomain, key.codomain);
        const std::vector<Row> below = rows_of_side(*tensor.cat(), domain, key.domain);
        for (std::size_t row = 0; row < above.size(); ++row)
          for (std::size_t column = 0; column < below.size(); ++column)
            entries[Key(above[row].tree.sectors, above[row].copies, below[column].tree.sectors, below[column].copies)] =
              static_cast<std::complex<double>>(block[static_cast<int64_t>(row)][static_cast<int64_t>(column)].item<c10::complex<double>>());
      }
      return entries;
    }

    // One site of the chain, written entry by entry.
    Tensor entered(const std::shared_ptr<const FusionCategory> &category,
                   const std::vector<Leg> &codomain,
                   const std::vector<Leg> &domain,
                   const std::function<std::complex<double>(const FusionTree &, const std::vector<int64_t> &,
                                                            const FusionTree &, const std::vector<int64_t> &)> &entry)
    {
      Tensor site(category, codomain, domain, category->trivial());
      for (const BlockKey &key : block_keys(*category, codomain, domain, category->trivial()))
      {
        const std::vector<Row> above = rows_of_side(*category, codomain, key.codomain);
        const std::vector<Row> below = rows_of_side(*category, domain, key.domain);
        at::Tensor block = site.block(key.codomain, key.domain, key.copy);
        for (std::size_t row = 0; row < above.size(); ++row)
          for (std::size_t column = 0; column < below.size(); ++column)
            block.index_put_({static_cast<int64_t>(row), static_cast<int64_t>(column)},
                             at::Scalar(c10::complex<double>(entry(above[row].tree, above[row].copies,
                                                                   below[column].tree, below[column].copies))));
      }
      return site;
    }

    // One operator channel of the cut: the singular vectors of the window block of one charge.
    struct Channel
    {
      at::Tensor left, right;  // the first site factor (rows x rank) and the last site factor (rank x columns)
      int64_t multiplicity;
      std::map<std::tuple<Sector, Sector, int64_t, int64_t>, int64_t> at;  // (leg, mirror leg, copies) -> index
    };

  }

  WindowChain window_chain(const Tensor &window)
  {
    if (window.nlegs() != 4)
      throw std::invalid_argument("a two site window needs four legs, not " + std::to_string(window.nlegs()));
    const std::shared_ptr<const FusionCategory> category = window.cat();
    const Leg physical = window.codomain()[0], mirror = physical.conj(), one = Leg::trivial(1, category);
    const Sector &trivial = category->trivial();
    const std::map<Key, std::complex<double>> window_entries = entries_of(window);

    // Across the cut between the sites the operator carries the charge $q = o_1 \otimes \bar i_1$, and
    // neutrality makes the second site carry the same charge as $q = i_2 \otimes \bar o_2$. Each charge
    // is one block of the operator; its singular vectors are the channels the bond carries.
    std::vector<Sector> charges;
    for (const auto &[key, value] : window_entries)
      for (const Outcome &outcome : category->outcomes(std::get<0>(key)[0], category->dual(std::get<2>(key)[0])))
        if (std::find(charges.begin(), charges.end(), outcome.sector) == charges.end())
          charges.push_back(outcome.sector);
    std::sort(charges.begin(), charges.end());

    const BlockKey first_key = window.keys().front();
    const at::TensorOptions options = window.block(first_key.codomain, first_key.domain, first_key.copy).options();
    std::map<Sector, Channel> channels;
    for (const Sector &charge : charges)
    {
      const std::vector<Row> rows = rows_of_side(*category, {physical, mirror}, charge);
      if (rows.empty()) continue;
      const int64_t size = static_cast<int64_t>(rows.size());
      std::map<std::tuple<Sector, Sector, int64_t, int64_t>, int64_t> at;
      for (int64_t index = 0; index < size; ++index)
        at[{rows[index].tree.sectors[0], rows[index].tree.sectors[1], rows[index].copies[0], rows[index].copies[1]}] = index;
      at::Tensor block = at::zeros({size, size}, options);
      for (int64_t row = 0; row < size; ++row)
        for (int64_t column = 0; column < size; ++column)
        {
          const Sector &outside = rows[row].tree.sectors[0], &into = category->dual(rows[row].tree.sectors[1]);
          const Sector &second = rows[column].tree.sectors[0], &other = category->dual(rows[column].tree.sectors[1]);
          const auto found = window_entries.find(Key({outside, other}, {rows[row].copies[0], rows[column].copies[1]},
                                                      {into, second}, {rows[row].copies[1], rows[column].copies[0]}));
          if (found != window_entries.end())
            block.index_put_({row, column}, at::Scalar(c10::complex<double>(found->second)));
        }
      const auto [left, values, right] = at::linalg_svd(block);
      const double largest = values.numel() == 0 ? 0.0 : values.max().item<double>();
      int64_t multiplicity = 0;
      for (int64_t at_value = 0; at_value < values.numel(); ++at_value)
        if (values[at_value].item<double>() > 1e-12 * largest) ++multiplicity;
      if (multiplicity == 0) continue;
      channels[charge] = Channel{left.narrow(1, 0, multiplicity),
                                 values.narrow(0, 0, multiplicity).unsqueeze(1) * right.narrow(0, 0, multiplicity),
                                 multiplicity, at};
    }

    // Two extra copies of the trivial channel: copy 0 is the path on which no window has started and
    // copy 1 the path on which the window is closed; the copies above them are the operator channels.
    std::vector<std::pair<Sector, int64_t>> blocks;
    for (const auto &[charge, channel] : channels)
      blocks.push_back({charge, channel.multiplicity + (charge == trivial ? 2 : 0)});
    if (channels.find(trivial) == channels.end()) blocks.push_back({trivial, 2});
    const Leg bond = Leg::from_blocks(category, blocks).first;

    // The two copies the trivial channel carries above its operator channels: copy 0 is the path on
    // which no window has started and copy 1 the path on which the window is closed. A non trivial
    // channel has no such copies, so the offset of a channel is two only in the trivial sector.
    const auto channel_of = [&](const Sector &charge, int64_t copy)
    { return copy - (charge == category->trivial() ? 2 : 0); };

    // The entry of the first site factor, read at one tree of the site.
    const auto head_at = [&](const Sector &outside, const Sector &into, int64_t outside_copy, int64_t into_copy,
                             const Sector &charge, int64_t channel) -> std::complex<double>
    {
      const auto found_channel = channels.find(charge);
      if (found_channel == channels.end()) return 0.0;
      const auto found = found_channel->second.at.find({outside, category->dual(into), outside_copy, into_copy});
      if (found == found_channel->second.at.end()) return 0.0;
      return static_cast<std::complex<double>>(found_channel->second.left[found->second][channel].item<c10::complex<double>>());
    };

    // The entry of the last site factor, read at one tree of the site.
    const auto tail_at = [&](const Sector &charge, int64_t channel, const Sector &into, const Sector &outside,
                             int64_t into_copy, int64_t outside_copy) -> std::complex<double>
    {
      const auto found_channel = channels.find(charge);
      if (found_channel == channels.end()) return 0.0;
      const auto found = found_channel->second.at.find({into, category->dual(outside), into_copy, outside_copy});
      if (found == found_channel->second.at.end()) return 0.0;
      return static_cast<std::complex<double>>(found_channel->second.right[channel][found->second].item<c10::complex<double>>());
    };

    // The first site starts a window or leaves the chain alone.
    const Tensor head = entered(category, {one, physical}, {physical, bond},
                                [&](const FusionTree &out, const std::vector<int64_t> &out_copies,
                                    const FusionTree &in, const std::vector<int64_t> &in_copies)
                                {
                                  const Sector &outside = out.sectors[1], &into = in.sectors[0];
                                  if (in.sectors[1] == category->trivial() && in_copies[1] == 0)
                                    return std::complex<double>(outside == into && out_copies[1] == in_copies[0] ? 1.0 : 0.0);
                                  const int64_t channel = channel_of(in.sectors[1], in_copies[1]);
                                  if (channel < 0) return std::complex<double>(0.0);
                                  return head_at(outside, into, out_copies[1], in_copies[0], in.sectors[1], channel);
                                });

    // A middle site starts a window, carries the path it is given, or closes a window. The bond on
    // the codomain side is the path coming in and the bond on the domain side the path going out.
    const Tensor middle = entered(category, {bond, physical}, {physical, bond},
                                  [&](const FusionTree &out, const std::vector<int64_t> &out_copies,
                                      const FusionTree &in, const std::vector<int64_t> &in_copies)
                                  {
                                    const bool same = out.sectors[1] == in.sectors[0] && out_copies[1] == in_copies[0];
                                    const Sector &from = out.sectors[0], &to = in.sectors[1];
                                    if (from == category->trivial() && out_copies[0] == 0)
                                    {
                                      if (to == category->trivial() && in_copies[1] == 0) return std::complex<double>(same ? 1.0 : 0.0);
                                      const int64_t channel = channel_of(to, in_copies[1]);
                                      if (channel < 0) return std::complex<double>(0.0);
                                      return head_at(out.sectors[1], in.sectors[0], out_copies[1], in_copies[0], to, channel);
                                    }
                                    if (from == category->trivial() && out_copies[0] == 1
                                        && to == category->trivial() && in_copies[1] == 1)
                                      return std::complex<double>(same ? 1.0 : 0.0);
                                    if (to == category->trivial() && in_copies[1] == 1)
                                    {
                                      const int64_t channel = channel_of(from, out_copies[0]);
                                      if (channel < 0) return std::complex<double>(0.0);
                                      return tail_at(from, channel, in.sectors[0], out.sectors[1], in_copies[0], out_copies[1]);
                                    }
                                    return std::complex<double>(0.0);
                                  });

    // The last site closes a window, or carries a window already closed out of the chain.
    const Tensor tail = entered(category, {bond, physical}, {physical, one},
                                [&](const FusionTree &out, const std::vector<int64_t> &out_copies,
                                    const FusionTree &in, const std::vector<int64_t> &in_copies)
                                {
                                  const bool same = out.sectors[1] == in.sectors[0] && out_copies[1] == in_copies[0];
                                  const Sector &charge = out.sectors[0];
                                  if (charge == category->trivial() && out_copies[0] == 1) return std::complex<double>(same ? 1.0 : 0.0);
                                  const int64_t channel = channel_of(charge, out_copies[0]);
                                  if (channel < 0) return std::complex<double>(0.0);
                                  return tail_at(charge, channel, in.sectors[0], out.sectors[1], in_copies[0], out_copies[1]);
                                });

    return WindowChain{head, middle, tail};
  }

}
