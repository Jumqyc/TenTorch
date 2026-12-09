// The contractions of the per-leg tensors: the dense product of two blocks, the two-tensor
// contraction, and the n-way einsum that walks the blocks inside one call.
#include "flatcontract.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sym::flat
{

  namespace
  {

    std::vector<int64_t> strides_of(const at::Tensor &data)
    {
      std::vector<int64_t> strides(static_cast<size_t>(data.dim()));
      int64_t step = 1;
      for (int64_t at = data.dim() - 1; at >= 0; --at)
      {
        strides.at(static_cast<size_t>(at)) = step;
        step *= data.size(at);
      }
      return strides;
    }

    // The one sector two sectors fuse to.
    Sector combine(const Group &cat, const Sector &a, const Sector &b)
    {
      const std::vector<Outcome> &outcomes = cat.outcomes(a, b);
      if (outcomes.size() != 1)
        throw std::invalid_argument("the per-leg engine needs a group whose fusion is a map");
      return outcomes.front().sector;
    }

    // The labels of every group and of the output, lower cased.
    struct Spec
    {
      std::vector<std::vector<std::string>> labels;
      std::vector<std::vector<bool>> above;
      std::vector<std::string> output;
      std::vector<bool> output_above;
    };

    Spec parse(const std::string &spec, const std::vector<Tensor> &operands)
    {
      const size_t arrow = spec.find("->");
      if (arrow == std::string::npos)
        throw std::invalid_argument("the equation '" + spec + "' does not say what it leaves");
      Spec parsed;
      const std::string left = spec.substr(0, arrow);
      size_t start = 0;
      while (true)
      {
        const size_t comma = left.find(',', start);
        std::vector<std::string> group;
        std::vector<bool> sides;
        for (const char letter : left.substr(start, comma == std::string::npos ? std::string::npos
                                                                              : comma - start))
          if (letter != ' ')
          {
            group.emplace_back(1, static_cast<char>(std::tolower(letter)));
            sides.push_back(letter >= 'A' && letter <= 'Z');
          }
        parsed.labels.push_back(std::move(group));
        parsed.above.push_back(std::move(sides));
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
      if (parsed.labels.size() != operands.size())
        throw std::invalid_argument("the equation '" + spec + "' names " +
                                    std::to_string(parsed.labels.size()) + " operands but got " +
                                    std::to_string(operands.size()));
      for (const char letter : spec.substr(arrow + 2))
        if (letter != ' ')
        {
          parsed.output.emplace_back(1, static_cast<char>(std::tolower(letter)));
          parsed.output_above.push_back(letter >= 'A' && letter <= 'Z');
        }
      for (size_t at = 0; at < operands.size(); ++at)
        if (parsed.labels.at(at).size() != static_cast<size_t>(operands.at(at).nlegs()))
          throw std::invalid_argument("the group " + std::to_string(at) + " of '" + spec +
                                      "' names a different number of legs");
      return parsed;
    }

    bool holds(const std::vector<std::string> &labels, const std::string &label)
    {
      return std::find(labels.begin(), labels.end(), label) != labels.end();
    }

    int64_t position_of(const std::vector<std::string> &labels, const std::string &label)
    {
      const auto found = std::find(labels.begin(), labels.end(), label);
      if (found == labels.end()) throw std::logic_error("the label '" + label + "' left the equation");
      return static_cast<int64_t>(std::distance(labels.begin(), found));
    }

    std::vector<int64_t> without(const int64_t total, const std::vector<int64_t> &taken)
    {
      std::vector<int64_t> out;
      for (int64_t at = 0; at < total; ++at)
        if (std::find(taken.begin(), taken.end(), at) == taken.end()) out.push_back(at);
      return out;
    }

  } // namespace

  at::Tensor contract_blocks(const at::Tensor &left,
                             const std::vector<int64_t> &left_axes,
                             const at::Tensor &right,
                             const std::vector<int64_t> &right_axes)
  {
    if (left_axes.size() != right_axes.size())
      throw std::invalid_argument("a contraction needs one axis of the second block per axis of the first");
    const std::vector<int64_t> left_strides = strides_of(left);
    const std::vector<int64_t> right_strides = strides_of(right);
    std::vector<int64_t> out_shape;
    std::vector<int64_t> left_out_stride;
    std::vector<int64_t> right_out_stride;
    for (int64_t axis = 0; axis < left.dim(); ++axis)
    {
      if (std::find(left_axes.begin(), left_axes.end(), axis) != left_axes.end()) continue;
      out_shape.push_back(left.size(axis));
      left_out_stride.push_back(left_strides.at(static_cast<size_t>(axis)));
      right_out_stride.push_back(0);
    }
    for (int64_t axis = 0; axis < right.dim(); ++axis)
    {
      if (std::find(right_axes.begin(), right_axes.end(), axis) != right_axes.end()) continue;
      out_shape.push_back(right.size(axis));
      left_out_stride.push_back(0);
      right_out_stride.push_back(right_strides.at(static_cast<size_t>(axis)));
    }
    std::vector<int64_t> sum_shape;
    std::vector<int64_t> left_sum_stride;
    std::vector<int64_t> right_sum_stride;
    for (size_t at = 0; at < left_axes.size(); ++at)
    {
      const int64_t left_axis = left_axes.at(at);
      const int64_t right_axis = right_axes.at(at);
      if (left.size(left_axis) != right.size(right_axis))
        throw std::invalid_argument("the two blocks differ on the size of an axis they share");
      sum_shape.push_back(left.size(left_axis));
      left_sum_stride.push_back(left_strides.at(static_cast<size_t>(left_axis)));
      right_sum_stride.push_back(right_strides.at(static_cast<size_t>(right_axis)));
    }
    at::Tensor out = at::empty(out_shape, left.options());
    const auto *left_data = left.data_ptr<c10::complex<double>>();
    const auto *right_data = right.data_ptr<c10::complex<double>>();
    auto *out_data = out.data_ptr<c10::complex<double>>();
    int64_t out_total = 1;
    for (const int64_t size : out_shape) out_total *= size;
    int64_t sum_total = 1;
    for (const int64_t size : sum_shape) sum_total *= size;
    const int64_t out_size = static_cast<int64_t>(out_shape.size());
    const int64_t sum_size = static_cast<int64_t>(sum_shape.size());
    std::array<int64_t, 8> out_index{};
    std::array<int64_t, 8> sum_index{};
    for (int64_t at = 0; at < out_total; ++at)
    {
      int64_t left_offset = 0;
      int64_t right_offset = 0;
      for (int64_t leg = 0; leg < out_size; ++leg)
      {
        left_offset += out_index.at(static_cast<size_t>(leg)) * left_out_stride.at(static_cast<size_t>(leg));
        right_offset += out_index.at(static_cast<size_t>(leg)) * right_out_stride.at(static_cast<size_t>(leg));
      }
      c10::complex<double> value{0.0, 0.0};
      for (int64_t sum_at = 0; sum_at < sum_total; ++sum_at)
      {
        int64_t left_at = left_offset;
        int64_t right_at = right_offset;
        for (int64_t leg = 0; leg < sum_size; ++leg)
        {
          left_at += sum_index.at(static_cast<size_t>(leg)) * left_sum_stride.at(static_cast<size_t>(leg));
          right_at += sum_index.at(static_cast<size_t>(leg)) * right_sum_stride.at(static_cast<size_t>(leg));
        }
        value += left_data[left_at] * right_data[right_at];
        for (int64_t leg = sum_size; leg-- > 0;)
        {
          if (++sum_index.at(static_cast<size_t>(leg)) < sum_shape.at(static_cast<size_t>(leg))) break;
          sum_index.at(static_cast<size_t>(leg)) = 0;
        }
      }
      out_data[at] = value;
      for (int64_t leg = out_size; leg-- > 0;)
      {
        if (++out_index.at(static_cast<size_t>(leg)) < out_shape.at(static_cast<size_t>(leg))) break;
        out_index.at(static_cast<size_t>(leg)) = 0;
      }
    }
    return out;
  }

  Tensor contract(const Tensor &left,
                  const Tensor &right,
                  const std::vector<int64_t> &left_legs,
                  const std::vector<int64_t> &right_legs)
  {
    if (left_legs.size() != right_legs.size())
      throw std::invalid_argument("a contraction needs one leg of the second tensor per leg of the first");
    std::vector<Leg> legs;
    std::vector<bool> above;
    for (int64_t at = 0; at < left.nlegs(); ++at)
      if (std::find(left_legs.begin(), left_legs.end(), at) == left_legs.end())
      {
        legs.push_back(left.legs.at(static_cast<size_t>(at)));
        above.push_back(left.above.at(static_cast<size_t>(at)));
      }
    for (int64_t at = 0; at < right.nlegs(); ++at)
      if (std::find(right_legs.begin(), right_legs.end(), at) == right_legs.end())
      {
        legs.push_back(right.legs.at(static_cast<size_t>(at)));
        above.push_back(right.above.at(static_cast<size_t>(at)));
      }
    const Sector qtotal = combine(*left.cat, left.qtotal, right.qtotal);
    Tensor out = empty(left.cat, std::move(legs), std::move(above), qtotal);
    for (const auto &[left_key, left_block] : left.blocks)
    {
      for (const auto &[right_key, right_block] : right.blocks)
      {
        std::vector<int64_t> key;
        bool matches = true;
        for (size_t at = 0; at < left_legs.size() && matches; ++at)
        {
          const int64_t left_at = left_legs.at(at);
          const int64_t right_at = right_legs.at(at);
          const Sector &one = left.legs.at(static_cast<size_t>(left_at)).sector(left_key.at(static_cast<size_t>(left_at)));
          const Sector &other = right.legs.at(static_cast<size_t>(right_at)).sector(right_key.at(static_cast<size_t>(right_at)));
          const bool same_side = left.above.at(static_cast<size_t>(left_at)) == right.above.at(static_cast<size_t>(right_at));
          matches = same_side ? left.cat->dual(one) == other : one == other;
        }
        if (!matches) continue;
        for (int64_t at = 0; at < left.nlegs(); ++at)
          if (std::find(left_legs.begin(), left_legs.end(), at) == left_legs.end())
            key.push_back(left_key.at(static_cast<size_t>(at)));
        for (int64_t at = 0; at < right.nlegs(); ++at)
          if (std::find(right_legs.begin(), right_legs.end(), at) == right_legs.end())
            key.push_back(right_key.at(static_cast<size_t>(at)));
        std::vector<int64_t> left_axes;
        std::vector<int64_t> right_axes;
        for (size_t at = 0; at < left_legs.size(); ++at)
        {
          left_axes.push_back(left_legs.at(at));
          right_axes.push_back(right_legs.at(at));
        }
        const at::Tensor data = contract_blocks(left_block, left_axes, right_block, right_axes);
        const auto found = out.blocks.find(key);
        if (found == out.blocks.end()) out.blocks.emplace(std::move(key), data);
        else found->second.add_(data);
      }
    }
    return out;
  }


  namespace
  {

    // One contraction step of one configuration, with every stride worked out so that running it
    // touches no allocator.
    struct Step
    {
      std::vector<int64_t> out_shape;
      std::vector<int64_t> left_out_stride;
      std::vector<int64_t> right_out_stride;
      std::vector<int64_t> summed_shape;
      std::vector<int64_t> left_sum_stride;
      std::vector<int64_t> right_sum_stride;
      int64_t out_total = 1;
      int64_t sum_total = 1;
    };

    // The plan of an equation: every configuration of blocks, the steps its fold takes, and where
    // their intermediate results live in the scratch buffer.
    struct Plan
    {
      Spec spec;
      std::vector<std::vector<std::vector<int64_t>>> keys;  // per operand, every block key
      struct Run
      {
        std::vector<int64_t> blocks;
        std::vector<Step> steps;
        std::vector<int64_t> scratch;
        std::vector<int64_t> output_key;
        int64_t output_index = 0;
        std::vector<int64_t> output_order;
      };
      std::vector<Run> runs;
      std::vector<std::vector<int64_t>> output_keys;
      std::vector<std::vector<int64_t>> output_shape;
      std::vector<int64_t> order;
      std::vector<Leg> output_legs;
      std::vector<bool> output_above;
      int64_t scratch_total = 0;
    };

    std::vector<int64_t> strides_of_shape(const std::vector<int64_t> &shape)
    {
      std::vector<int64_t> strides(shape.size());
      int64_t step = 1;
      for (int64_t at = static_cast<int64_t>(shape.size()) - 1; at >= 0; --at)
      {
        strides.at(static_cast<size_t>(at)) = step;
        step *= shape.at(static_cast<size_t>(at));
      }
      return strides;
    }

    Step plan_step(const std::vector<int64_t> &left_shape, const std::vector<int64_t> &left_labels_of,
                   const std::vector<std::string> &left_labels, const std::vector<int64_t> &right_shape,
                   const std::vector<std::string> &right_labels)
    {
      Step step;
      std::vector<int64_t> left_strides = strides_of_shape(left_shape);
      std::vector<int64_t> right_strides = strides_of_shape(right_shape);
      std::vector<int64_t> left_sizes(left_shape.size());
      std::vector<int64_t> right_sizes(right_shape.size());
      std::vector<int64_t> out_shape;
      for (size_t at = 0; at < left_labels.size(); ++at)
      {
        const bool summed = std::find(right_labels.begin(), right_labels.end(), left_labels.at(at)) != right_labels.end();
        if (summed)
        {
          step.summed_shape.push_back(left_shape.at(at));
          step.left_sum_stride.push_back(left_strides.at(at));
          continue;
        }
        out_shape.push_back(left_shape.at(at));
        step.left_out_stride.push_back(left_strides.at(at));
        step.right_out_stride.push_back(0);
      }
      for (size_t at = 0; at < right_labels.size(); ++at)
      {
        const auto found = std::find(left_labels.begin(), left_labels.end(), right_labels.at(at));
        if (found != left_labels.end())
        {
          // The summed side of the right block, in the order the left labels name it.
          const size_t left_at = static_cast<size_t>(std::distance(left_labels.begin(), found));
          step.right_sum_stride.push_back(right_strides.at(at));
          continue;
        }
        out_shape.push_back(right_shape.at(at));
        step.left_out_stride.push_back(0);
        step.right_out_stride.push_back(right_strides.at(at));
      }
      // The summed axes of the right block come after the left ones in the step order, so the sizes
      // have to be laid down in the order the left labels run.
      std::vector<int64_t> summed;
      std::vector<int64_t> left_sum;
      std::vector<int64_t> right_sum;
      for (size_t at = 0; at < left_labels.size(); ++at)
      {
        const auto found = std::find(right_labels.begin(), right_labels.end(), left_labels.at(at));
        if (found == right_labels.end()) continue;
        summed.push_back(left_shape.at(at));
        left_sum.push_back(left_strides.at(at));
        right_sum.push_back(right_strides.at(static_cast<size_t>(std::distance(right_labels.begin(), found))));
      }
      step.summed_shape = summed;
      step.left_sum_stride = left_sum;
      step.right_sum_stride = right_sum;
      step.out_shape = out_shape;
      for (const int64_t size : out_shape) step.out_total *= size;
      for (const int64_t size : summed) step.sum_total *= size;
      return step;
    }

    void run_step(const Step &step, const c10::complex<double> *left, const c10::complex<double> *right,
                  c10::complex<double> *out)
    {
      const int64_t out_size = static_cast<int64_t>(step.out_shape.size());
      const int64_t sum_size = static_cast<int64_t>(step.summed_shape.size());
      std::array<int64_t, 8> out_index{};
      std::array<int64_t, 8> sum_index{};
      for (int64_t at = 0; at < step.out_total; ++at)
      {
        int64_t left_at = 0;
        int64_t right_at = 0;
        for (int64_t leg = 0; leg < out_size; ++leg)
        {
          left_at += out_index.at(static_cast<size_t>(leg)) * step.left_out_stride.at(static_cast<size_t>(leg));
          right_at += out_index.at(static_cast<size_t>(leg)) * step.right_out_stride.at(static_cast<size_t>(leg));
        }
        c10::complex<double> value{0.0, 0.0};
        for (int64_t sum_at = 0; sum_at < step.sum_total; ++sum_at)
        {
          int64_t one = left_at;
          int64_t other = right_at;
          for (int64_t leg = 0; leg < sum_size; ++leg)
          {
            one += sum_index.at(static_cast<size_t>(leg)) * step.left_sum_stride.at(static_cast<size_t>(leg));
            other += sum_index.at(static_cast<size_t>(leg)) * step.right_sum_stride.at(static_cast<size_t>(leg));
          }
          value += left[one] * right[other];
          for (int64_t leg = sum_size; leg-- > 0;)
          {
            if (++sum_index.at(static_cast<size_t>(leg)) < step.summed_shape.at(static_cast<size_t>(leg))) break;
            sum_index.at(static_cast<size_t>(leg)) = 0;
          }
        }
        out[at] = value;
        for (int64_t leg = out_size; leg-- > 0;)
        {
          if (++out_index.at(static_cast<size_t>(leg)) < step.out_shape.at(static_cast<size_t>(leg))) break;
          out_index.at(static_cast<size_t>(leg)) = 0;
        }
      }
    }

    using PlanKey = std::tuple<std::string, std::vector<std::vector<int64_t>>>;

    std::vector<int64_t> legs_signature(const Tensor &tensor)
    {
      std::vector<int64_t> out;
      for (size_t at = 0; at < tensor.legs.size(); ++at)
      {
        const Leg &leg = tensor.legs.at(at);
        out.push_back(tensor.above.at(at) ? 1 : 0);
        out.push_back(leg.nblocks());
        for (int64_t block = 0; block < leg.nblocks(); ++block)
        {
          const Sector &sector = leg.sector(block);
          out.insert(out.end(), sector.begin(), sector.end());
          out.push_back(leg.multiplicity(block));
        }
      }
      return out;
    }

    std::map<PlanKey, Plan> &plan_cache()
    {
      static thread_local std::map<PlanKey, Plan> cache;
      return cache;
    }

    // The order the operands are folded in: the one that makes the sum of the intermediate products
    // smallest, found exactly up to ten operands and greedily beyond.
    std::vector<int64_t> fold_order(const std::vector<Tensor> &operands,
                                    const std::vector<std::vector<std::string>> &labels)
    {
      const int64_t count = static_cast<int64_t>(operands.size());
      std::vector<int64_t> order{0};
      if (count <= 10)
      {
        // The size of a partial product: the legs of the operands already folded that a label of
        // an operand still to come keeps.
        std::map<std::string, int64_t> size;
        for (size_t one = 0; one < operands.size(); ++one)
          for (size_t leg = 0; leg < operands.at(one).legs.size(); ++leg)
          {
            const std::string &label = labels.at(one).at(leg);
            if (size.count(label) != 0) continue;
            int64_t total = 0;
            for (int64_t block = 0; block < operands.at(one).legs.at(leg).nblocks(); ++block)
              total += operands.at(one).legs.at(leg).multiplicity(block);
            size.emplace(label, total);
          }
        std::vector<std::vector<std::string>> live(static_cast<size_t>(1) << count);
        // live[mask] = the labels the product of the operands in `mask` still carries.
        live.at(1) = labels.at(0);
        for (int64_t mask = 1; mask < (int64_t(1) << count); ++mask)
        {
          if (mask == 1) continue;
          if ((mask & 1) == 0) continue;
          for (int64_t bit = 1; bit < count; ++bit)
            if (mask & (int64_t(1) << bit))
            {
              std::vector<std::string> before = live.at(mask ^ (int64_t(1) << bit));
              const std::vector<std::string> &added = labels.at(static_cast<size_t>(bit));
              std::vector<std::string> after;
              for (const std::string &label : before)
                if (std::find(added.begin(), added.end(), label) == added.end()) after.push_back(label);
              for (const std::string &label : added)
                if (std::find(before.begin(), before.end(), label) == before.end()) after.push_back(label);
              live.at(mask) = std::move(after);
              break;
            }
        }
        const auto cost = [&](const std::vector<std::string> &live_labels)
        {
          double product = 1.0;
          for (const std::string &label : live_labels) product *= static_cast<double>(size.at(label));
          return product;
        };
        const int64_t full = (int64_t(1) << count) - 1;
        std::vector<double> best(static_cast<size_t>(full) + 1, std::numeric_limits<double>::infinity());
        std::vector<int64_t> last(static_cast<size_t>(full) + 1, -1);
        best.at(1) = 0.0;
        for (int64_t mask = 3; mask <= full; ++mask)
        {
          if ((mask & 1) == 0) continue;
          for (int64_t bit = 1; bit < count; ++bit)
          {
            if ((mask & (int64_t(1) << bit)) == 0) continue;
            const int64_t rest = mask ^ (int64_t(1) << bit);
            if (best.at(static_cast<size_t>(rest)) == std::numeric_limits<double>::infinity()) continue;
            const double candidate = best.at(static_cast<size_t>(rest)) + cost(live.at(static_cast<size_t>(mask)));
            if (candidate < best.at(static_cast<size_t>(mask)))
            {
              best.at(static_cast<size_t>(mask)) = candidate;
              last.at(static_cast<size_t>(mask)) = bit;
            }
          }
        }
        order.clear();
        for (int64_t mask = full; mask != 1;)
        {
          const int64_t bit = last.at(static_cast<size_t>(mask));
          if (bit < 0) throw std::logic_error("the fold order left no step to take");
          order.push_back(bit);
          mask ^= int64_t(1) << bit;
        }
        order.push_back(0);
        std::reverse(order.begin(), order.end());
        return order;
      }
      // Too many operands for every subset: fold them in the order the equation writes them.
      order.clear();
      for (int64_t at = 0; at < count; ++at) order.push_back(at);
      return order;
    }

    // The configurations of blocks and the steps their fold takes.
    Plan build(const Spec &spec, const std::vector<Tensor> &operands)
    {
      Plan plan;
      plan.spec = spec;
      for (const Tensor &operand : operands)
      {
        std::vector<std::vector<int64_t>> keys;
        for (const auto &[key, block] : operand.blocks) keys.push_back(key);
        plan.keys.push_back(std::move(keys));
      }
      std::map<std::string, std::pair<size_t, size_t>> first;
      for (size_t one = 0; one < operands.size(); ++one)
        for (size_t leg = 0; leg < spec.labels.at(one).size(); ++leg)
          if (first.count(spec.labels.at(one).at(leg)) == 0)
            first.emplace(spec.labels.at(one).at(leg), std::make_pair(one, leg));
      std::vector<std::vector<int64_t>> configurations;
      for (size_t at = 0; at < plan.keys.front().size(); ++at)
        configurations.push_back({static_cast<int64_t>(at)});
      for (size_t one = 1; one < operands.size(); ++one)
      {
        std::vector<std::tuple<size_t, size_t, size_t>> pairs;
        for (size_t leg = 0; leg < spec.labels.at(one).size(); ++leg)
        {
          const auto found = first.find(spec.labels.at(one).at(leg));
          if (found == first.end()) throw std::logic_error("a label lost its first operand");
          if (found->second.first >= one) continue;
          pairs.emplace_back(found->second.first, found->second.second, leg);
        }
        std::map<std::vector<Sector>, std::vector<int64_t>> index;
        for (size_t at = 0; at < plan.keys.at(one).size(); ++at)
        {
          std::vector<Sector> sectors;
          for (const auto &[op, op_leg, leg] : pairs)
            sectors.push_back(operands.at(one).legs.at(leg).sector(plan.keys.at(one).at(at).at(leg)));
          index[std::move(sectors)].push_back(static_cast<int64_t>(at));
        }
        std::vector<std::vector<int64_t>> joined;
        for (const std::vector<int64_t> &state : configurations)
        {
          std::vector<Sector> wanted;
          for (const auto &[op, op_leg, leg] : pairs)
          {
            const std::vector<int64_t> &key = plan.keys.at(op).at(static_cast<size_t>(state.at(op)));
            const Sector &sector = operands.at(op).legs.at(op_leg).sector(key.at(op_leg));
            const bool same_side = operands.at(op).above.at(op_leg) == operands.at(one).above.at(leg);
            wanted.push_back(same_side ? operands.at(op).cat->dual(sector) : sector);
          }
          const auto found = index.find(wanted);
          if (found == index.end()) continue;
          for (const int64_t at : found->second)
          {
            std::vector<int64_t> extended = state;
            extended.push_back(at);
            joined.push_back(std::move(extended));
          }
        }
        configurations = std::move(joined);
      }
      // The legs of the result: the side its case asks for, and the space as it is then stored.
      for (size_t at = 0; at < spec.output.size(); ++at)
      {
        const auto [op, leg] = first.at(spec.output.at(at));
        const bool inherited = operands.at(op).above.at(leg);
        const bool wanted = spec.output_above.at(at);
        plan.output_legs.push_back(inherited == wanted ? operands.at(op).legs.at(leg)
                                                       : operands.at(op).legs.at(leg).conj());
        plan.output_above.push_back(wanted);
      }
      // The output blocks, with the key every configuration lands in and the shape of its data.
      std::map<std::vector<int64_t>, int64_t> output_of;
      for (const std::vector<int64_t> &state : configurations)
      {
        std::vector<int64_t> key;
        for (size_t at = 0; at < spec.output.size(); ++at)
        {
          const auto [op, leg] = first.at(spec.output.at(at));
          const Sector &sector = operands.at(op).legs.at(leg).sector(
            plan.keys.at(op).at(static_cast<size_t>(state.at(op))).at(leg));
          const Sector &stored = operands.at(op).above.at(leg) == spec.output_above.at(at)
                                   ? sector : operands.at(op).cat->dual(sector);
          key.push_back(block_of(plan.output_legs.at(at), stored));
        }
        if (output_of.count(key) == 0)
        {
          output_of.emplace(key, static_cast<int64_t>(plan.output_keys.size()));
          plan.output_keys.push_back(key);
        }
      }
      for (const std::vector<int64_t> &key : plan.output_keys)
      {
        std::vector<int64_t> shape;
        for (size_t at = 0; at < key.size(); ++at)
          shape.push_back(plan.output_legs.at(at).multiplicity(key.at(at)));
        plan.output_shape.push_back(shape);
      }
      const std::vector<int64_t> order = fold_order(operands, spec.labels);
      plan.order = order;
      int64_t scratch = 0;
      for (const std::vector<int64_t> &state : configurations)
      {
        Plan::Run run;
        run.blocks = state;
        // The fold: the first block of the order, then every other one against the accumulator's
        // labels.
        const int64_t first_operand = order.front();
        std::vector<std::string> labels = spec.labels.at(first_operand);
        std::vector<int64_t> shape;
        for (size_t at = 0; at < spec.labels.at(first_operand).size(); ++at)
          shape.push_back(operands.at(first_operand).legs.at(at)
                            .multiplicity(plan.keys.at(first_operand)
                                            .at(static_cast<size_t>(state.at(first_operand))).at(at)));
        for (size_t step_at = 1; step_at < order.size(); ++step_at)
        {
          const int64_t one = order.at(step_at);
          std::vector<int64_t> right_shape;
          for (size_t leg = 0; leg < spec.labels.at(one).size(); ++leg)
            right_shape.push_back(operands.at(one).legs.at(leg)
                                    .multiplicity(plan.keys.at(one).at(static_cast<size_t>(state.at(one))).at(leg)));
          const Step step = plan_step(shape, {}, labels, right_shape, spec.labels.at(one));
          run.steps.push_back(step);
          std::vector<std::string> kept;
          for (size_t at = 0; at < labels.size(); ++at)
            if (std::find(spec.labels.at(one).begin(), spec.labels.at(one).end(), labels.at(at)) ==
                spec.labels.at(one).end())
              kept.push_back(labels.at(at));
          for (const std::string &label : spec.labels.at(one))
            if (std::find(labels.begin(), labels.end(), label) == labels.end()) kept.push_back(label);
          labels = std::move(kept);
          shape = step.out_shape;
        }
        // Where the last result lands and how its axes are ordered.
        for (const std::string &label : spec.output)
          run.output_order.push_back(position_of(labels, label));
        run.output_key = plan.output_keys.at(0);
        for (const auto &[key, index] : output_of)
        {
          std::vector<int64_t> wanted;
          for (size_t at = 0; at < spec.output.size(); ++at)
          {
            const auto [op, leg] = first.at(spec.output.at(at));
            const Sector &sector = operands.at(op).legs.at(leg).sector(
              plan.keys.at(op).at(static_cast<size_t>(state.at(op))).at(leg));
            const Sector &stored = operands.at(op).above.at(leg) == spec.output_above.at(at)
                                     ? sector : operands.at(op).cat->dual(sector);
            wanted.push_back(block_of(plan.output_legs.at(at), stored));
          }
          if (wanted == key)
          {
            run.output_key = key;
            run.output_index = index;
            break;
          }
        }
        int64_t total = 0;
        for (const Step &step : run.steps) total += step.out_total;
        int64_t offset = scratch;
        for (size_t at = 0; at < run.steps.size(); ++at)
        {
          run.scratch.push_back(offset);
          offset += run.steps.at(at).out_total;
        }
        scratch += total;
        plan.runs.push_back(std::move(run));
      }
      plan.scratch_total = scratch;
      return plan;
    }

  } // namespace

  Tensor einsum(const std::string &spec, const std::vector<Tensor> &operands)
  {
    if (operands.empty()) throw std::invalid_argument("an einsum needs at least one operand");
    const Spec parsed = parse(spec, operands);
    const Group &cat = *operands.front().cat;
    Sector qtotal = cat.trivial();
    for (const Tensor &operand : operands) qtotal = combine(cat, qtotal, operand.qtotal);
    std::map<std::string, std::pair<size_t, size_t>> first;
    for (size_t one = 0; one < operands.size(); ++one)
      for (size_t leg = 0; leg < parsed.labels.at(one).size(); ++leg)
        if (first.count(parsed.labels.at(one).at(leg)) == 0)
          first.emplace(parsed.labels.at(one).at(leg), std::make_pair(one, leg));
    for (const std::string &label : parsed.output)
      if (first.count(label) == 0) throw std::invalid_argument("the output label does not name a leg");
    PlanKey key{spec, {}};
    for (const Tensor &operand : operands) std::get<1>(key).push_back(legs_signature(operand));
    std::map<PlanKey, Plan> &cache = plan_cache();
    auto found = cache.find(key);
    if (found == cache.end())
    {
      if (cache.size() > 64) cache.clear();
      found = cache.emplace(key, build(parsed, operands)).first;
    }
    const Plan &plan = found->second;
    Tensor out = empty(operands.front().cat, plan.output_legs, plan.output_above, qtotal);
    for (size_t at = 0; at < plan.output_keys.size(); ++at)
      out.blocks.at(plan.output_keys.at(at)) = at::zeros(
        plan.output_shape.at(at), at::TensorOptions().dtype(at::kComplexDouble));
    // The data of every operand by the block order the plan uses: the map order, resolved once.
    std::vector<std::vector<const c10::complex<double> *>> pointers(operands.size());
    for (size_t one = 0; one < operands.size(); ++one)
    {
      if (operands.at(one).blocks.size() != plan.keys.at(one).size())
        throw std::logic_error("the cached plan does not match the blocks of an operand");
      for (const auto &[key, block] : operands.at(one).blocks)
        pointers.at(one).push_back(block.data_ptr<c10::complex<double>>());
    }
    std::vector<c10::complex<double>> scratch(static_cast<size_t>(plan.scratch_total));
    for (const Plan::Run &run : plan.runs)
    {
      const c10::complex<double> *left_data = pointers.at(static_cast<size_t>(plan.order.front()))
                                                .at(static_cast<size_t>(run.blocks.at(static_cast<size_t>(plan.order.front()))));
      for (size_t step_at = 0; step_at < run.steps.size(); ++step_at)
      {
        const Step &step = run.steps.at(step_at);
        const int64_t right_operand = plan.order.at(step_at + 1);
        const c10::complex<double> *right_data =
          pointers.at(static_cast<size_t>(right_operand))
            .at(static_cast<size_t>(run.blocks.at(static_cast<size_t>(right_operand))));
        c10::complex<double> *target = scratch.data() + run.scratch.at(step_at);
        run_step(step, step_at == 0 ? left_data : scratch.data() + run.scratch.at(step_at - 1),
                 right_data, target);
      }
      // The result, permuted to the output order.
      const Step &last = run.steps.back();
      at::Tensor &block = out.blocks.at(run.output_key);
      auto *target = block.data_ptr<c10::complex<double>>();
      // The axes of the last step are the labels' order; the output order selects them.
      std::vector<int64_t> shape = last.out_shape;
      std::vector<int64_t> strides = strides_of_shape(shape);
      std::vector<int64_t> output_strides =
        strides_of_shape(plan.output_shape.at(static_cast<size_t>(run.output_index)));
      std::array<int64_t, 8> index{};
      const int64_t total = last.out_total;
      for (int64_t at = 0; at < total; ++at)
      {
        int64_t source = 0;
        int64_t destination = 0;
        for (size_t leg = 0; leg < run.output_order.size(); ++leg)
        {
          const int64_t value = index.at(leg);
          source += value * strides.at(static_cast<size_t>(run.output_order.at(leg)));
          destination += value * output_strides.at(leg);
        }
        target[destination] += scratch.data()[run.scratch.at(run.steps.size() - 1) + source];
        for (size_t leg = run.output_order.size(); leg-- > 0;)
        {
          if (++index.at(leg) < shape.at(run.output_order.at(leg))) break;
          index.at(leg) = 0;
        }
      }
    }
    return out;
  }

  std::tuple<int64_t, int64_t, int64_t> plan_stats(const std::string &spec,
                                                  const std::vector<Tensor> &operands)
  {
    const Spec parsed = parse(spec, operands);
    const Plan plan = build(parsed, operands);
    int64_t out_total = 0;
    int64_t sum_total = 0;
    for (const Plan::Run &run : plan.runs)
      for (const Step &step : run.steps)
      {
        out_total += step.out_total;
        sum_total += step.sum_total;
      }
    return {static_cast<int64_t>(plan.runs.size()), out_total, sum_total};
  }

} // namespace sym::flat
