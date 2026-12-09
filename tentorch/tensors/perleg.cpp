// The per-leg form of the five operands of the DMRG action, and one hand-written kernel that walks
// the configurations inside a single call: the prototype for the comparison with the tree basis.
#include "perleg.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "layout.h"

namespace sym
{

  namespace
  {

    // One block of the per-leg form: the sector of every leg, and the data as a dense array over the
    // multiplicities.
    struct Entry
    {
      std::vector<Sector> sectors;
      at::Tensor data;
    };

    std::vector<Entry> flatten(const Tensor &tensor)
    {
      std::vector<Entry> entries;
      const Group &cat = *tensor.cat();
      for (const BlockKey &key : tensor.keys())
      {
        const SideLayout &rows = layouts().side(cat, tensor.codomain(), key.codomain);
        const SideLayout &columns = layouts().side(cat, tensor.domain(), key.domain);
        const at::Tensor &block = tensor.block(key.codomain, key.domain, key.copy);
        for (size_t row = 0; row < rows.trees.size(); ++row)
        {
          const FusionTree &row_tree = rows.trees.at(row);
          std::vector<int64_t> row_shape;
          for (size_t leg = 0; leg < tensor.codomain().size(); ++leg)
          {
            const Leg &one = tensor.codomain().at(leg);
            row_shape.push_back(one.multiplicity(block_of(one, row_tree.sectors.at(leg))));
          }
          for (size_t column = 0; column < columns.trees.size(); ++column)
          {
            const FusionTree &column_tree = columns.trees.at(column);
            Entry entry;
            entry.sectors = row_tree.sectors;
            entry.sectors.insert(entry.sectors.end(), column_tree.sectors.begin(),
                                 column_tree.sectors.end());
            std::vector<int64_t> shape = row_shape;
            for (size_t leg = 0; leg < tensor.domain().size(); ++leg)
            {
              const Leg &one = tensor.domain().at(leg);
              shape.push_back(one.multiplicity(block_of(one, column_tree.sectors.at(leg))));
            }
            const int64_t row_span = rows.offsets.at(row + 1) - rows.offsets.at(row);
            const int64_t column_span = columns.offsets.at(column + 1) - columns.offsets.at(column);
            entry.data = block.narrow(0, rows.offsets.at(row), row_span)
                           .narrow(1, columns.offsets.at(column), column_span)
                           .contiguous()
                           .reshape(shape);
            for (const Entry &seen : entries)
              if (seen.sectors == entry.sectors)
                throw std::invalid_argument("two trees of one block name the same leg sectors");
            entries.push_back(std::move(entry));
          }
        }
      }
      return entries;
    }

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

    // One contraction step of one configuration, with every stride worked out in advance so that
    // running it touches no allocator.
    struct Step
    {
      std::vector<int64_t> out_shape;
      std::vector<int64_t> a_out_stride;
      std::vector<int64_t> b_out_stride;
      std::vector<int64_t> summed_shape;
      std::vector<int64_t> a_sum_stride;
      std::vector<int64_t> b_sum_stride;
      int64_t sum_total = 1;
      int64_t out_total = 1;
    };

    // `out = sum over the summed labels of a * b`; the free labels sit in the order of a then b.
    Step plan_step(const std::vector<int64_t> &a_sizes, const std::vector<std::string> &a_labels,
                   const std::vector<int64_t> &a_strides, const std::vector<std::string> &b_labels,
                   const std::vector<int64_t> &b_sizes, const std::vector<int64_t> &b_strides,
                   const std::vector<std::string> &summed)
    {
      const auto at_of = [](const std::vector<std::string> &labels, const std::string &label)
      {
        return static_cast<int64_t>(std::find(labels.begin(), labels.end(), label) - labels.begin());
      };
      Step step;
      for (const std::string &label : a_labels)
        if (std::find(summed.begin(), summed.end(), label) == summed.end())
        {
          step.out_shape.push_back(a_sizes.at(static_cast<size_t>(at_of(a_labels, label))));
          step.a_out_stride.push_back(a_strides.at(static_cast<size_t>(at_of(a_labels, label))));
          step.b_out_stride.push_back(0);
        }
      for (const std::string &label : b_labels)
        if (std::find(summed.begin(), summed.end(), label) == summed.end())
        {
          const int64_t in_a = at_of(a_labels, label);
          const int64_t in_b = at_of(b_labels, label);
          step.out_shape.push_back(b_sizes.at(static_cast<size_t>(in_b)));
          step.a_out_stride.push_back(in_a < static_cast<int64_t>(a_labels.size()) ? a_strides.at(static_cast<size_t>(in_a)) : 0);
          step.b_out_stride.push_back(b_strides.at(static_cast<size_t>(in_b)));
        }
      for (const std::string &label : summed)
      {
        const int64_t in_a = at_of(a_labels, label);
        const int64_t in_b = at_of(b_labels, label);
        if (in_a == static_cast<int64_t>(a_labels.size()) || in_b == static_cast<int64_t>(b_labels.size()))
          throw std::logic_error("the summed label '" + label + "' is not in both operands");
        if (a_sizes.at(static_cast<size_t>(in_a)) != b_sizes.at(static_cast<size_t>(in_b)))
          throw std::logic_error("the summed label '" + label + "' has two sizes");
        step.summed_shape.push_back(a_sizes.at(static_cast<size_t>(in_a)));
        step.a_sum_stride.push_back(a_strides.at(static_cast<size_t>(in_a)));
        step.b_sum_stride.push_back(b_strides.at(static_cast<size_t>(in_b)));
      }
      for (const int64_t size : step.out_shape) step.out_total *= size;
      for (const int64_t size : step.summed_shape) step.sum_total *= size;
      return step;
    }

    void run_step(const Step &step, const c10::complex<double> *a, const c10::complex<double> *b,
                  c10::complex<double> *out)
    {
      const int64_t out_size = static_cast<int64_t>(step.out_shape.size());
      const int64_t sum_size = static_cast<int64_t>(step.summed_shape.size());
      std::array<int64_t, 8> out_index{};
      std::array<int64_t, 8> sum_index{};
      for (int64_t at = 0; at < step.out_total; ++at)
      {
        int64_t a_offset = 0;
        int64_t b_offset = 0;
        for (int64_t leg = 0; leg < out_size; ++leg)
        {
          a_offset += out_index.at(static_cast<size_t>(leg)) * step.a_out_stride.at(static_cast<size_t>(leg));
          b_offset += out_index.at(static_cast<size_t>(leg)) * step.b_out_stride.at(static_cast<size_t>(leg));
        }
        c10::complex<double> value{0.0, 0.0};
        for (int64_t sum_at = 0; sum_at < step.sum_total; ++sum_at)
        {
          int64_t a_at = a_offset;
          int64_t b_at = b_offset;
          for (int64_t leg = 0; leg < sum_size; ++leg)
          {
            a_at += sum_index.at(static_cast<size_t>(leg)) * step.a_sum_stride.at(static_cast<size_t>(leg));
            b_at += sum_index.at(static_cast<size_t>(leg)) * step.b_sum_stride.at(static_cast<size_t>(leg));
          }
          value += a[a_at] * b[b_at];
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

    // The whole action planned: every configuration carries its four steps and the offsets of their
    // intermediate results in one scratch buffer, and every output block is allocated here.
    struct Plan
    {
      std::vector<std::vector<Entry>> cells;
      struct Run
      {
        std::array<int64_t, 5> entries{};
        std::array<Step, 4> steps;
        std::array<int64_t, 4> scratch{};
        int64_t output = 0;
        std::vector<int64_t> piece_shape;
      };
      std::vector<Run> runs;
      std::vector<std::vector<Sector>> output_keys;
      std::vector<at::Tensor> output_blocks;
      std::vector<int64_t> scratch_offset;
      int64_t scratch_total = 0;
    };

    const std::vector<std::string> &labels_of(int64_t operand)
    {
      static const std::vector<std::vector<std::string>> labels{
        {"e", "i", "a"}, {"i", "p", "q", "j"}, {"j", "r", "s", "k"}, {"f", "k", "b"}, {"a", "q", "b", "s"}};
      return labels.at(static_cast<size_t>(operand));
    }

    Plan build_plan(const std::vector<Tensor> &operands)
    {
      Plan plan;
      for (const Tensor &operand : operands) plan.cells.push_back(flatten(operand));
      const std::vector<size_t> above{2, 2, 2, 2, 2};
      const auto &labels = labels_of;
      std::map<std::string, std::vector<std::pair<size_t, size_t>>> places;
      for (size_t one = 0; one < operands.size(); ++one)
        for (size_t leg = 0; leg < labels(static_cast<int64_t>(one)).size(); ++leg)
          places[labels(static_cast<int64_t>(one)).at(leg)].push_back({one, leg});
      std::vector<std::vector<int64_t>> configurations;
      for (size_t at = 0; at < plan.cells.front().size(); ++at)
        configurations.push_back({static_cast<int64_t>(at)});
      for (size_t one = 1; one < operands.size(); ++one)
      {
        std::vector<std::tuple<size_t, size_t, size_t, bool>> pairs;
        for (size_t leg = 0; leg < labels(static_cast<int64_t>(one)).size(); ++leg)
        {
          const std::vector<std::pair<size_t, size_t>> &found =
            places.at(labels(static_cast<int64_t>(one)).at(leg));
          if (found.size() != 2) continue;
          const std::pair<size_t, size_t> other = found.at(0).first == one ? found.at(1) : found.at(0);
          if (other.first >= one) continue;
          pairs.emplace_back(other.first, other.second, leg,
                             (leg < above.at(one)) == (other.second < above.at(other.first)));
        }
        std::map<std::vector<Sector>, std::vector<int64_t>> index;
        for (size_t at = 0; at < plan.cells.at(one).size(); ++at)
        {
          std::vector<Sector> key;
          for (const auto &[op, other_leg, leg, same_side] : pairs)
            key.push_back(plan.cells.at(one).at(at).sectors.at(leg));
          index[std::move(key)].push_back(static_cast<int64_t>(at));
        }
        std::vector<std::vector<int64_t>> joined;
        for (const std::vector<int64_t> &state : configurations)
        {
          std::vector<Sector> key;
          for (const auto &[op, other_leg, leg, same_side] : pairs)
          {
            const Sector &sector = plan.cells.at(op).at(static_cast<size_t>(state.at(op))).sectors.at(other_leg);
            key.push_back(same_side ? operands.at(op).cat()->dual(sector) : sector);
          }
          const auto found = index.find(key);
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

      // The output blocks, one per closing of the sectors the result names.
      std::map<std::vector<Sector>, int64_t> output_of;
      for (const std::vector<int64_t> &state : configurations)
      {
        const std::vector<Sector> key{
          plan.cells.at(0).at(static_cast<size_t>(state.at(0))).sectors.at(0),
          plan.cells.at(1).at(static_cast<size_t>(state.at(1))).sectors.at(1),
          plan.cells.at(3).at(static_cast<size_t>(state.at(3))).sectors.at(0),
          plan.cells.at(2).at(static_cast<size_t>(state.at(2))).sectors.at(1)};
        if (output_of.count(key) == 0)
        {
          output_of.emplace(key, static_cast<int64_t>(plan.output_keys.size()));
          plan.output_keys.push_back(key);
        }
      }
      plan.output_blocks.resize(plan.output_keys.size());
      // Every configuration planned, with the scratch laid out after the shapes are known.
      int64_t scratch = 0;
      for (const std::vector<int64_t> &state : configurations)
      {
        Plan::Run run;
        for (size_t one = 0; one < operands.size(); ++one) run.entries.at(one) = state.at(one);
        const auto sizes = [&](int64_t operand)
        {
          const at::Tensor &data = plan.cells.at(static_cast<size_t>(operand)).at(
            static_cast<size_t>(run.entries.at(static_cast<size_t>(operand)))).data;
          std::vector<int64_t> out;
          for (int64_t at = 0; at < data.dim(); ++at) out.push_back(data.size(at));
          return out;
        };
        const auto strides = [&](int64_t operand)
        {
          const at::Tensor &data = plan.cells.at(static_cast<size_t>(operand)).at(
            static_cast<size_t>(run.entries.at(static_cast<size_t>(operand)))).data;
          return strides_of(data);
        };
        const std::vector<int64_t> a_sizes = sizes(0);
        const std::vector<int64_t> a_strides = strides(0);
        const std::vector<int64_t> b_sizes = sizes(4);
        const std::vector<int64_t> b_strides = strides(4);
        run.steps.at(0) = plan_step(a_sizes, labels(0), a_strides, labels(4), b_sizes, b_strides, {"a"});
        std::vector<int64_t> sizes_mid = run.steps.at(0).out_shape;
        std::vector<int64_t> strides_mid;
        int64_t step_stride = 1;
        for (int64_t at = static_cast<int64_t>(sizes_mid.size()) - 1; at >= 0; --at)
        {
          strides_mid.insert(strides_mid.begin(), step_stride);
          step_stride *= sizes_mid.at(static_cast<size_t>(at));
        }
        run.steps.at(1) = plan_step(sizes_mid, {"e", "i", "q", "b", "s"}, strides_mid, labels(1),
                                    sizes(1), strides(1), {"i", "q"});
        sizes_mid = run.steps.at(1).out_shape;
        strides_mid.clear();
        step_stride = 1;
        for (int64_t at = static_cast<int64_t>(sizes_mid.size()) - 1; at >= 0; --at)
        {
          strides_mid.insert(strides_mid.begin(), step_stride);
          step_stride *= sizes_mid.at(static_cast<size_t>(at));
        }
        run.steps.at(2) = plan_step(sizes_mid, {"e", "b", "s", "p", "j"}, strides_mid, labels(2),
                                    sizes(2), strides(2), {"j", "s"});
        sizes_mid = run.steps.at(2).out_shape;
        strides_mid.clear();
        step_stride = 1;
        for (int64_t at = static_cast<int64_t>(sizes_mid.size()) - 1; at >= 0; --at)
        {
          strides_mid.insert(strides_mid.begin(), step_stride);
          step_stride *= sizes_mid.at(static_cast<size_t>(at));
        }
        run.steps.at(3) = plan_step(sizes_mid, {"e", "b", "p", "r", "k"}, strides_mid, labels(3),
                                    sizes(3), strides(3), {"k", "b"});
        run.piece_shape = run.steps.at(3).out_shape;
        // The scratch of every step, and the block the last result lands in.
        int64_t total = 0;
        for (const Step &one : run.steps) total += one.out_total;
        run.scratch.at(0) = scratch;
        for (int64_t at = 1; at < 4; ++at) run.scratch.at(static_cast<size_t>(at)) = run.scratch.at(static_cast<size_t>(at - 1)) + run.steps.at(static_cast<size_t>(at - 1)).out_total;
        scratch += total;
        run.output = output_of.at(std::vector<Sector>{
          plan.cells.at(0).at(static_cast<size_t>(run.entries.at(0))).sectors.at(0),
          plan.cells.at(1).at(static_cast<size_t>(run.entries.at(1))).sectors.at(1),
          plan.cells.at(3).at(static_cast<size_t>(run.entries.at(3))).sectors.at(0),
          plan.cells.at(2).at(static_cast<size_t>(run.entries.at(2))).sectors.at(1)});
        plan.runs.push_back(std::move(run));
      }
      plan.scratch_total = scratch;
      // Every output block is allocated once, at the shape of its sector tuple.
      for (const Plan::Run &run : plan.runs)
      {
        at::Tensor &block = plan.output_blocks.at(static_cast<size_t>(run.output));
        if (block.defined()) continue;
        block = at::zeros({run.piece_shape.at(0), run.piece_shape.at(1), run.piece_shape.at(3),
                           run.piece_shape.at(2)},
                          at::TensorOptions().dtype(at::kComplexDouble));
      }
      return plan;
    }

  } // namespace

  std::pair<double, double> perleg_action_seconds(const Tensor &left,
                                                  const Tensor &site,
                                                  const Tensor &follow,
                                                  const Tensor &right,
                                                  const Tensor &vector,
                                                  const int64_t repeats)
  {
    if (repeats <= 0) throw std::invalid_argument("a timing needs at least one repeat");
    Plan plan = build_plan({left, site, follow, right, vector});
    std::vector<c10::complex<double>> scratch(static_cast<size_t>(plan.scratch_total));
    double seconds = 0.0;
    const auto clock = std::chrono::steady_clock::now;
    for (int64_t repeat = 0; repeat < repeats; ++repeat)
    {
      for (at::Tensor &block : plan.output_blocks) block.zero_();
      const auto start = clock();
      for (const Plan::Run &run : plan.runs)
      {
        const c10::complex<double> *left_data = plan.cells.at(0).at(static_cast<size_t>(run.entries.at(0))).data.data_ptr<c10::complex<double>>();
        const c10::complex<double> *vector_data = plan.cells.at(4).at(static_cast<size_t>(run.entries.at(4))).data.data_ptr<c10::complex<double>>();
        const c10::complex<double> *site_data = plan.cells.at(1).at(static_cast<size_t>(run.entries.at(1))).data.data_ptr<c10::complex<double>>();
        const c10::complex<double> *follow_data = plan.cells.at(2).at(static_cast<size_t>(run.entries.at(2))).data.data_ptr<c10::complex<double>>();
        const c10::complex<double> *right_data = plan.cells.at(3).at(static_cast<size_t>(run.entries.at(3))).data.data_ptr<c10::complex<double>>();
        c10::complex<double> *first = scratch.data() + run.scratch.at(0);
        c10::complex<double> *second = scratch.data() + run.scratch.at(1);
        c10::complex<double> *third = scratch.data() + run.scratch.at(2);
        c10::complex<double> *fourth = scratch.data() + run.scratch.at(3);
        run_step(run.steps.at(0), left_data, vector_data, first);
        run_step(run.steps.at(1), first, site_data, second);
        run_step(run.steps.at(2), second, follow_data, third);
        run_step(run.steps.at(3), third, right_data, fourth);
        // The piece reads (e, p, r, f); the block holds (e, p, f, r).
        at::Tensor &block = plan.output_blocks.at(static_cast<size_t>(run.output));
        auto *out = block.data_ptr<c10::complex<double>>();
        const int64_t e = run.piece_shape.at(0), p = run.piece_shape.at(1), r = run.piece_shape.at(2),
                      f = run.piece_shape.at(3);
        for (int64_t ee = 0; ee < e; ++ee)
          for (int64_t pp = 0; pp < p; ++pp)
            for (int64_t rr = 0; rr < r; ++rr)
              for (int64_t ff = 0; ff < f; ++ff)
                out[((ee * p + pp) * f + ff) * r + rr] += fourth[((ee * p + pp) * r + rr) * f + ff];
      }
      seconds += std::chrono::duration<double>(clock() - start).count();
    }
    double norm = 0.0;
    for (const at::Tensor &block : plan.output_blocks) norm += block.abs().square().sum().item<double>();
    return {seconds / static_cast<double>(repeats), norm};
  }

} // namespace sym
