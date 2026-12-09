// The group layer: the fusion every group shares, and the associator derived from the vertices so
// that a group states no symbol but the Clebsch-Gordan tensor.
#include "cat.h"

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace sym
{

  c10::Device default_device()
  {
    // A small system profiles better on the host: a block is a few hundred entries, which a kernel
    // launch costs more than to multiply.
    if (const char *wanted = std::getenv("TENTORCH_DEVICE"); wanted != nullptr && std::string(wanted) == "cpu")
      return c10::Device(c10::kCPU);
    return at::globalContext().hasCUDA() ? c10::Device(c10::kCUDA) : c10::Device(c10::kCPU);
  }

  Group::Group(std::string name, c10::Device device)
      : name_(std::move(name)), device_(device) {}

  const std::string &Group::name() const { return name_; }

  c10::Device Group::device() const { return device_; }

  const std::vector<Outcome> &Group::outcomes(const Sector &a, const Sector &b) const
  {
    const std::pair<Sector, Sector> asked{a, b};
    auto found = outcomes_cache_.find(asked);
    if (found == outcomes_cache_.end())
    {
      found = outcomes_cache_.emplace(asked, compute_outcomes(a, b)).first;
    }
    return found->second;
  }

  void Group::clear_cache() const
  {
    outcomes_cache_.clear();
    cg_cache_.clear();
    f_cache_.clear();
  }

  // The multiplicity of `a (x) b -> c`: how many distinct vertices couple the pair into `c`, and
  // zero when they do not couple to it at all.
  int64_t Group::n_symbol(const Sector &a, const Sector &b, const Sector &c) const
  {
    for (const Outcome &outcome : outcomes(a, b))
    {
      if (outcome.sector == c)
      {
        return outcome.multiplicity;
      }
    }
    return 0;
  }

  // Whether `a (x) b` couples to `c` at all.
  bool Group::can_fuse_to(const Sector &a, const Sector &b, const Sector &c) const
  {
    return n_symbol(a, b, c) > 0;
  }

  std::vector<FIndex> Group::f_rows(const Sector &a, const Sector &b, const Sector &c,
                                    const Sector &d) const
  {
    std::vector<FIndex> rows;
    for (const Outcome &e : outcomes(a, b))
    {
      const int64_t copies = n_symbol(e.sector, c, d);
      for (int64_t inner = 0; inner < e.multiplicity; ++inner)
      {
        for (int64_t outer = 0; outer < copies; ++outer)
        {
          rows.push_back(FIndex{e.sector, inner, outer});
        }
      }
    }
    return rows;
  }

  std::vector<FIndex> Group::f_columns(const Sector &a, const Sector &b, const Sector &c,
                                       const Sector &d) const
  {
    std::vector<FIndex> columns;
    for (const Outcome &f : outcomes(b, c))
    {
      const int64_t copies = n_symbol(a, f.sector, d);
      for (int64_t inner = 0; inner < f.multiplicity; ++inner)
      {
        for (int64_t outer = 0; outer < copies; ++outer)
        {
          columns.push_back(FIndex{f.sector, inner, outer});
        }
      }
    }
    return columns;
  }

  at::Tensor Group::clebsch_gordan(const Sector &a, const Sector &b, const Sector &c,
                                   int64_t copy) const
  {
    const std::tuple<Sector, Sector, Sector, int64_t> key{a, b, c, copy};
    const auto found = cg_cache_.find(key);
    if (found != cg_cache_.end())
    {
      return found->second;
    }
    // Every vertex is stored in the group's scalar type, so a product with a block never mixes
    // dtypes: `matmul` does not promote.
    return cg_cache_.emplace(key, compute_clebsch_gordan(a, b, c, copy).to(dtype())).first->second;
  }

  at::Tensor Group::associator(const Sector &a, const Sector &b, const Sector &c,
                               const Sector &d) const
  {
    const std::tuple<Sector, Sector, Sector, Sector> key{a, b, c, d};
    const auto held = f_cache_.find(key);
    if (held != f_cache_.end()) return held->second;
    // The recoupling weights read the symbol coefficient by coefficient on the host, and the symbol
    // is built there, so no device copy is involved.
    // The normalisation the matrix is written in: every vertex is an isometry onto its coupled
    // sector, $\|C^{c}_{ab}\|^{2} = d_c$ for each copy, so a tree over legs with root $r$ satisfies
    // $\|\text{tree}\|^{2} = d_r$ and two different trees are orthogonal.  Rows are the left trees
    // $((a b) c) \to d$ of `f_rows`, columns the right trees $(a (b c)) \to d$ of `f_columns`, and
    // the two bracketings are related by
    //   \text{left}_{r} = \sum_{c} F^{d}_{abc}[r, c] \, \text{right}_{c}.
    // The overlap $\langle \text{left}_{r}, \text{right}_{c} \rangle$ therefore carries $d_d$ once,
    // so the division below gives the matrix of that relation.
    std::vector<at::Tensor> left;
    for (const FIndex &row : f_rows(a, b, c, d))
    {
      left.push_back(
        at::einsum("abe,ecd->abcd",
                   {clebsch_gordan(a, b, row.sector, row.inner),
                    clebsch_gordan(row.sector, c, d, row.outer)}));
    }
    std::vector<at::Tensor> right;
    for (const FIndex &column : f_columns(a, b, c, d))
    {
      right.push_back(
        at::einsum("bce,aed->abcd",
                   {clebsch_gordan(b, c, column.sector, column.inner),
                    clebsch_gordan(a, column.sector, d, column.outer)}));
    }
    const int64_t rows = static_cast<int64_t>(left.size());
    const int64_t cols = static_cast<int64_t>(right.size());
    if (rows == 0 || cols == 0)
    {
      return at::zeros({rows, cols}, at::TensorOptions().dtype(dtype()));
    }
    // Each tree is an isometry into d, so the overlap carries q_dim(d) once.
    const at::Tensor overlap = at::matmul(at::stack(left, 0).flatten(1),
                                          at::stack(right, 0).conj().flatten(1).transpose(0, 1));
    return f_cache_.emplace(key, (overlap / q_dim(d)).reshape({rows, cols})).first->second;
  }

} // namespace sym
