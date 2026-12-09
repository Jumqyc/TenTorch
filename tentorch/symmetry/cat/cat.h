// The groups of the engine: the sector labels, their fusion, the duality and the
// Clebsch-Gordan tensor of one vertex, which is the only symbol a group states.
#pragma once

#include <ATen/ATen.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sym
{

  /**
   * @brief The widest label the engine is built for: a sector holds at most this many integers.
   * @details SU(2) needs one entry and SU(3) two, so four covers the labels a further group would
   * plausibly use while keeping the struct small enough to sit in a vector.
   */
  constexpr int64_t kMaxSectorRank = 4;

  /**
   * @brief One sector of a group, as the integers that name it in the basis the concrete group
   * chooses, held inside the struct.
   * @details SU(2) uses one entry, the twice-spin $2j$; SU(3) uses two, the Dynkin labels $(p, q)$;
   * $Z_N$ uses one residue in $[0, N)$.  Two sectors are the same object exactly when their entries
   * are equal, so the sector doubles as the key of a block.
   *
   * The entries are held inline: a sector is built, copied and compared in the inner loops of the
   * engine, and a heap vector spent an allocation on every one of those.  `N` is the width the
   * engine instantiates — naming a sector wider than that throws rather than truncating.
   */
  template <int64_t N>
  class SectorOf
  {
  public:
    SectorOf() = default;

    /**
     * @brief The sector naming the object whose entries are the given ones.
     * @param charges The entries of the label.
     * @throws std::length_error When there are more entries than the width the engine is built for.
     */
    SectorOf(std::initializer_list<int64_t> charges) : size_(static_cast<int64_t>(charges.size()))
    {
      check_size(size_);
      std::copy(charges.begin(), charges.end(), charges_.begin());
    }

    /**
     * @brief The sector naming the object whose entries are the given ones.
     * @param charges The entries of the label.
     * @throws std::length_error When there are more entries than the width the engine is built for.
     */
    explicit SectorOf(const std::vector<int64_t> &charges) : size_(static_cast<int64_t>(charges.size()))
    {
      check_size(size_);
      std::copy(charges.begin(), charges.end(), charges_.begin());
    }

    int64_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

    /**
     * @brief One entry of the label.
     * @param index The position of the entry, counted from zero.
     * @throws std::out_of_range When the position is not one of the entries.
     */
    int64_t at(int64_t index) const
    {
      if (index < 0 || index >= size_)
      {
        throw std::out_of_range("A sector has " + std::to_string(size_) + " entries, asked for entry " +
                                std::to_string(index) + ".");
      }
      return charges_[static_cast<size_t>(index)];
    }

    int64_t operator[](int64_t index) const { return charges_[static_cast<size_t>(index)]; }

    const int64_t *begin() const { return charges_.data(); }
    const int64_t *end() const { return charges_.data() + size_; }

  private:
    void check_size(int64_t size) const
    {
      if (size > N)
      {
        throw std::length_error("A sector of " + std::to_string(size) + " entries does not fit the width " +
                                std::to_string(N) + " the engine is built for.");
      }
    }

    std::array<int64_t, N> charges_{};
    int64_t size_ = 0;
  };

  /**
   * @brief Whether two sectors name the same object.
   */
  template <int64_t N>
  bool operator==(const SectorOf<N> &left, const SectorOf<N> &right)
  {
    return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin());
  }

  /**
   * @brief The order of the sectors: lexicographic in the entries, and the shorter one first when one
   * is a prefix of the other.
   * @details Every map and set of sectors is keyed by this order, and a leg keeps its blocks sorted
   * by it.
   */
  template <int64_t N>
  bool operator<(const SectorOf<N> &left, const SectorOf<N> &right)
  {
    const int64_t common = std::min(left.size(), right.size());
    for (int64_t entry = 0; entry < common; ++entry)
    {
      if (left[entry] != right[entry]) return left[entry] < right[entry];
    }
    return left.size() < right.size();
  }

  /**
   * @brief The sector type the engine instantiates: every tensor, tree and block key holds this one.
   */
  using Sector = SectorOf<kMaxSectorRank>;

  /**
   * @brief The hash of a pair of sectors, the key under which the fusion tables are held.
   */
  struct PairHash
  {
    size_t operator()(const std::pair<Sector, Sector> &key) const
    {
      uint64_t out = 0xcbf29ce484222325ULL;
      for (const Sector *side : {&key.first, &key.second})
      {
        const int64_t width = side->size();
        out = (out ^ static_cast<uint64_t>(width)) * 0x100000001b3ULL;
        for (int64_t at = 0; at < width; ++at)
        {
          out = (out ^ static_cast<uint64_t>((*side)[at])) * 0x100000001b3ULL;
        }
      }
      return static_cast<size_t>(out);
    }
  };

  /**
   * @brief One term of a fusion: the sector the pair fuses to, and how many distinct vertices
   * couple the pair into it.
   * @details The multiplicity belongs to the triple, not to the sector.  The SU(3) octet occurs
   * twice in $8 \otimes 8$ but once in $8 \otimes 10$, so no integer stored on the sector itself can
   * serve as its multiplicity.
   */
  struct Outcome
  {
    Sector sector;
    int multiplicity;
  };

  /**
   * @brief One row or column of the associator: the inner sector and the two vertices it joins.
   * @details A row of $F^{d}_{abc}$ is an $e$ from `outcomes(a, b)` together with the vertex index of
   * $a \otimes b \to e$ and the vertex index of $e \otimes c \to d$; a column is the same through an
   * $f$ from `outcomes(b, c)`.  The address list is the only thing that says which entry of the
   * matrix is which basis vector, so it belongs to the interface and not to one implementation.
   */
  struct FIndex
  {
    Sector sector;   ///< the sector the inner vertex couples to
    int64_t inner;   ///< vertex index of the inner fusion
    int64_t outer;   ///< vertex index of the outer fusion
  };

  /**
   * @brief The device a group materialises its symbols on when it is not told otherwise.
   * @return The CUDA device when the build can use one, and the CPU otherwise.
   */
  c10::Device default_device();

  /**
   * @brief A group as the engine uses it: the sectors, their fusion, the duality, and the
   * Clebsch-Gordan tensor of one vertex.
   * @details The Clebsch-Gordan tensor is the only symbol a group states.  Every basis the engine
   * stores a tensor in, every recoupling weight it applies and every dense readout it offers is
   * built from these vertices.  The associator is derived from them and never stated.
   *
   * The conventions of a vertex are the contract between a group and the engine:
   *
   * - $C^{c}_{ab}$ has the shape $(\dim a, \dim b, \dim c)$ and one copy per vertex of
   *   $a \otimes b \to c$; it is an isometry onto the sector it couples to,
   *   $\sum_{\alpha\beta}\|C^{c}_{ab}[\mu,\alpha,\beta]\|^{2} = d_c$ for every copy, and two copies
   *   are orthogonal.
   * - A tree over legs with root $r$ is the product of its vertex tensors, so its squared norm is
   *   $d_r$ and two different trees are orthogonal: the tree basis is orthonormal up to the
   *   dimension of its root.
   * - The associator is derived from the vertices, not stated by the group: it is the overlap of the
   *   two bracketings of three legs, divided by $d_d$, and it is unitary because each tree is an
   *   isometry into its root.
   */
  class Group
  {
  public:
    /**
     * @brief Attach a name and a device to the group.
     * @param name The name of the group, for error messages.
     * @param device The device the symbols and the cached tables are materialised on.
     */
    Group(std::string name, c10::Device device = default_device());
    virtual ~Group() = default;

    /**
     * @brief The sectors $a \otimes b$ fuses to, each listed once with its multiplicity.
     * @param a The first sector.
     * @param b The second sector.
     * @return The outcomes, in the order that fixes the block order of the associator and of the
     * vertices.
     * @details The order is part of the contract, not an implementation detail: two groups that
     * return the same set in a different order describe different bases, and their symbols differ by
     * a permutation.
     *
     * The table of a pair is computed on the first request and then held, so a lookup allocates
     * nothing and the reference stays valid until `clear_cache`.  The cache is an optimisation only:
     * every answer is the one the concrete group computes.
     */
    const std::vector<Outcome> &outcomes(const Sector &a, const Sector &b) const;

    /**
     * @brief Drop the fusion tables, the vertices and the associators this object holds.
     * @details A reference `outcomes` returned before the call must not be used after it.
     */
    virtual void clear_cache() const;

    /**
     * @brief Whether $a \otimes b$ contains $c$ at all.
     * @param a The first sector.
     * @param b The second sector.
     * @param c The candidate outcome.
     * @return True when the multiplicity of $c$ is positive.
     */
    bool can_fuse_to(const Sector &a, const Sector &b, const Sector &c) const;

    /**
     * @brief The multiplicity $N^c_{ab}$, the number of distinct vertices coupling $a \otimes b$ to
     * $c$.
     * @param a The first sector.
     * @param b The second sector.
     * @param c The outcome sector.
     * @return The multiplicity, and zero when the pair does not fuse to $c$.
     */
    int64_t n_symbol(const Sector &a, const Sector &b, const Sector &c) const;

    /**
     * @brief The Clebsch-Gordan tensor $C^{c}_{ab}$ of one copy, memoised.
     * @param a The sector of the first leg.
     * @param b The sector of the second leg.
     * @param c The coupled sector, one outcome of `outcomes(a, b)`.
     * @param copy The copy index in $[0, N^c_{ab})$.
     * @return A tensor of shape (dim a, dim b, dim c), one entry per component of the three legs.
     * @details It is the embedding of one copy into the tensor product, normalised as the class
     * comment states.  The tensor of one sector triple is computed once per object and then held,
     * because every symbol the engine reads from a group is a contraction of these vertices.  It is
     * built and kept on the host, like the symbols derived from it.
     */
    at::Tensor clebsch_gordan(const Sector &a, const Sector &b, const Sector &c,
                              int64_t copy) const;

    /**
     * @brief The associator $F^{d}_{abc}$, the overlap of the two bracketings of three legs.
     * @param a The first sector, the leftmost of the left tree.
     * @param b The second sector.
     * @param c The third sector.
     * @param d The outer sector both trees fuse to.
     * @return A square matrix of side
     * $\sum_e N^e_{ab} N^d_{ec} = \sum_f N^f_{bc} N^d_{af} = \dim \operatorname{Hom}(a \otimes b
     * \otimes c, d)$, empty when $d$ is not an outcome.
     * @details The rows are the left tree and the columns the right tree, and the matrix is the
     * relation between them: a left tree is the combination
     * $\text{left}_r = \sum_c F^{d}_{abc}[r, c] \, \text{right}_c$.  Both bases are orthonormal up to
     * the root dimension, so the matrix is unitary.
     *
     * A row is addressed by three indices: the inner sector $e$ of $a \otimes b$, taken in the order
     * `outcomes(a, b)` returns it; then the vertex $a \otimes b \to e$ in $[0, N^e_{ab})$; then the
     * vertex $e \otimes c \to d$ in $[0, N^d_{ec})$.  A column is addressed the same way through $f$
     * from `outcomes(b, c)`.
     *
     * The matrix is derived from the vertices, never stated by a group: it is the overlap of the two
     * bracketings divided by $d_d$, so a group cannot state a symbol that disagrees with its own
     * Clebsch-Gordan tensors.  It lives on the host: the recoupling weights read it entry by entry,
     * so a device copy would only be copied back.
     */
    at::Tensor associator(const Sector &a, const Sector &b, const Sector &c, const Sector &d) const;

    /**
     * @brief The rows of $F^{d}_{abc}$: the left tree $((a \otimes b) \otimes c) \to d$.
     * @param a The first sector of the left tree.
     * @param b The second sector.
     * @param c The third sector.
     * @param d The outer sector both trees fuse to.
     * @return One entry per row, in the order the matrix lists them.
     * @details Not virtual: the order follows from `outcomes` alone, so it is written once here and
     * every vertex reads it.  An inner sector that cannot reach $d$ contributes no rows.
     */
    std::vector<FIndex> f_rows(const Sector &a, const Sector &b, const Sector &c, const Sector &d) const;

    /**
     * @brief The columns of $F^{d}_{abc}$: the right tree $(a \otimes (b \otimes c)) \to d$.
     * @param a The first sector of the left tree.
     * @param b The second sector.
     * @param c The third sector.
     * @param d The outer sector both trees fuse to.
     * @return One entry per column, in the order the matrix lists them.
     */
    std::vector<FIndex> f_columns(const Sector &a, const Sector &b, const Sector &c, const Sector &d) const;

    /**
     * @brief The dual sector $\bar a$.
     * @param a The sector.
     * @return The sector that fuses with $a$ to the trivial one.
     * @details An involution, $\overline{\bar a} = a$, preserving the dimension, $d_{\bar a} = d_a$.
     * A leg carrying $\bar a$ is the bra of the leg carrying $a$: the same space with the arrow
     * reversed.
     */
    virtual Sector dual(Sector a) const = 0;

    /**
     * @brief The trivial sector, the unit of the fusion.
     * @return The sector $1$ with $1 \otimes a = a \otimes 1 = a$ and $d_1 = 1$.
     */
    virtual Sector trivial() const = 0;

    /**
     * @brief The quantum dimension $d_a$, the dimension of the sector's representation space.
     * @param a The sector.
     * @return A real, positive, multiplicative dimension: $d_a d_b = \sum_c N^c_{ab} d_c$ and
     * $d_{\bar a} = d_a$, with $d_1 = 1$.
     * @details For a group of representations it is the dimension of the space the sector stands for,
     * an integer, and the number of components the Clebsch-Gordan tensor of a vertex carries per leg.
     *
     * The engine never turns a dimension into a block size.  A block is sized by the multiplicities
     * of the trees alone, because the tree basis already carries the components; a dense array that a
     * dimension would size does not exist anywhere in the engine.
     */
    virtual double q_dim(Sector a) const = 0;

    /**
     * @brief The Frobenius-Schur indicator $\nu_a$ of a sector.
     * @param a The sector.
     * @return $+1$ or $-1$, with $\nu_1 = +1$ and $\nu_{\bar a} = \nu_a$.
     * @details The invariant form of a simple sector is the map from $a \otimes \bar a$ to the
     * trivial sector, and on the space of $a$ it is symmetric ($\nu_a = +1$, real type) or
     * antisymmetric ($\nu_a = -1$, quaternionic type).  It is the phase a leg picks up when it is
     * turned around: a sector whose pair carries the sign, like the spin-$1/2$ of SU(2) or the odd
     * sector of the fermion parity, has $\nu_a = -1$.
     */
    virtual double frobenius_schur_sign(const Sector &a) const = 0;

    /**
     * @brief The scalar type of the matrices the group returns.
     * @return A real type when every symbol is real in the basis the group chose, and a complex one
     * otherwise.
     */
    virtual c10::ScalarType dtype() const = 0;

    /**
     * @brief The device the cached tables of the group live on.
     * @return The device the fusion tables and the mutable caches allocate on.
     * @details The symbols (`clebsch_gordan`, `associator`) are built and held on the host, because
     * the recoupling weights read them entry by entry; the device names only where the tables that a
     * contraction touches are materialised.  It is object state here because those tables are
     * cached, and every concrete group inherits it from its constructor.
     */
    virtual c10::Device device() const;

    /**
     * @brief The name the group was constructed with.
     * @return The name, for error messages.
     */
    const std::string &name() const;

  protected:
    /**
     * @brief The outcomes of $a \otimes b$, computed when the pair is first asked for.
     * @param a The first sector.
     * @param b The second sector.
     * @return The outcomes in the order that fixes the block order of the vertices.
     * @details The one method a concrete group implements for its fusion; `outcomes` wraps it with
     * the cache.
     */
    virtual std::vector<Outcome> compute_outcomes(const Sector &a, const Sector &b) const = 0;

    /**
     * @brief Compute the Clebsch-Gordan tensor $C^{c}_{ab}$ of one copy.
     * @param a The sector of the first leg.
     * @param b The sector of the second leg.
     * @param c The coupled sector, one outcome of `outcomes(a, b)`.
     * @param copy The copy index in $[0, N^c_{ab})$.
     * @return A tensor of shape (dim a, dim b, dim c).
     * @details The one symbol a concrete group states; `clebsch_gordan` wraps it with the cache, so
     * every reader of a vertex goes through the same table.
     */
    virtual at::Tensor compute_clebsch_gordan(const Sector &a, const Sector &b, const Sector &c,
                                              int64_t copy) const = 0;

  private:
    std::string name_;
    c10::Device device_;
    // One fusion table per pair, keyed by the sectors themselves so that a lookup copies nothing.
    mutable std::unordered_map<std::pair<Sector, Sector>, std::vector<Outcome>, PairHash> outcomes_cache_;
    // One vertex per (a, b, c, copy); every symbol is a host tensor, so no device is in the key.
    mutable std::map<std::tuple<Sector, Sector, Sector, int64_t>, at::Tensor> cg_cache_;
    // One associator per sector quadruple, derived from the vertices.
    mutable std::map<std::tuple<Sector, Sector, Sector, Sector>, at::Tensor> f_cache_;
  };

} // namespace sym
