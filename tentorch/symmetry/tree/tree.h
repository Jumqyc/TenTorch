// The charge-adapted legs of the engine and the fusion trees over them: what a leg carries, which
// trees one side admits, and the pairs of trees that key a tensor block.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../cat/cat.h"

namespace sym
{

  /**
   * @brief Whether two groups are the same symmetry.
   * @param a One group.
   * @param b Another group.
   * @return True when both name the same object.
   * @details The engine runs in one interpreter and a group is a single object there, so identity is the address.  A leg stores the name of its group when it is pickled and not the group itself, so an unpickled leg points at that same object and stays fusible with the live one.
   */
  inline bool same_group(const Group &a, const Group &b) {return &a == &b;}

  /**
   * @brief One side of a tensor: the graded space $\bigoplus_c (V_c \otimes \mathbb{C}^{m_c})$, one
   * block per sector $c$ with multiplicity $m_c$.
   * @details The blocks are held sorted by sector, so two legs over the same space hold identical
   * storage and compare equal without a search.
   *
   * The sectors a leg stores are the charges of the space it indexes, so a leg reads the same whichever side of a tensor it sits on and two legs over one space are one value.  The arrow is not stored: a domain leg carries a bra index, so the charge it contributes to the fusion is the dual of what it stores, and that dual is taken where the total charge is compared.  A multiplicity counts copies of a sector, and `multiplets` counts the copies of the whole leg; a bond dimension is counted in multiplets, which is the quantity a truncation is expressed in.
   */
  class Leg
  {
  public:
    /**
     * @brief A leg from the sector of every block and its multiplicity.
     * @param cat The group the sectors belong to.
     * @param sectors The sector of every block, sorted here and required to be distinct.
     * @param multiplicities The multiplicity of every block, one per sector, each positive.
     * @throws std::invalid_argument When the two lists differ in length, a multiplicity is not
     * positive, a sector repeats, or the group gives a sector no components.
     */
    Leg(std::shared_ptr<const Group> cat,
        std::vector<Sector> sectors,
        std::vector<int64_t> multiplicities);

    /**
     * @brief One block in the trivial sector, carrying `multiplets` copies of it.
     * @param multiplets The number of copies, which is the number of components because the trivial
     * sector has one component.
     * @param cat The group.
     * @return The leg.
     */
    static Leg trivial(int64_t multiplets, std::shared_ptr<const Group> cat);

    /**
     * @brief A leg from `(sector, multiplicity)` entries, together with where each entry landed.
     * @param cat The group.
     * @param entries The blocks, in any order.
     * @return The leg, whose blocks are sorted by sector, and for entry `k` the block index that
     * entry ended up at.
     */
    static std::pair<Leg, std::vector<int64_t>> from_blocks(
        std::shared_ptr<const Group> cat,
        const std::vector<std::pair<Sector, int64_t>> &entries);

    const std::shared_ptr<const Group> &cat() const { return cat_; }
    const std::vector<Sector> &sectors() const { return sectors_; }
    const std::vector<int64_t> &multiplicities() const { return multiplicities_; }

    // Number of charge blocks on the leg.
    int64_t nblocks() const { return static_cast<int64_t>(sectors_.size()); }
    // Sector of one block.
    const Sector &sector(int64_t block) const { return sectors_.at(static_cast<size_t>(block)); }
    // Multiplicity of one block.
    int64_t multiplicity(int64_t block) const { return multiplicities_.at(static_cast<size_t>(block)); }
    // Copies of the whole leg, $\sum_c m_c$.
    int64_t multiplets() const;

    /**
     * @brief The same space with the arrow of every leg reversed.
     * @return The leg whose sectors are the duals of this one's.
     */
    Leg conj() const;

    bool operator==(const Leg &other) const;
    bool operator!=(const Leg &other) const { return !(*this == other); }

  private:
    std::shared_ptr<const Group> cat_;
    std::vector<Sector> sectors_;
    std::vector<int64_t> multiplicities_;
  };

  /**
   * @brief One left-nested fusion order of a side, $((l_0 l_1) l_2) \cdots$.
   * @details A side of $n$ legs has $n - 1$ vertices, one per fusion, and the last vertex produces
   * the coupled charge.  `inner[k]` is the outcome of vertex $k$, for $k < n - 2$, and
   * `copies[k]` is the vertex of that fusion the tree realises, in $[0, N^{c_k}_{c_{k-1} l_k})$.
   *
   * The sectors are the charges the legs contribute, so a tree never carries a direction flag and
   * `validate` reads the tree alone.  A tree holds no group: it is data, it copies and compares
   * without a virtual call, and the group is an argument of every function that reads it.
   *
   * The side with no legs is the unit.  Its tree has no sector, no coupling and no copy, and it
   * couples to the trivial charge: a tensor with one side empty has the blocks of its other side.
   */
  struct FusionTree
  {
    std::vector<Sector> sectors;
    std::vector<Sector> inner;
    std::vector<int64_t> copies;
    Sector coupled;

    // Number of legs on the side.
    int64_t size() const { return static_cast<int64_t>(sectors.size()); }

    /**
     * @brief The couplings $c_0, \ldots, c_{n-1}$, where $c_k$ couples legs $0$ to $k$.
     * @return $n$ entries: the first leg, then `inner`, then `coupled`.
     */
    std::vector<Sector> chain() const;

    bool operator==(const FusionTree &other) const;
    bool operator!=(const FusionTree &other) const { return !(*this == other); }
    bool operator<(const FusionTree &other) const;

  };

  /**
   * @brief Check a tree against a group.
   * @param group The group.
   * @param tree The tree.
   * @throws std::invalid_argument When the tree has the wrong number of couplings or copies, when a
   * vertex fuses to a charge the group does not allow, or when a copy index is out of range.
   * @details One check for the whole engine.  It is not a constructor: the engine builds trees in
   * inner loops and validates them where a mistake would be made.
   */
  void validate(const Group &group, const FusionTree &tree);

  /**
   * @brief The charges a side can couple to.
   * @param group The group.
   * @param legs The legs of the side, in order.
   * @return Every sector some tree over the side couples to, in the order the fusion outcomes of the
   * group produce them.  The side with no legs couples to the trivial charge only.
   */
  std::vector<Sector> reachable_charges(const Group &group, const std::vector<Leg> &legs);

  /**
   * @brief Every tree over a side that couples to one charge.
   * @param group The group.
   * @param legs The legs of the side, in order; every block of every leg is a choice.
   * @param coupled The charge the trees couple to.
   * @return The trees, in the order the blocks of the legs and the fusion outcomes are explored, so
   * that the order is a function of the group data alone.
   */
  std::vector<FusionTree> fusion_trees(const Group &group,
                                       const std::vector<Leg> &legs,
                                       const Sector &coupled);

  /**
   * @brief The tree with its last vertex removed, which is the tree of the side that loses a leg.
   * @param group The group, which decides what the remaining legs couple to.
   * @param tree The tree to trim; it has to have at least one leg.
   * @return The tree over one leg fewer whose root is the charge the remaining legs fuse to.
   * @details The last vertex is the one the leg hangs from, so the leg's sector, the copy it runs
   * over and the charge through it are the three entries that go, and the root of the result is the
   * charge the vertex before it carries: the trivial charge for a side that had one leg, the sector
   * of the first leg for one that had two, and the last inner charge otherwise.
   */
  FusionTree trimmed(const Group &group, const FusionTree &tree);

  // The sector as it is written in a message, `(0,)` for one component and `(0, 0)` for two.
  std::string render(const Sector &sector);
  std::string render_list(const std::vector<Sector> &sectors);
  std::string render_copies(const std::vector<int64_t> &values);

} // namespace sym
