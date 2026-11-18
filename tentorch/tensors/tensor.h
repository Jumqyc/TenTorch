// The block-sparse tensors of the engine: a map between two graded spaces, one dense matrix per
// pair of roots, and the layout that numbers the rows and columns of a block.
#pragma once

#include <ATen/ATen.h>

#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../symmetry/cat/cat.h"
#include "../symmetry/tree/tree.h"
#include "layout.h"

namespace sym
{

  /**
   * @brief A tensor: a map between two graded spaces.
   * @details The map is held as one dense matrix per pair of roots, keyed
   * $(r, s)$: the rows are the trees of the codomain that couple to $r$, the columns the trees of
   * the domain that couple to $s$, and an entry is the coefficient of that pair of basis vectors.
   *
   * The tree basis is orthonormal up to the dimension of its root, $\|\text{tree}\|^2 = d_r$, so
   * the coefficient is the whole entry: a contraction of two tensors is the matrix product of their
   * blocks and needs no weight.  Closing a pair of legs sums the copies the two trees share.  A
   * tree of a single leg carries no vertex of its own, so the trace of the identity on a leg is one
   * rather than the dimension of that leg: a closed diagram is the reduced sum of its coefficients,
   * one factor of a closed loop's quantum dimension away from the component array of the same
   * tensor.
   * Every block of every key is allocated, so a key the legs allow always names a matrix.
   *
   * A tensor is data.  It holds the category, the legs of the two sides, its total charge and its
   * blocks, and nothing else: the layout of a block is a function of the legs and the roots, so
   * storing it would be a second copy of the same information.  In particular it does not record
   * which legs were braided to bring the entries where they are: a braid that leaves every leg on
   * its side changes no layout, and its effect is in the entries alone.
   *
   * A reading is the pair of ordered legs, the codomain first.  The boundary holds the same legs in
   * a cycle, the codomain in its order and the domain after it reversed, so a reading is a place on
   * that cycle to open it and a place to cut it.  Turning the cut alone is `recut`; moving the
   * opening alone is `rotate`; every other reading moves one leg past another, and that is
   * `permute`, which turns the legs that pass each other and multiplies their trees by $R$.
   */
  class Tensor
  {
  public:
    /**
     * @brief A tensor whose blocks are all zero.
     * @param cat The category.
     * @param codomain The legs of the codomain, in order.
     * @param domain The legs of the domain, in order.
     * @param qtotal The charge the tensor as a whole carries.
     * @param dtype The scalar type, the category's own when omitted.
     * @param device The device, the category's own when omitted.
     * @throws std::invalid_argument When a leg is over a different category.
     * @throws std::invalid_argument When the category is null.
     */
    Tensor(std::shared_ptr<const FusionCategory> cat,
           std::vector<Leg> codomain,
           std::vector<Leg> domain,
           Sector qtotal,
           std::optional<c10::ScalarType> dtype = std::nullopt,
           std::optional<c10::Device> device = std::nullopt);

    const std::shared_ptr<const FusionCategory> &cat() const { return cat_; }
    const std::vector<Leg> &codomain() const { return codomain_; }
    const std::vector<Leg> &domain() const { return domain_; }
    const Sector &qtotal() const { return qtotal_; }
    const std::map<BlockKey, at::Tensor> &blocks() const { return blocks_; }

    // Legs of both sides, codomain first.
    std::vector<Leg> legs() const;
    // Number of legs of both sides.
    int64_t nlegs() const { return static_cast<int64_t>(codomain_.size() + domain_.size()); }

    /**
     * @brief The block of one pair of roots and one copy of its closing vertex.
     * @param codomain_root The sector the codomain side couples to.
     * @param domain_root The sector the domain side couples to.
     * @param copy Which invariant of the pair the block carries, in $[0, N^{q}_{r\bar s})$; the
     * first one when omitted.
     * @return The matrix of that pair.
     * @throws std::out_of_range When the legs do not allow that pair.
     */
    const at::Tensor &block(const Sector &codomain_root, const Sector &domain_root, int64_t copy = 0) const;
    at::Tensor &block(const Sector &codomain_root, const Sector &domain_root, int64_t copy = 0);

    /**
     * @brief The layout of one codomain root.
     * @param codomain_root The sector the codomain couples to.
     * @return The trees of that root and where each one starts; the layout is read from the cache
     * that holds the sides of every tensor of this shape.
     */
    const SideLayout &rows_of(const Sector &codomain_root) const;

    /**
     * @brief The layout of one domain root.
     * @param domain_root The sector the domain couples to.
     * @return The trees of that root and where each one starts; the layout is read from the cache
     * that holds the sides of every tensor of this shape.
     */
    const SideLayout &columns_of(const Sector &domain_root) const;

    // The block keys, in the order the constructor allocates them.
    std::vector<BlockKey> keys() const;

    /**
     * @brief The same tensor with `above` on the codomain and `below` on the domain, turning the cut
     * only.
     * @param above The legs to read as codomain, in the order they are to appear; a leg is numbered
     * over the codomain legs followed by the domain legs, as `legs()` numbers them.
     * @param below The legs to read as domain, in the order they are to appear.  The two lists name
     * every leg exactly once.
     * @return The entries in the basis of that reading.
     * @throws std::invalid_argument When a number is out of range, is named twice, is left out, or
     * the reading has to move one leg past another.
     * @details A reading the boundary does not already hold in that order is reached by taking legs
     * off one end of the cycle and putting them back on the other, one $F$ recoupling per turn, and
     * the entries stay in the basis they are written in.  A leg stores the space it indexes and not
     * the side it sits on, so a leg that changes side keeps its space and the total charge stays as
     * it was.  Every fold is applied to every tree it leaves free, so the whole chain costs one pass
     * per step and one output tensor, whose buffers are reused from one step to the next.
     */
    Tensor recut(const std::vector<int64_t> &above, const std::vector<int64_t> &below) const;

    /**
     * @brief The same tensor with `above` on the codomain and `below` on the domain, turning the legs
     * that have to pass each other.
     * @param above The legs to read as codomain, in the order they are to appear.
     * @param below The legs to read as domain, in the order they are to appear.
     * @return The entries in the basis of that reading.
     * @throws std::invalid_argument When a number is out of range, is named twice, or is left out.
     * @details A reading the cut can turn to is `recut`, and a reading that only moves the opening
     * of the boundary is `rotate`; neither braids.  Any other reading is reached against one
     * reference reading, the codomain holding every leg in ascending order: the crossings that took
     * the reference here are undone first and the crossings that take the reference to the wanted
     * reading are applied after, so a reading reached in two moves is the same tensor as the same
     * reading reached in one, and no path a caller takes can change the answer.  Each crossing
     * multiplies the trees it leaves free by $R$, and this is the only place the engine braids a
     * tensor.
     */
    Tensor permute(const std::vector<int64_t> &above, const std::vector<int64_t> &below) const;

    /**
     * @brief The same tensor with `above` on the codomain and `below` on the domain, without a braid.
     * @param above The legs to read as codomain, in the order they are to appear.
     * @param below The legs to read as domain, in the order they are to appear.
     * @return The entries in the basis of that reading.
     * @throws std::invalid_argument When a number is out of range, is named twice, or is left out.
     * @details This is the relocation a planar diagram allows: a leg that changes side is bent
     * through its duality, and two legs that trade places on one side are re-expressed in the
     * recoupled tree, one $F$ per exchange and no $R$.  It is not `permute`: a reading past another
     * leg would cross two strands there, which is an exchange, and here nothing crosses.  A tensor
     * read one way and then back is the tensor it started as, on every category, braided or not.
     */
    Tensor transpose(const std::vector<int64_t> &above, const std::vector<int64_t> &below) const;

    /**
     * @brief The same tensor read from another leg of its boundary, the cut left where it is.
     * @param steps How many places the reading moves its first leg along the boundary; a negative
     * number reads the cycle the other way.
     * @return The same entries in the basis of that reading.
     * @details A boundary is a cycle, so the leg a reading starts from is a choice of where to open
     * it and not a property of the tensor.  This opens the cycle `steps` places further and keeps
     * the width of the cut, which is one reading among the others and is reached through `permute`.
     */
    Tensor rotate(int64_t steps) const;

    /**
     * @brief The same tensor with `above` on the codomain and every other leg on the domain.
     * @param above The legs to read as codomain, in the order they are to appear.
     * @return The same entries read with that reading, the legs of the domain in the order the cuts
     * leave them in: the legs the domain already held, then the legs `above` leaves out in the
     * reverse of their own order.
     * @throws std::invalid_argument When a number is out of range, is named twice, is left out, or
     * the reading has to move one leg past another.
     */
    Tensor recut(const std::vector<int64_t> &above) const;

    /**
     * @brief The conjugate of the tensor, read as the bra.
     * @return The tensor whose blocks are conjugated, whose codomain holds the legs the domain held
     * and the other way round, and whose total charge is the dual charge.
     * @details A leg stores the charge of the space it indexes and not the side it sits on, so
     * moving a leg to the other side is what conjugates the space: the same leg object then meets
     * itself in a contraction, which is how $\langle A | B\rangle$ pairs the indices without a
     * duality matrix.  The block key words swap along with the roots, so the block over $(r, s)$
     * becomes the block over $(s, r)$, and $N^{\bar q}_{s \bar r} = N^{q}_{r \bar s}$ copies the
     * other way.  Both sides lay their rows out through the same tree order, so the block transposes
     * as it conjugates.
     */
    Tensor conj() const;

    /**
     * @brief Copies this tensor with storage of its own.
     * @return A tensor with the same legs and charge whose blocks share no memory with this one.
     * @details The copy constructor shares the block tensors, which is what a read-only view
     * wants; an in-place update needs this instead.
     */
    Tensor clone() const;

    /**
     * @brief Adds `other` into this tensor, block by block.
     * @param other The tensor to add, with the same legs and the same charge.
     * @return This tensor.
     * @throws std::invalid_argument When `other` is over another category, or does not carry the
     * same legs and the same charge.
     * @details The tree basis of a side is fixed by the legs and the root, so two tensors with the
     * same legs hold their coefficients over one basis and a sum is a sum of coefficients.
     */
    Tensor &operator+=(const Tensor &other);

    /**
     * @brief Subtracts `other` from this tensor, block by block.
     * @param other The tensor to subtract, with the same legs and the same charge.
     * @return This tensor.
     * @throws std::invalid_argument When `other` is over another category, or does not carry the
     * same legs and the same charge.
     */
    Tensor &operator-=(const Tensor &other);

    /**
     * @brief Scales every entry of this tensor.
     * @param scalar The factor.
     * @return This tensor.
     * @details A tensor that carries a charge is a vector in a space of several sectors at once,
     * so a factor applies to every block: it is not a physical symmetry operation.
     */
    Tensor &operator*=(double scalar);

    /**
     * @brief Scales every entry of this tensor by a complex factor.
     * @param scalar The factor.
     * @return This tensor.
     * @throws std::invalid_argument When a block holds real entries and the factor is not real.
     */
    Tensor &operator*=(std::complex<double> scalar);

    /**
     * @brief Divides every entry of this tensor.
     * @param scalar The divisor.
     * @return This tensor.
     * @throws std::invalid_argument When `scalar` is zero.
     */
    Tensor &operator/=(double scalar);

    at::ScalarType dtype() const { return dtype_; }
    c10::Device device() const { return device_; }

  private:
    std::shared_ptr<const FusionCategory> cat_;
    std::vector<Leg> codomain_;
    std::vector<Leg> domain_;
    Sector qtotal_;
    at::ScalarType dtype_ = at::kComplexDouble;
    c10::Device device_ = c10::Device(c10::DeviceType::CPU);
    std::map<BlockKey, at::Tensor> blocks_;
  };

  /**
   * @brief The positions in `legs()` of every leg of the codomain, in order.
   * @param tensor The tensor.
   * @return `0, 1, ..., codomain().size() - 1`.
   */
  std::vector<int64_t> codomain_legs(const Tensor &tensor);

  /**
   * @brief The positions in `legs()` of every leg of the domain, in order.
   * @param tensor The tensor.
   * @return `codomain().size(), ..., nlegs() - 1`.
   */
  std::vector<int64_t> domain_legs(const Tensor &tensor);

} // namespace sym
