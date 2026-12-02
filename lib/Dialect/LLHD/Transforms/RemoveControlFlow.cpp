//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/LLHD/LLHDPasses.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Support/Debug.h"
#include <functional>

#define DEBUG_TYPE "llhd-remove-control-flow"

namespace circt {
namespace llhd {
#define GEN_PASS_DEF_REMOVECONTROLFLOWPASS
#include "circt/Dialect/LLHD/LLHDPasses.h.inc"
} // namespace llhd
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace llhd;

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

namespace {
/// A helper struct that tracks a boolean condition as either a constant false,
/// constant true, or an SSA value.
struct Condition {
  Condition() {}
  Condition(Value value) : pair(value, 0) {
    if (value) {
      if (matchPattern(value, m_One()))
        *this = Condition(true);
      if (matchPattern(value, m_Zero()))
        *this = Condition(false);
    }
  }
  Condition(bool konst) : pair(nullptr, konst ? 1 : 2) {}

  explicit operator bool() const {
    return pair.getPointer() != nullptr || pair.getInt() != 0;
  }

  bool isTrue() const { return !pair.getPointer() && pair.getInt() == 1; }
  bool isFalse() const { return !pair.getPointer() && pair.getInt() == 2; }
  Value getValue() const { return pair.getPointer(); }

  /// Turn this condition into an SSA value, creating an `hw.constant` if the
  /// condition is a constant.
  Value materialize(OpBuilder &builder, Location loc) const {
    if (isTrue())
      return hw::ConstantOp::create(builder, loc, APInt(1, 1));
    if (isFalse())
      return hw::ConstantOp::create(builder, loc, APInt(1, 0));
    return pair.getPointer();
  }

  Condition orWith(Condition other, OpBuilder &builder) const {
    if (isTrue() || other.isTrue())
      return true;
    if (isFalse())
      return other;
    if (other.isFalse())
      return *this;
    return builder.createOrFold<comb::OrOp>(getValue().getLoc(), getValue(),
                                            other.getValue());
  }

  Condition andWith(Condition other, OpBuilder &builder) const {
    if (isFalse() || other.isFalse())
      return false;
    if (isTrue())
      return other;
    if (other.isTrue())
      return *this;
    return builder.createOrFold<comb::AndOp>(getValue().getLoc(), getValue(),
                                             other.getValue());
  }

  Condition inverted(OpBuilder &builder) const {
    if (isTrue())
      return false;
    if (isFalse())
      return true;
    return comb::createOrFoldNot(builder, getValue().getLoc(), getValue());
  }

private:
  llvm::PointerIntPair<Value, 2> pair;
};
} // namespace

/// Compute the branch decisions that cause control to flow from the dominator
/// to the target block.
///
/// TODO: This eagerly aggregates all control flow decisions. It may be more
/// efficient to first determine which blocks lie in between dominator and
/// target, and then only check that we are not taking decisions that cause
/// control flow to *leave* that set of blocks.
static Condition getBranchDecisionsFromDominatorToTarget(
    OpBuilder &builder, Block *dominator, Block *target,
    SmallDenseMap<std::pair<Block *, Block *>, Condition> &decisions) {
  if (auto decision = decisions.lookup({dominator, target}))
    return decision;

  SmallPtrSet<Block *, 8> visitedBlocks;
  visitedBlocks.insert(dominator); // stop at the dominator
  if (auto &decision = decisions[{dominator, dominator}]; !decision)
    decision = Condition(true);

  // Traverse the blocks in inverse post order. This ensures that we are
  // visiting all of a block's predecessors before we visit the block itself.
  // This allows us to first compute the decision leading control flow to each
  // of the predecessors, such that the current block can then just combine the
  // predecessor decisions.
  for (auto *block : llvm::inverse_post_order_ext(target, visitedBlocks)) {
    auto merged = Condition(false);
    for (auto *pred : block->getPredecessors()) {
      auto predDecision = decisions.lookup({dominator, pred});
      assert(predDecision);
      if (pred->getTerminator()->getNumSuccessors() != 1) {
        auto condBr = cast<cf::CondBranchOp>(pred->getTerminator());
        if (condBr.getTrueDest() == condBr.getFalseDest()) {
          merged = merged.orWith(predDecision, builder);
        } else {
          auto cond = Condition(condBr.getCondition());
          if (condBr.getFalseDest() == block)
            cond = cond.inverted(builder);
          merged = merged.orWith(cond.andWith(predDecision, builder), builder);
        }
      } else {
        merged = merged.orWith(predDecision, builder);
      }
    }
    assert(merged);
    decisions.insert({{dominator, block}, merged});
  }

  return decisions.lookup({dominator, target});
}

//===----------------------------------------------------------------------===//
// Control Flow Removal
//===----------------------------------------------------------------------===//

namespace {
/// The main helper struct implementing control flow removal for a region.
struct CFRemover {
  CFRemover(Region &region) : region(region) {}
  void run();

  /// The region within which we are removing control flow.
  Region &region;
  /// The blocks in the region, sorted such that a block's predecessors appear
  /// in the list before the block itself.
  SmallVector<Block *> sortedBlocks;
  /// The dominance information for the region.
  DominanceInfo domInfo;
  /// The post-dominance information for the region (used to prove a value is
  /// invariant across a dominated sub-region when merging block arguments).
  PostDominanceInfo postDomInfo;
};
} // namespace

void CFRemover::run() {
  LLVM_DEBUG(llvm::dbgs() << "Removing control flow in " << region.getLoc()
                          << "\n");

  // Establish a topological order of the blocks in the region. Give up if we
  // detect a control flow cycle. Also take note of all YieldOps, such that we
  // can combine them into a single yield block later.
  SmallVector<YieldOp, 2> yieldOps;
  SmallVector<WaitOp, 2> waitOps;
  SmallPtrSet<Block *, 8> visitedBlocks, ipoSet;
  for (auto &block : region) {
    for (auto *ipoBlock : llvm::inverse_post_order_ext(&block, ipoSet)) {
      if (!llvm::all_of(ipoBlock->getPredecessors(), [&](auto *pred) {
            return visitedBlocks.contains(pred) || ipoBlock->getTerminator()->hasTrait<OpTrait::IsTerminator>() && isa<WaitOp>(ipoBlock->getTerminator());
          })) {
        // Wait block can have backedges from predecessors (the loop)
        if (!isa<WaitOp>(ipoBlock->getTerminator())) {
          LLVM_DEBUG(llvm::dbgs() << "- Loop detected, giving up\n");
          return;
        }
      }
      visitedBlocks.insert(ipoBlock);
      sortedBlocks.push_back(ipoBlock);
    }

    // Give up if there are any side-effecting ops in the region.
    for (auto &op : block) {
      if (!isMemoryEffectFree(&op)) {
        LLVM_DEBUG(llvm::dbgs() << "- Has side effects, giving up\n");
        return;
      }
    }

    // Check that we know what to do with all terminators.
    if (!isa<YieldOp, WaitOp, cf::BranchOp, cf::CondBranchOp>(block.getTerminator())) {
      LLVM_DEBUG(llvm::dbgs()
                 << "- Has unsupported terminator "
                 << block.getTerminator()->getName() << ", giving up\n");
      return;
    }

    // Keep track of yield ops.
    if (auto yieldOp = dyn_cast<YieldOp>(block.getTerminator()))
      yieldOps.push_back(yieldOp);
    else if (auto waitOp = dyn_cast<WaitOp>(block.getTerminator()))
      waitOps.push_back(waitOp);
  }

  // If there are multiple yield ops, factor them out into a single yield block.
  auto yieldOp = yieldOps[0];
  if (yieldOps.size() > 1) {
    LLVM_DEBUG(llvm::dbgs() << "- Creating single yield block\n");
    OpBuilder builder(region.getContext());
    SmallVector<Location> locs(yieldOps[0].getNumOperands(), region.getLoc());
    auto *yieldBlock = builder.createBlock(&region, region.end(),
                                           yieldOps[0].getOperandTypes(), locs);
    sortedBlocks.push_back(yieldBlock);
    yieldOp =
        YieldOp::create(builder, region.getLoc(), yieldBlock->getArguments());
    for (auto yieldOp : yieldOps) {
      builder.setInsertionPoint(yieldOp);
      cf::BranchOp::create(builder, yieldOp.getLoc(), yieldBlock,
                           yieldOp.getOperands());
      yieldOp.erase();
    }
  }

  // Compute the dominance info for this region.
  domInfo = DominanceInfo(region.getParentOp());

  // Move operations into the entry block, replacing block arguments with
  // multiplexers as we go. The block order guarantees that we visit a block's
  // predecessors before we visit the block itself.
  SmallDenseMap<std::pair<Block *, Block *>, Condition> decisionCache;
  auto *entryBlock = sortedBlocks.front();
  for (auto *block : sortedBlocks) {
    if (!domInfo.isReachableFromEntry(block))
      continue;
    LLVM_DEBUG({
      llvm::dbgs() << "- Merging block ";
      block->printAsOperand(llvm::dbgs());
      llvm::dbgs() << "\n";
    });

    // Find the nearest common dominator block of all predecessors. Any block
    // arguments reaching the current block will only depend on control flow
    // decisions between this dominator block and the current block.
    auto *domBlock = block;
    for (auto *pred : block->getPredecessors())
      if (domInfo.isReachableFromEntry(pred))
        domBlock = domInfo.findNearestCommonDominator(domBlock, pred);
    LLVM_DEBUG({
      llvm::dbgs() << "  - Common dominator: ";
      domBlock->printAsOperand(llvm::dbgs());
      llvm::dbgs() << "\n";
    });

    // Convert the block arguments into multiplexers.
    SmallVector<Block *, 4> reachablePreds;
    for (auto *pred : block->getPredecessors())
      if (domInfo.isReachableFromEntry(pred))
        reachablePreds.push_back(pred);

    llvm::stable_sort(reachablePreds, [&](Block *a, Block *b) {
      return a == domBlock && b != domBlock;
    });

    OpBuilder builder(entryBlock->getTerminator());

    // Collect one contribution per unique, reachable predecessor: the operand
    // vector it forwards into `block` and the boolean decision under which
    // control reaches `block` through it.
    struct PredContribution {
      Block *pred;
      SmallVector<Value> args;
      Condition decision;
    };
    SmallVector<PredContribution> contribs;
    SmallPtrSet<Block *, 4> seenPreds;
    for (auto *pred : reachablePreds) {
      // A block may be listed multiple times in the predecessors.
      if (!seenPreds.insert(pred).second)
        continue;
      // Only consider values coming from reachable predecessors.
      if (!domInfo.isReachableFromEntry(pred))
        continue;

      Condition predDecision = getBranchDecisionsFromDominatorToTarget(
          builder, domBlock, pred, decisionCache);
      if (auto condBrOp = dyn_cast<cf::CondBranchOp>(pred->getTerminator())) {
        if (condBrOp.getTrueDest() == condBrOp.getFalseDest()) {
          // Both destinations lead to `block`: collapse the operand pair with a
          // mux on the branch condition; the edge decision is just predDecision.
          SmallVector<Value> merged;
          merged.reserve(block->getNumArguments());
          for (auto [trueArg, falseArg] :
               llvm::zip(condBrOp.getTrueDestOperands(),
                         condBrOp.getFalseDestOperands()))
            merged.push_back(builder.createOrFold<comb::MuxOp>(
                trueArg.getLoc(), condBrOp.getCondition(), trueArg, falseArg));
          contribs.push_back({pred, std::move(merged), predDecision});
        } else if (condBrOp.getTrueDest() == block) {
          Condition cond(condBrOp.getCondition());
          contribs.push_back(
              {pred, SmallVector<Value>(condBrOp.getTrueDestOperands()),
               cond.andWith(predDecision, builder)});
        } else {
          Condition cond = Condition(condBrOp.getCondition()).inverted(builder);
          contribs.push_back(
              {pred, SmallVector<Value>(condBrOp.getFalseDestOperands()),
               cond.andWith(predDecision, builder)});
        }
      } else {
        auto brOp = cast<cf::BranchOp>(pred->getTerminator());
        contribs.push_back(
            {pred, SmallVector<Value>(brOp.getDestOperands()), predDecision});
      }
    }

    // The set of predecessors that actually contribute, for the validity check.
    SmallPtrSet<Block *, 4> contribPreds;
    for (auto &c : contribs)
      contribPreds.insert(c.pred);

    // Reach condition for a group of predecessors that all forward the same
    // value. Predecessors that forward the SAME value are merged with a single
    // select taken from the reach of the nearest common dominator of the group
    // whenever that is provably equivalent: the join must post-dominate the NCD
    // (every path out of the NCD reaches the join) and every join-predecessor
    // reachable from the NCD must be in the group (so reach(NCD) == OR(member
    // decisions)). This collapses control-flow decisions an invariant value does
    // not actually depend on -- e.g. a struct field assigned a constant at a
    // state's entry that merely flows through the inner branches -- instead of
    // OR-ing the per-leaf path conditions (which a boolean simplifier generally
    // cannot refold), eliminating false combinational dependencies/loops.
    // A `site` is valid for a group if the join post-dominates it (every path out
    // of the site reaches the join) and every join-predecessor reachable from it
    // is in the group -- then reach(site) counts exactly this group's paths
    // through the site, with the inner (irrelevant) decisions dropped.
    auto isValidSite = [&](Block *site,
                           const SmallPtrSetImpl<Block *> &groupPreds) -> bool {
      if (!postDomInfo.postDominates(block, site))
        return false;
      SmallPtrSet<Block *, 16> visited;
      SmallVector<Block *> worklist{site};
      visited.insert(site);
      while (!worklist.empty()) {
        Block *b = worklist.pop_back_val();
        for (Block *succ : b->getSuccessors()) {
          if (succ == block) {
            if (contribPreds.contains(b) && !groupPreds.contains(b))
              return false;
            continue;
          }
          if (visited.insert(succ).second)
            worklist.push_back(succ);
        }
      }
      return true;
    };

    auto groupReach = [&](ArrayRef<PredContribution *> members) -> Condition {
      SmallPtrSet<Block *, 4> groupPreds;
      for (auto *m : members)
        groupPreds.insert(m->pred);
      // For each member, climb the dominator tree to the highest block that is
      // still a valid site. Distinct sites are the maximal sub-regions over which
      // the forwarded value is invariant (e.g. one per state that assigns the
      // same constant); the group's reach is the OR of their reaches, dropping
      // the inner control-flow decisions the value does not depend on. A member
      // whose own predecessor is not a valid site contributes its exact per-edge
      // decision instead (sound fallback, no optimization).
      SmallPtrSet<Block *, 4> sites;
      Condition c(false);
      for (auto *m : members) {
        Block *site = m->pred;
        if (!isValidSite(site, groupPreds)) {
          c = c.orWith(m->decision, builder);
          continue;
        }
        while (auto *node = domInfo.getNode(site)) {
          auto *idomNode = node->getIDom();
          if (!idomNode)
            break;
          Block *idom = idomNode->getBlock();
          if (idom == domBlock || !isValidSite(idom, groupPreds))
            break;
          site = idom;
        }
        sites.insert(site);
      }
      for (Block *site : sites)
        c = c.orWith(getBranchDecisionsFromDominatorToTarget(
                         builder, domBlock, site, decisionCache),
                     builder);
      return c;
    };

    // Merge a "column" of per-predecessor forwarded values (parallel to
    // `contribs`) into one value. STRUCT columns are split and merged field by
    // field, so a struct field that is invariant across a sub-region (e.g. a
    // fetch-request bit assigned a constant at a state's entry) collapses to its
    // dominating reach even when the surrounding struct as a whole differs --
    // whole-struct merging would otherwise make that field falsely depend on the
    // inner branches (and thus on fed-back inputs, creating false comb loops).
    // Struct field-splitting (piece 3) is correct on every regression fixture and
    // eliminates the icache areq_o.fetch_req false dependency, but currently
    // regresses the full cva6 boot (a correctness edge case the fixtures do not
    // cover -- see status_and_plan UPDATE 17/18). Keep it behind RCF_FIELDSPLIT
    // until that is root-caused; the value-grouping + multi-site reach below
    // (pieces 1-2) are on by default and safe.
    static const bool doFieldSplit = std::getenv("RCF_FIELDSPLIT") != nullptr;
    std::function<Value(ArrayRef<Value>)> mergeColumn =
        [&](ArrayRef<Value> vals) -> Value {
      if (auto structTy = dyn_cast<hw::StructType>(vals.front().getType());
          structTy && doFieldSplit) {
        SmallVector<Value> fields;
        for (auto element : structTy.getElements()) {
          SmallVector<Value> fieldVals;
          fieldVals.reserve(vals.size());
          for (Value v : vals)
            fieldVals.push_back(builder.createOrFold<hw::StructExtractOp>(
                v.getLoc(), v, element.name));
          fields.push_back(mergeColumn(fieldVals));
        }
        return builder.createOrFold<hw::StructCreateOp>(vals.front().getLoc(),
                                                        structTy, fields);
      }
      // Scalar (or aggregate we don't split): group predecessors by forwarded
      // value, then select each group with its grouped reach. The first group is
      // the default (innermost); the groups partition control flow so the
      // remaining (mutually exclusive) reach conditions are correct.
      SmallVector<Value> groupVals;
      SmallVector<SmallVector<PredContribution *>> groupMembers;
      for (unsigned i = 0; i < vals.size(); ++i) {
        auto *it = llvm::find(groupVals, vals[i]);
        if (it == groupVals.end()) {
          groupVals.push_back(vals[i]);
          groupMembers.push_back({&contribs[i]});
        } else {
          groupMembers[it - groupVals.begin()].push_back(&contribs[i]);
        }
      }
      // v80: the group carried on the most predecessor edges is the default
      // (no select of its own); only the other k-1 groups' reach conditions are
      // built, so the select never reads the decisions inside the default
      // group's paths (axi_atop_filter: r_ready read r_valid through them).
      unsigned dflt = 0;
      for (unsigned g = 1; g < groupVals.size(); ++g)
        if (groupMembers[g].size() > groupMembers[dflt].size())
          dflt = g;
      Value result = groupVals[dflt];
      for (unsigned g = 0; g < groupVals.size(); ++g) {
        if (g == dflt)
          continue;
        Condition reach = groupReach(groupMembers[g]);
        if (reach.isTrue())
          result = groupVals[g];
        else if (reach.isFalse())
          continue;
        else
          result = builder.createOrFold<comb::MuxOp>(
              groupVals[g].getLoc(),
              reach.materialize(builder, groupVals[g].getLoc()), groupVals[g],
              result);
      }
      return result;
    };

    SmallVector<Value> mergedArgs;
    unsigned numArgs = block->getNumArguments();
    if (!contribs.empty()) {
      for (unsigned argIdx = 0; argIdx < numArgs; ++argIdx) {
        SmallVector<Value> col;
        col.reserve(contribs.size());
        for (auto &c : contribs)
          col.push_back(c.args[argIdx]);
        mergedArgs.push_back(mergeColumn(col));
      }
    }

    for (auto [blockArg, mergedArg] :
         llvm::zip(block->getArguments(), mergedArgs))
      blockArg.replaceAllUsesWith(mergedArg);

    // Move all ops except for the terminator into the entry block.
    if (block != entryBlock)
      entryBlock->getOperations().splice(--entryBlock->end(),
                                         block->getOperations(), block->begin(),
                                         --block->end());
  }

  // Move the yield op into the entry block, replacing the original terminator.
  if (yieldOp != entryBlock->getTerminator()) {
    yieldOp->moveBefore(entryBlock->getTerminator());
    entryBlock->getTerminator()->erase();
  }

  // Remove all blocks except for the entry block. We first clear all operations
  // in the blocks such that the blocks have no more uses in branch ops. Then we
  // remove the blocks themselves in a second pass.
  for (auto *block : sortedBlocks)
    if (block != entryBlock)
      block->clear();
  for (auto *block : sortedBlocks)
    if (block != entryBlock)
      block->erase();

  return;
}

//===----------------------------------------------------------------------===//
// Pass Infrastructure
//===----------------------------------------------------------------------===//

namespace {
struct RemoveControlFlowPass
    : public llhd::impl::RemoveControlFlowPassBase<RemoveControlFlowPass> {
  void runOnOperation() override;
};
} // namespace

void RemoveControlFlowPass::runOnOperation() {
  for (auto op : getOperation().getOps<CombinationalOp>())
    CFRemover(op.getBody()).run();
  for (auto op : getOperation().getOps<ProcessOp>())
    CFRemover(op.getBody()).run();
}
