#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "llvm/Config/llvm-config.h"

using namespace mlir;

namespace {

struct MulToShiftWalkPass
    : public PassWrapper<MulToShiftWalkPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MulToShiftWalkPass)

  StringRef getArgument() const final { return "toy-mul-to-shift-walk"; }
  StringRef getDescription() const final { return "Rewrite integer multiplies by powers of two with a walk"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    getOperation()->walk([&](arith::MulIOp op) {
      APInt c;
      if (!isa<IntegerType>(op.getType()) ||
          !matchPattern(op.getRhs(), m_ConstantInt(&c)) || !c.isPowerOf2())
        return;
      rewriter.setInsertionPoint(op);
      Value k = arith::ConstantOp::create(
          rewriter, op.getLoc(), op.getType(),
          rewriter.getIntegerAttr(op.getType(), c.logBase2()));
      rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, op.getLhs(), k);
    });
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "MulToShiftWalk", LLVM_VERSION_STRING,
          []() { PassRegistration<MulToShiftWalkPass>(); }};
}
