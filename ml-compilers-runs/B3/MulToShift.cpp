#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Config/llvm-config.h"

using namespace mlir;

namespace {

struct MulPow2ToShift : public OpRewritePattern<arith::MulIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MulIOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<IntegerType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "expected a scalar integer type");
    APInt c;
    if (!matchPattern(op.getRhs(), m_ConstantInt(&c)))
      return rewriter.notifyMatchFailure(op, "rhs is not a constant");
    if (!c.isPowerOf2())
      return rewriter.notifyMatchFailure(op, "rhs is not a power of two");
    Value k = arith::ConstantOp::create(
        rewriter, op.getLoc(), op.getType(),
        rewriter.getIntegerAttr(op.getType(), c.logBase2()));
    rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, op.getLhs(), k);
    return success();
  }
};

struct MulToShiftPass : public PassWrapper<MulToShiftPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MulToShiftPass)

  StringRef getArgument() const final { return "toy-mul-to-shift"; }
  StringRef getDescription() const final { return "Rewrite integer multiplies by powers of two with a pattern"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<MulPow2ToShift>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "MulToShift", LLVM_VERSION_STRING,
          []() { PassRegistration<MulToShiftPass>(); }};
}
