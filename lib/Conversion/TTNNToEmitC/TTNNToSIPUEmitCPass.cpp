// SPDX-FileCopyrightText: (c) 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Conversion/TTNNToEmitC/TTNNToEmitC.h"

#include "ttmlir/Conversion/TTNNToEmitC/EmitCConversion.h"
#include "ttmlir/Dialect/TTCore/IR/TTCore.h"
#include "ttmlir/Dialect/TTCore/Transforms/Passes.h"
#include "ttmlir/Dialect/TTNN/IR/TTNN.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOpsAttrs.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOpsTypes.h"

#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace mlir::tt;

namespace mlir::tt::ttnn {

#define GEN_PASS_DEF_CONVERTTTNNTOSIPUEMITC
#include "ttmlir/Conversion/Passes.h.inc"

} // namespace mlir::tt::ttnn

namespace {

struct ConvertTTNNToEmitCSIPUPass
    : public mlir::tt::ttnn::impl::ConvertTTNNToSIPUEmitCBase<
          ConvertTTNNToEmitCSIPUPass> {
  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    // Only run conversion on top-level moduleOp.
    if (module->getParentOp() != nullptr) {
      return;
    }
    module->removeAttr("#system_desc");
    module->removeAttr("ttnn_layout");
    module->removeAttr("ttnn_layout1");
    module->removeAttr("ttnn_layout2");
    module->removeAttr("ttnn_layout3");

    module.walk([&](Operation *op) {
      // check attributes
      for (auto &namedAttr : op->getAttrs()) {
        std::string s;
        llvm::raw_string_ostream os(s);
        os.flush();
        if (s.find("ttnn") != std::string::npos ||
            s.find("ttcore") != std::string::npos ||
            s.find("dram") != std::string::npos) {
          op->emitRemark() << "Attr referencing tt*: " << namedAttr.getName().str()
                           << " => " << s;
        }
      }
    });

    mlir::ConversionTarget target(getContext());

    // Add header imports to front of module
    //
    {
      OpBuilder builder(module);

      if (module.getBodyRegion().empty()) {
        // Parent module is empty, nothing to do here
        //
        signalPassFailure();
      }

      // Set insertion point to start of first module child
      //
      builder.setInsertionPointToStart(module.getBody(0));

      // Include headers
      //
      builder.create<emitc::IncludeOp>(module.getLoc(), "ggml.h",
                                       /*isStandard=*/false);
      builder.create<emitc::IncludeOp>(module.getLoc(), "ggml-cpu.h",
                                       /*isStandard=*/false);
      builder.create<emitc::IncludeOp>(module.getLoc(), "cgraph-export.h",
                                       /*isStandard=*/false);
    }
  }
};

} // namespace

namespace mlir::tt {

std::unique_ptr<OperationPass<ModuleOp>> createConvertTTNNToSIPUEmitCPass() {
  return std::make_unique<ConvertTTNNToEmitCSIPUPass>();
}

} // namespace mlir::tt
