//
// Created by Mariana Khachatryan on 9/21/26.
//

#ifndef DVCS_CONVOL_COEFF_FUNCTION_MODULE_TORCH_H
#define DVCS_CONVOL_COEFF_FUNCTION_MODULE_TORCH_H

#include <ElementaryUtils/logger/CustomException.h>
#include <ElementaryUtils/logger/LoggerManager.h>
#include <partons/modules/convol_coeff_function/DVCS/DVCSConvolCoeffFunctionModule.h>
#include <partons/Partons.h>
#include <torch/torch.h>

#include "NNFit/Theory/Modules/CFFs/ConvolCoeffFunctionModuleTorch.h"
#include "NNFit/Theory/Modules/PartonsModuleLifecycle.h"

namespace PARTONS {
class DVCSObservableKinematic;
} // namespace PARTONS

/**
 * @class DVCSConvolCoeffFunctionModuleTorch
 *
 * @brief Tensor twin of PARTONS::DVCSConvolCoeffFunctionModule: the CFF link
 * of the differentiable DVCS chain.
 *
 * Completes the mixin pattern the other two links already use. Each link of
 * the torch chain is a PARTONS class for identity/registration PLUS a torch
 * base for the tensor interface:
 *
 *   observable  PARTONS::DVCSAluMinus                + DVCSObservableTorch
 *   process     PARTONS::DVCSProcessBMJ12            + DVCSProcessModuleTorch
 *   CFF         PARTONS::DVCSConvolCoeffFunctionModule + this
 *
 * Until this class existed the CFF link had no torch base, so
 * DVCSProcessBMJ12Torch::setupKinematicsTorchBatch had to dynamic_cast to the
 * CONCRETE DVCSCFFNNTorch -- pinning the whole tensor chain to one CFF
 * implementation. Casting to this interface instead lets any tensor CFF source
 * drive the chain. (A plain scalar PARTONS CFF module needs no such
 * interface: the CFF service evaluates it per point, see
 * DVCSConvolCoeffFunctionServiceTorch::computeManyKinematicTorch.)
 *
 * Sits at the channel layer, under the generic ConvolCoeffFunctionModuleTorch<K> -- the same
 * shape as DVCSProcessModuleTorch under ProcessModuleTorch<K>, and as PARTONS'
 * own DVCSConvolCoeffFunctionModule under ConvolCoeffFunctionModule<K,R>. The
 * channel-specific part (which CFFs exist, and the signature that returns
 * them) lives here; the generic base is a marker, for the reasons its header
 * gives.
 *
 * The template argument is DVCSObservableKinematic, which only tags the
 * channel. The kinematics computeAllCFFsTensorBatch() receives are the CCF
 * quantities (xi, t, Q2, muF2, muR2): the process module converts and the CFF
 * source receives, exactly as in PARTONS. A source parameterized in xB (the
 * network) converts back itself.
 *
 * Inherits nothing from PARTONS (pure mixin, like DVCSProcessModuleTorch), so
 * reaching it from a DVCSConvolCoeffFunctionModule* is a cross-cast between
 * unrelated base subobjects -- dynamic_cast, never static_cast.
 *
 * Gradients are the implementation's business, not the interface's: the chain
 * downstream multiplies these tensors by no-grad kinematics and works either
 * way. A CFF source built on a torch network returns grad-carrying tensors; a
 * scalar model's values enter as constants and the observable simply comes
 * back detached.
 */
class DVCSConvolCoeffFunctionModuleTorch
        : public ConvolCoeffFunctionModuleTorch<PARTONS::DVCSObservableKinematic> {

public:

    virtual ~DVCSConvolCoeffFunctionModuleTorch() = default;

    /**
     * The four standard DVCS CFFs at N kinematic points, as [N] complex
     * (float64) tensors. Components the source does not provide are zero.
     */
    struct AllCFFsTensorBatch {
        torch::Tensor H;  ///< CFF H  ([N] complex double).
        torch::Tensor E;  ///< CFF E.
        torch::Tensor Ht; ///< CFF Ht (H-tilde).
        torch::Tensor Et; ///< CFF Et (E-tilde).
    };

    /**
     * All four CFFs for the whole batch in one evaluation.
     *
     * Takes the CONVOL-COEFF-FUNCTION kinematics, the same five quantities
     * PARTONS::DVCSConvolCoeffFunctionKinematic carries, because that is what
     * the scalar chain hands its CFF module: DVCSProcessModule::
     * computeConvolCoeffFunction runs the xi-converter and the scales module
     * and passes (xi, t, Q2, muF2, muR2) down. The process module converts;
     * the CFF module receives. Mirroring that here keeps the two chains
     * link-for-link and means an implementation wrapping a scalar model has
     * only to build the bean it is handed -- no xi-converter or scales module
     * of its own, and no beam energy it would otherwise have to be given
     * purely to feed them.
     *
     * A CFF source parameterized in xB (the network) converts back itself:
     * xB = 2*xi / (1 + xi), one tensor op.
     *
     * A template method, the tensor twin of
     * DVCSConvolCoeffFunctionModule::compute(): it runs the module's
     * initModule(), checks the kinematics, then calls the implementation's
     * computeAllCFFsTensorBatchImpl() -- as compute() runs initModule() and
     * isModuleWellConfigured() and then the per-type computeCFF().
     *
     * PARTONS' isModuleWellConfigured() itself is NOT called: its only check
     * (Q2 >= 0) reads m_Q2, which the per-point setKinematics() sets and a
     * batch never does, so it would test a stale value. The same check is made
     * here over the whole batch instead, with the same warning.
     *
     * @param xi,t,Q2,muF2,muR2 [N] kinematics tensors, no grad.
     */
    AllCFFsTensorBatch computeAllCFFsTensorBatch(const torch::Tensor& xi,
            const torch::Tensor& t, const torch::Tensor& Q2,
            const torch::Tensor& muF2, const torch::Tensor& muR2) {

        PARTONS::DVCSConvolCoeffFunctionModule* self =
                dynamic_cast<PARTONS::DVCSConvolCoeffFunctionModule*>(this);
        if (!self) {
            throw ElemUtils::CustomException("DVCSConvolCoeffFunctionModuleTorch",
                    __func__, "A torch CFF module must also derive from "
                    "PARTONS::DVCSConvolCoeffFunctionModule.");
        }
        PartonsModuleLifecycle<PARTONS::DVCSConvolCoeffFunctionModule>::callInitModule(*self);

        if ((Q2 < 0.).any().item<bool>()) {
            PARTONS::Partons::getInstance()->getLoggerManager()->warn(
                    self->getClassName(), __func__,
                    "Input value of Q2 is not > 0 for at least one point of the batch.");
        }

        return computeAllCFFsTensorBatchImpl(xi, t, Q2, muF2, muR2);
    }

protected:

    /**
     * The implementation's CFF evaluation -- the tensor twin of computeCFF(),
     * except that it returns all four CFFs at once, so there is no per-type
     * loop for the template method above to run.
     */
    virtual AllCFFsTensorBatch computeAllCFFsTensorBatchImpl(const torch::Tensor& xi,
            const torch::Tensor& t, const torch::Tensor& Q2,
            const torch::Tensor& muF2, const torch::Tensor& muR2) = 0;
};

#endif /* DVCS_CONVOL_COEFF_FUNCTION_MODULE_TORCH_H */