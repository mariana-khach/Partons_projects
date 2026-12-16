//
// Created by Mariana Khachatryan on 10/19/26.
//

#ifndef DVCS_CONVOL_COEFF_FUNCTION_SERVICE_TORCH_H
#define DVCS_CONVOL_COEFF_FUNCTION_SERVICE_TORCH_H

#include <partons/modules/convol_coeff_function/DVCS/DVCSConvolCoeffFunctionModule.h>
#include <partons/services/DVCSConvolCoeffFunctionService.h>
#include <torch/torch.h>

#include <string>

#include "NNFit/Theory/Modules/CFFs/DVCS/DVCSConvolCoeffFunctionModuleTorch.h"

/**
 * @class DVCSConvolCoeffFunctionServiceTorch
 *
 * @brief Tensor twin of PARTONS::DVCSConvolCoeffFunctionService: the service
 *        through which a torch process obtains its CFFs.
 *
 * PARTONS' DVCSProcessModule::computeConvolCoeffFunction does not call its CFF
 * module directly: it hands the module to this service's scalar parent,
 * computeSingleKinematic(ccfKin, pCFF, gpdType), which decides which GPD types
 * to compute (requested ones the module can provide) and then calls
 * module->compute(). DVCSProcessModuleTorch::computeConvolCoeffFunctionTensorBatch
 * now does the same through computeManyKinematicTorch(), so the two chains
 * correspond step for step at the CFF link too.
 *
 * Built like DVCSObservableServiceTorch: it inherits the PARTONS service --
 * which puts it on the ServiceObject branch, registered once per session and
 * fetched by name -- and adds the tensor entry point. Its scalar methods are
 * PARTONS' own, unchanged.
 */
class DVCSConvolCoeffFunctionServiceTorch
        : public PARTONS::DVCSConvolCoeffFunctionService {

public:

    static const unsigned int classId; ///< Unique ID for automatic registry.

    virtual ~DVCSConvolCoeffFunctionServiceTorch();

    /**
     * The four standard CFFs at N points, as [N] complex tensors.
     *
     *  - A module implementing DVCSConvolCoeffFunctionModuleTorch (the network)
     *    is asked for tensors directly: one batched call, and the path that
     *    carries a gradient.
     *  - Any other PARTONS CFF module (DVCSCFFConstant, DVCSCFFStandard, ...)
     *    is evaluated point by point through this service's own scalar
     *    computeSingleKinematic() -- exactly as the scalar process asks for it,
     *    GPD-type filtering included -- and packed into no-grad tensors.
     *    Types the module does not provide come back zero.
     *
     * @param xi,t,Q2,muF2,muR2 [N] CCF kinematics, converted by the process.
     */
    DVCSConvolCoeffFunctionModuleTorch::AllCFFsTensorBatch computeManyKinematicTorch(
            const torch::Tensor& xi, const torch::Tensor& t,
            const torch::Tensor& Q2, const torch::Tensor& muF2,
            const torch::Tensor& muR2,
            PARTONS::DVCSConvolCoeffFunctionModule* pCFF) const;

protected:

    DVCSConvolCoeffFunctionServiceTorch(const std::string& className);
};

#endif /* DVCS_CONVOL_COEFF_FUNCTION_SERVICE_TORCH_H */
