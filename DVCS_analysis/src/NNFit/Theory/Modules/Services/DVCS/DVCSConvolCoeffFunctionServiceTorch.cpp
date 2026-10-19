//
// Created by Mariana Khachatryan on 10/19/26.
//

#include "NNFit/Theory/Modules/Services/DVCS/DVCSConvolCoeffFunctionServiceTorch.h"

#include <ElementaryUtils/logger/CustomException.h>
#include <partons/BaseObjectRegistry.h>
#include <partons/beans/convol_coeff_function/DVCS/DVCSConvolCoeffFunctionKinematic.h>
#include <partons/beans/convol_coeff_function/DVCS/DVCSConvolCoeffFunctionResult.h>
#include <partons/beans/gpd/GPDType.h>
#include <partons/beans/List.h>
#include <partons/Partons.h>

#include <complex>
#include <map>
#include <vector>

const unsigned int DVCSConvolCoeffFunctionServiceTorch::classId =
        PARTONS::Partons::getInstance()->getBaseObjectRegistry()->registerBaseObject(
                new DVCSConvolCoeffFunctionServiceTorch(
                        "DVCSConvolCoeffFunctionServiceTorch"));

DVCSConvolCoeffFunctionServiceTorch::DVCSConvolCoeffFunctionServiceTorch(
        const std::string& className) :
        PARTONS::DVCSConvolCoeffFunctionService(className) {
}

DVCSConvolCoeffFunctionServiceTorch::~DVCSConvolCoeffFunctionServiceTorch() {
}

DVCSConvolCoeffFunctionModuleTorch::AllCFFsTensorBatch
DVCSConvolCoeffFunctionServiceTorch::computeManyKinematicTorch(
        const torch::Tensor& xi, const torch::Tensor& t,
        const torch::Tensor& Q2, const torch::Tensor& muF2,
        const torch::Tensor& muR2,
        PARTONS::DVCSConvolCoeffFunctionModule* pCFF) const {

    if (!pCFF) {
        throw ElemUtils::CustomException(getClassName(), __func__,
                "No convol-coeff function module given.");
    }

    // The network (or any tensor CFF source): one batched call, gradient kept.
    DVCSConvolCoeffFunctionModuleTorch* pTorch =
            dynamic_cast<DVCSConvolCoeffFunctionModuleTorch*>(pCFF);
    if (pTorch)
        return pTorch->computeAllCFFsTensorBatch(xi, t, Q2, muF2, muR2);

    // A plain PARTONS CFF module: point by point through this service's own
    // scalar computeSingleKinematic(), the call the scalar process makes.
    const PARTONS::GPDType::Type types[4] = { PARTONS::GPDType::H,
            PARTONS::GPDType::E, PARTONS::GPDType::Ht, PARTONS::GPDType::Et };
    PARTONS::List<PARTONS::GPDType> gpdTypes;
    for (int k = 0; k < 4; ++k)
        gpdTypes.add(PARTONS::GPDType(types[k]));

    const int64_t N = xi.size(0);
    std::vector<std::vector<double> > re(4, std::vector<double>(N, 0.));
    std::vector<std::vector<double> > im(4, std::vector<double>(N, 0.));

    for (int64_t i = 0; i < N; ++i) {
        PARTONS::DVCSConvolCoeffFunctionKinematic ccfKin(xi[i].item<double>(),
                t[i].item<double>(), Q2[i].item<double>(),
                muF2[i].item<double>(), muR2[i].item<double>());

        PARTONS::DVCSConvolCoeffFunctionResult result =
                computeSingleKinematic(ccfKin, pCFF, gpdTypes);

        // Read through the map rather than getResult(), so a CFF the module
        // does not provide stays zero instead of throwing.
        const std::map<PARTONS::GPDType::Type, std::complex<double> >& values =
                result.getResultsByGpdType();
        for (int k = 0; k < 4; ++k) {
            std::map<PARTONS::GPDType::Type, std::complex<double> >::const_iterator it =
                    values.find(types[k]);
            if (it != values.end()) {
                re[k][i] = it->second.real();
                im[k][i] = it->second.imag();
            }
        }
    }

    const torch::TensorOptions f64 = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor cff[4];
    for (int k = 0; k < 4; ++k) {
        cff[k] = torch::complex(torch::tensor(re[k], f64),
                torch::tensor(im[k], f64)); // [N] complex double, no grad
    }

    DVCSConvolCoeffFunctionModuleTorch::AllCFFsTensorBatch cffs;
    cffs.H  = cff[0];
    cffs.E  = cff[1];
    cffs.Ht = cff[2];
    cffs.Et = cff[3];
    return cffs;
}
