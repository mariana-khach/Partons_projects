//
// Created by Mariana Khachatryan on 9/22/26.
//

#include "NNFit/Theory/Modules/Obs/DVCS/DVCSAluMinusSin2PhiTorch.h"

#include <partons/BaseObjectRegistry.h>
#include <partons/FundamentalPhysicalConstants.h>
#include <NumA/integration/one_dimension/IntegratorType1D.h>


#include "NNFit/Theory/Modules/Processes/DVCS/DVCSProcessModuleTorch.h"

const unsigned int DVCSAluMinusSin2PhiTorch::classId =
        PARTONS::BaseObjectRegistry::getInstance()->registerBaseObject(
                new DVCSAluMinusSin2PhiTorch("DVCSAluMinusSin2PhiTorch"));

DVCSAluMinusSin2PhiTorch::DVCSAluMinusSin2PhiTorch(const std::string& className)
        : PARTONS::DVCSAluMinusSin2Phi(className), DVCSObservableTorch(),
          MathIntegratorModuleTorch() {
    // Same fixed-order Gauss-Legendre rule as the other moment leaves; see
    // DVCSAluMinusSin1PhiTorch for why the order is 40.
    MathIntegratorModuleTorch::setIntegrator(NumA::IntegratorType1D::GL, 40);
}

DVCSAluMinusSin2PhiTorch::DVCSAluMinusSin2PhiTorch(const DVCSAluMinusSin2PhiTorch& other)
        : PARTONS::DVCSAluMinusSin2Phi(other), DVCSObservableTorch(other),
          MathIntegratorModuleTorch(other) {
}

DVCSAluMinusSin2PhiTorch::~DVCSAluMinusSin2PhiTorch() {
}

DVCSAluMinusSin2PhiTorch* DVCSAluMinusSin2PhiTorch::clone() const {
    return new DVCSAluMinusSin2PhiTorch(*this);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluMinusSin2PhiTorch::computeTensorImplBatch(
        const PARTONS::List<PARTONS::DVCSObservableKinematic>& kinematics) {

    const KinematicsBatch k = unpackKinematics(kinematics);
    const torch::Tensor &xB = k.xB, &t = k.t, &Q2 = k.Q2, &E = k.E;

    // A_LU(phi) * sin(2phi), batched over N points x the shared GL nodes.
    // The pointwise layer is a static of the torch pointwise class, which this
    // leaf no longer derives from (it derives from PARTONS::DVCSAluMinusSin2Phi).
    DVCSProcessModuleTorch& proc =
            DVCSProcessModuleTorch::from(m_pProcessModule, getClassName());
    auto integrand = [&proc, &xB, &t, &Q2, &E](const torch::Tensor& phi) -> torch::Tensor {
        return DVCSAluMinusTorch::aLUTensorBatch(proc, xB, t, Q2, E, phi).getValue() * torch::sin(2. * phi);
    };

    return PARTONS::PhysicalType<torch::Tensor>(
            integrateTorchBatch(integrand, 0., 2. * PARTONS::Constant::PI)
                    / PARTONS::Constant::PI, PARTONS::PhysicalUnit::NONE);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluMinusSin2PhiTorch::computeTensorImpl(
        const PARTONS::DVCSObservableKinematic& kinematic) {
    PARTONS::List<PARTONS::DVCSObservableKinematic> list;
    list.add(kinematic);
    PARTONS::PhysicalType<torch::Tensor> r = computeTensorImplBatch(list);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue()[0], r.getUnit());
}

PARTONS::PhysicalType<double> DVCSAluMinusSin2PhiTorch::computeObservable(
        const PARTONS::DVCSObservableKinematic& kinematic,
        const PARTONS::List<PARTONS::GPDType>& gpdType) {
    if (!DVCSProcessModuleTorch::tryFrom(m_pProcessModule))
        return PARTONS::DVCSAluMinusSin2Phi::computeObservable(kinematic, gpdType);

    return computeObservableFromTensor(kinematic);
}
