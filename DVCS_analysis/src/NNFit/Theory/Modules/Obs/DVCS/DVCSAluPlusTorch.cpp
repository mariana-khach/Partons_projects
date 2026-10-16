//
// Created by Mariana Khachatryan on 9/22/26.
//

#include "NNFit/Theory/Modules/Obs/DVCS/DVCSAluPlusTorch.h"

#include <ElementaryUtils/logger/CustomException.h>
#include <partons/BaseObjectRegistry.h>
// Complete types needed here: the source of the dynamic_cast below, and
// PhysicalUnit for the scalar wrapper.
#include <partons/modules/process/DVCS/DVCSProcessModule.h>
#include <partons/utils/type/PhysicalUnit.h>


#include "NNFit/Theory/Modules/Processes/DVCS/DVCSProcessModuleTorch.h"

const unsigned int DVCSAluPlusTorch::classId =
        PARTONS::BaseObjectRegistry::getInstance()->registerBaseObject(
                new DVCSAluPlusTorch("DVCSAluPlusTorch"));

DVCSAluPlusTorch::DVCSAluPlusTorch(const std::string& className)
        : PARTONS::DVCSAluPlus(className), DVCSObservableTorch() {
}

DVCSAluPlusTorch::DVCSAluPlusTorch(const DVCSAluPlusTorch& other)
        : PARTONS::DVCSAluPlus(other), DVCSObservableTorch(other) {
}

DVCSAluPlusTorch::~DVCSAluPlusTorch() {
}

DVCSAluPlusTorch* DVCSAluPlusTorch::clone() const {
    return new DVCSAluPlusTorch(*this);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluPlusTorch::aLUTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& xB,
        const torch::Tensor& t, const torch::Tensor& Q2,
        const torch::Tensor& E, const torch::Tensor& phi) {

    // Prepare once (kinematics + one batched NN forward), then assemble only
    // the cross sections this variant's formula needs.
    proc.prepareTensorBatch(xB, t, Q2, E);
    return asymmetryTensorBatch(proc, phi);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluPlusTorch::asymmetryTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& phi) {

    // Beam charge +1 throughout: (s++ - s-+) / (s++ + s-+).
    PARTONS::PhysicalType<torch::Tensor> sPP = proc.crossSectionTensorBatch(+1., +1., phi);
    PARTONS::PhysicalType<torch::Tensor> sMP = proc.crossSectionTensorBatch(-1., +1., phi);

    return (sPP - sMP) / (sPP + sMP);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluPlusTorch::computeTensorImplBatch(
        const PARTONS::List<PARTONS::DVCSObservableKinematic>& kinematics) {

    // Each kinematic at its OWN phi: pass phi as [N,1] rather than the moment
    // leaves' shared [M] grid (see DVCSAluMinusTorch for the broadcasting).
    const KinematicsBatch k = unpackKinematics(kinematics);
    const torch::Tensor &xB = k.xB, &t = k.t, &Q2 = k.Q2, &E = k.E;
    const torch::Tensor phi = k.phi.unsqueeze(1); // [N] -> [N,1]: each point at its own phi

    PARTONS::PhysicalType<torch::Tensor> r =
            aLUTensorBatch(
            DVCSProcessModuleTorch::from(m_pProcessModule, getClassName()),
            xB, t, Q2, E, phi);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue().squeeze(1),
            r.getUnit()); // [N,1] -> [N]
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluPlusTorch::computeTensorImpl(
        const PARTONS::DVCSObservableKinematic& kinematic) {
    PARTONS::List<PARTONS::DVCSObservableKinematic> list;
    list.add(kinematic);
    PARTONS::PhysicalType<torch::Tensor> r = computeTensorImplBatch(list);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue()[0], r.getUnit());
}

PARTONS::PhysicalType<double> DVCSAluPlusTorch::computeObservable(
        const PARTONS::DVCSObservableKinematic& kinematic,
        const PARTONS::List<PARTONS::GPDType>& gpdType) {
    if (!DVCSProcessModuleTorch::tryFrom(m_pProcessModule))
        return PARTONS::DVCSAluPlus::computeObservable(kinematic, gpdType);

    return computeObservableFromTensor(kinematic);
}
