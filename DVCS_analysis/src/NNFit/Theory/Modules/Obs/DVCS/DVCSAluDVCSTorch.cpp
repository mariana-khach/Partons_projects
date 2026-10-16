//
// Created by Mariana Khachatryan on 9/22/26.
//

#include "NNFit/Theory/Modules/Obs/DVCS/DVCSAluDVCSTorch.h"

#include <ElementaryUtils/logger/CustomException.h>
#include <partons/BaseObjectRegistry.h>
// Complete types needed here: the source of the dynamic_cast below, and
// PhysicalUnit for the scalar wrapper.
#include <partons/modules/process/DVCS/DVCSProcessModule.h>
#include <partons/utils/type/PhysicalUnit.h>


#include "NNFit/Theory/Modules/Processes/DVCS/DVCSProcessModuleTorch.h"

const unsigned int DVCSAluDVCSTorch::classId =
        PARTONS::BaseObjectRegistry::getInstance()->registerBaseObject(
                new DVCSAluDVCSTorch("DVCSAluDVCSTorch"));

DVCSAluDVCSTorch::DVCSAluDVCSTorch(const std::string& className)
        : PARTONS::DVCSAluDVCS(className), DVCSObservableTorch() {
}

DVCSAluDVCSTorch::DVCSAluDVCSTorch(const DVCSAluDVCSTorch& other)
        : PARTONS::DVCSAluDVCS(other), DVCSObservableTorch(other) {
}

DVCSAluDVCSTorch::~DVCSAluDVCSTorch() {
}

DVCSAluDVCSTorch* DVCSAluDVCSTorch::clone() const {
    return new DVCSAluDVCSTorch(*this);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluDVCSTorch::aLUTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& xB,
        const torch::Tensor& t, const torch::Tensor& Q2,
        const torch::Tensor& E, const torch::Tensor& phi) {

    // Prepare once (kinematics + one batched NN forward), then assemble only
    // the cross sections this variant's formula needs.
    proc.prepareTensorBatch(xB, t, Q2, E);
    return asymmetryTensorBatch(proc, phi);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluDVCSTorch::asymmetryTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& phi) {

    // Summing over beam charge cancels the interference term, which is odd in
    // charge, leaving the BH+VCS part -- hence the "DVCS" label. Four cross
    // sections, not a VCSSubProcessType selector.
    PARTONS::PhysicalType<torch::Tensor> sPP = proc.crossSectionTensorBatch(+1., +1., phi);
    PARTONS::PhysicalType<torch::Tensor> sPM = proc.crossSectionTensorBatch(+1., -1., phi);
    PARTONS::PhysicalType<torch::Tensor> sMP = proc.crossSectionTensorBatch(-1., +1., phi);
    PARTONS::PhysicalType<torch::Tensor> sMM = proc.crossSectionTensorBatch(-1., -1., phi);

    PARTONS::PhysicalType<torch::Tensor> up   = sPP + sPM;   // beam helicity +1, both charges
    PARTONS::PhysicalType<torch::Tensor> down = sMP + sMM;   // beam helicity -1, both charges

    return (up - down) / (up + down);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAluDVCSTorch::computeTensorImplBatch(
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

PARTONS::PhysicalType<torch::Tensor> DVCSAluDVCSTorch::computeTensorImpl(
        const PARTONS::DVCSObservableKinematic& kinematic) {
    PARTONS::List<PARTONS::DVCSObservableKinematic> list;
    list.add(kinematic);
    PARTONS::PhysicalType<torch::Tensor> r = computeTensorImplBatch(list);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue()[0], r.getUnit());
}

PARTONS::PhysicalType<double> DVCSAluDVCSTorch::computeObservable(
        const PARTONS::DVCSObservableKinematic& kinematic,
        const PARTONS::List<PARTONS::GPDType>& gpdType) {
    if (!DVCSProcessModuleTorch::tryFrom(m_pProcessModule))
        return PARTONS::DVCSAluDVCS::computeObservable(kinematic, gpdType);

    return computeObservableFromTensor(kinematic);
}
