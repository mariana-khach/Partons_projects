//
// Created by Mariana Khachatryan on 9/22/26.
//

#include "NNFit/Theory/Modules/Obs/DVCS/DVCSAcTorch.h"

#include <ElementaryUtils/logger/CustomException.h>
#include <partons/BaseObjectRegistry.h>
#include <partons/modules/process/DVCS/DVCSProcessModule.h>
#include <partons/utils/type/PhysicalUnit.h>


#include "NNFit/Theory/Modules/Processes/DVCS/DVCSProcessModuleTorch.h"

const unsigned int DVCSAcTorch::classId =
        PARTONS::BaseObjectRegistry::getInstance()->registerBaseObject(
                new DVCSAcTorch("DVCSAcTorch"));

DVCSAcTorch::DVCSAcTorch(const std::string& className)
        : PARTONS::DVCSAc(className), DVCSObservableTorch() {
}

DVCSAcTorch::DVCSAcTorch(const DVCSAcTorch& other)
        : PARTONS::DVCSAc(other), DVCSObservableTorch(other) {
}

DVCSAcTorch::~DVCSAcTorch() {
}

DVCSAcTorch* DVCSAcTorch::clone() const {
    return new DVCSAcTorch(*this);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAcTorch::aCTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& xB,
        const torch::Tensor& t, const torch::Tensor& Q2,
        const torch::Tensor& E, const torch::Tensor& phi) {

    proc.prepareTensorBatch(xB, t, Q2, E);
    return asymmetryTensorBatch(proc, phi);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAcTorch::asymmetryTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& phi) {

    // Sum over beam helicity for each charge (unpolarized beam), then the
    // charge asymmetry. The helicity sum cancels the beam-spin-odd part; the
    // charge difference then isolates the interference term.
    PARTONS::PhysicalType<torch::Tensor> sPP = proc.crossSectionTensorBatch(+1., +1., phi);
    PARTONS::PhysicalType<torch::Tensor> sMP = proc.crossSectionTensorBatch(-1., +1., phi);
    PARTONS::PhysicalType<torch::Tensor> sPM = proc.crossSectionTensorBatch(+1., -1., phi);
    PARTONS::PhysicalType<torch::Tensor> sMM = proc.crossSectionTensorBatch(-1., -1., phi);

    PARTONS::PhysicalType<torch::Tensor> plusCharge = sPP + sMP;
    PARTONS::PhysicalType<torch::Tensor> minusCharge = sPM + sMM;

    return (plusCharge - minusCharge) / (plusCharge + minusCharge);
}

PARTONS::PhysicalType<torch::Tensor> DVCSAcTorch::computeTensorImplBatch(
        const PARTONS::List<PARTONS::DVCSObservableKinematic>& kinematics) {

    const KinematicsBatch k = unpackKinematics(kinematics);
    const torch::Tensor &xB = k.xB, &t = k.t, &Q2 = k.Q2, &E = k.E;
    const torch::Tensor phi = k.phi.unsqueeze(1); // [N] -> [N,1]: each point at its own phi

    PARTONS::PhysicalType<torch::Tensor> r = aCTensorBatch(
            DVCSProcessModuleTorch::from(m_pProcessModule, getClassName()),
            xB, t, Q2, E, phi);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue().squeeze(1),
            r.getUnit()); // [N,1] -> [N]
}

PARTONS::PhysicalType<torch::Tensor> DVCSAcTorch::computeTensorImpl(
        const PARTONS::DVCSObservableKinematic& kinematic) {
    PARTONS::List<PARTONS::DVCSObservableKinematic> list;
    list.add(kinematic);
    PARTONS::PhysicalType<torch::Tensor> r = computeTensorImplBatch(list);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue()[0], r.getUnit());
}

PARTONS::PhysicalType<double> DVCSAcTorch::computeObservable(
        const PARTONS::DVCSObservableKinematic& kinematic,
        const PARTONS::List<PARTONS::GPDType>& gpdType) {
    if (!DVCSProcessModuleTorch::tryFrom(m_pProcessModule))
        return PARTONS::DVCSAc::computeObservable(kinematic, gpdType);

    return computeObservableFromTensor(kinematic);
}
