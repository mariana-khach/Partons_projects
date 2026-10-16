//
// Created by Mariana Khachatryan on 9/23/26.
//

#include "NNFit/Theory/Modules/Obs/DVCS/DVCSCrossSectionUUVirtualPhotoProductionTorch.h"

#include <ElementaryUtils/logger/CustomException.h>
#include <partons/BaseObjectRegistry.h>
#include <partons/beans/process/VCSSubProcessType.h>
#include <partons/FundamentalPhysicalConstants.h>
#include <partons/modules/process/DVCS/DVCSProcessModule.h>
#include <partons/utils/type/PhysicalUnit.h>


#include "NNFit/Theory/Modules/Processes/DVCS/DVCSProcessModuleTorch.h"

const unsigned int DVCSCrossSectionUUVirtualPhotoProductionTorch::classId =
        PARTONS::BaseObjectRegistry::getInstance()->registerBaseObject(
                new DVCSCrossSectionUUVirtualPhotoProductionTorch("DVCSCrossSectionUUVirtualPhotoProductionTorch"));

DVCSCrossSectionUUVirtualPhotoProductionTorch::DVCSCrossSectionUUVirtualPhotoProductionTorch(const std::string& className)
        : PARTONS::DVCSCrossSectionUUVirtualPhotoProduction(className), DVCSObservableTorch() {
}

DVCSCrossSectionUUVirtualPhotoProductionTorch::DVCSCrossSectionUUVirtualPhotoProductionTorch(const DVCSCrossSectionUUVirtualPhotoProductionTorch& other)
        : PARTONS::DVCSCrossSectionUUVirtualPhotoProduction(other), DVCSObservableTorch(other) {
}

DVCSCrossSectionUUVirtualPhotoProductionTorch::~DVCSCrossSectionUUVirtualPhotoProductionTorch() {
}

DVCSCrossSectionUUVirtualPhotoProductionTorch* DVCSCrossSectionUUVirtualPhotoProductionTorch::clone() const {
    return new DVCSCrossSectionUUVirtualPhotoProductionTorch(*this);
}

PARTONS::PhysicalType<torch::Tensor> DVCSCrossSectionUUVirtualPhotoProductionTorch::crossSectionNbTensorBatch(DVCSProcessModuleTorch& proc,
        const torch::Tensor& xB,
        const torch::Tensor& t, const torch::Tensor& Q2,
        const torch::Tensor& E, const torch::Tensor& phi) {

    proc.prepareTensorBatch(xB, t, Q2, E);

    // Both beam helicities at charge -1, summed as PARTONS::DVCSCrossSectionUUVirtualPhotoProduction does.
    PARTONS::PhysicalType<torch::Tensor> A = proc.crossSectionTensorBatch(+1., -1., phi,
            PARTONS::VCSSubProcessType::DVCS);
    PARTONS::PhysicalType<torch::Tensor> B = proc.crossSectionTensorBatch(-1., -1., phi,
            PARTONS::VCSSubProcessType::DVCS);

    // The beam is UNPOLARIZED, so the helicities are AVERAGED (/2) -- where an
    // asymmetry would divide by their sum. The 2pi integrates out the
    // transversely-polarized-target azimuth, turning the 5-fold differential
    // cross section into the 4-fold one PARTONS reports.
    // The beam is UNPOLARIZED, so the helicities are AVERAGED (/2) -- where an
    // asymmetry would divide by their sum. The 2pi integrates out the
    // transversely-polarized-target azimuth, turning the 5-fold differential
    // cross section into the 4-fold one PARTONS reports. (/2 then x2pi = xPI.)
    // The + is unit-checked: two GeV^-2 terms.
    PARTONS::PhysicalType<torch::Tensor> sum = A + B;
    PARTONS::PhysicalType<torch::Tensor> sigma(
            sum.getValue() * PARTONS::Constant::PI, sum.getUnit());

    // Virtual-photon flux -- pure kinematics, [N], no grad. Transcribed from
    // PARTONS::DVCSCrossSectionUUVirtualPhotoProduction::getVirtualPhotonFlux().
    // Unsqueezed to [N,1] so it broadcasts against whatever shape phi gave.
    const double M = PARTONS::Constant::PROTON_MASS;
    torch::Tensor nu  = Q2 / (2. * M * xB);
    torch::Tensor y   = nu / E;
    torch::Tensor eps = 2. * xB * M / torch::sqrt(Q2);
    torch::Tensor ey2 = torch::pow(eps * y / 2., 2);
    torch::Tensor e   = (1. - y - ey2) / (1. - y + torch::pow(y, 2) / 2. + ey2);
    torch::Tensor flux = torch::tensor(
            PARTONS::Constant::FINE_STRUCTURE_CONSTANT / (2. * PARTONS::Constant::PI),
            torch::TensorOptions().dtype(torch::kFloat64))
            * torch::pow(y, 2) / (1. - e) * (1. - xB) / (xB * Q2);
    // PARTONS divides its PhysicalType by a raw double flux, leaving the unit
    // unchanged; same here.
    sigma = PARTONS::PhysicalType<torch::Tensor>(
            sigma.getValue() / flux.unsqueeze(1), sigma.getUnit());

    // GeV^-2 -> nb. Now that the value is unit-tagged this is the SAME call
    // PARTONS makes, rather than a hand-copied CONV_GEVm2_TO_NBARN: the
    // conversion is declared, not transcribed, and cannot drift from PARTONS'.
    return sigma.makeSameUnitAs(PARTONS::PhysicalUnit::NB);
}

PARTONS::PhysicalType<torch::Tensor> DVCSCrossSectionUUVirtualPhotoProductionTorch::computeTensorImplBatch(
        const PARTONS::List<PARTONS::DVCSObservableKinematic>& kinematics) {

    const KinematicsBatch k = unpackKinematics(kinematics);
    const torch::Tensor &xB = k.xB, &t = k.t, &Q2 = k.Q2, &E = k.E;
    const torch::Tensor phi = k.phi.unsqueeze(1); // [N] -> [N,1]: each point at its own phi

    PARTONS::PhysicalType<torch::Tensor> r =
            crossSectionNbTensorBatch(
                    DVCSProcessModuleTorch::from(m_pProcessModule, getClassName()),
                    xB, t, Q2, E, phi);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue().squeeze(1),
            r.getUnit()); // [N,1] -> [N]
}

PARTONS::PhysicalType<torch::Tensor> DVCSCrossSectionUUVirtualPhotoProductionTorch::computeTensorImpl(
        const PARTONS::DVCSObservableKinematic& kinematic) {
    PARTONS::List<PARTONS::DVCSObservableKinematic> list;
    list.add(kinematic);
    PARTONS::PhysicalType<torch::Tensor> r = computeTensorImplBatch(list);
    return PARTONS::PhysicalType<torch::Tensor>(r.getValue()[0], r.getUnit());
}

PARTONS::PhysicalType<double> DVCSCrossSectionUUVirtualPhotoProductionTorch::computeObservable(
        const PARTONS::DVCSObservableKinematic& kinematic,
        const PARTONS::List<PARTONS::GPDType>& gpdType) {
    if (!DVCSProcessModuleTorch::tryFrom(m_pProcessModule))
        return PARTONS::DVCSCrossSectionUUVirtualPhotoProduction::computeObservable(kinematic, gpdType);

    return computeObservableFromTensor(kinematic);
}
