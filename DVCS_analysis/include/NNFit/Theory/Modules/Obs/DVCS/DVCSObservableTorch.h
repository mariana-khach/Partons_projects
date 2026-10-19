//
// Created by Mariana Khachatryan on 6/16/26.
//

#ifndef DVCS_OBSERVABLE_TORCH_H
#define DVCS_OBSERVABLE_TORCH_H

#include <partons/beans/List.h>
#include <ElementaryUtils/logger/CustomException.h>
#include <partons/beans/observable/DVCS/DVCSObservableKinematic.h>
#include <partons/modules/observable/DVCS/DVCSObservable.h>
#include <partons/utils/type/PhysicalType.h>
#include <torch/torch.h>

#include <vector>

#include "NNFit/Theory/Beans/Obs/DVCS/DVCSObservableResultTorch.h"
#include "NNFit/Theory/Modules/Obs/ObservableTorch.h"
#include "NNFit/Theory/Modules/PartonsModuleLifecycle.h"

/**
 * @class DVCSObservableTorch
 *
 * @brief DVCS channel layer of the tensor observable interface -- the tensor
 *        twin of PARTONS::DVCSObservable.
 *
 * Holds the DVCS-specific code every torch observable leaf shares, exactly as
 * PARTONS::DVCSObservable holds what every scalar DVCS leaf shares -- including,
 * since 2026-10-19, the implementation of the entry points computeTensor() /
 * computeTensorBatch(), which ObservableTorch<K> declares pure virtual as
 * Observable<K,R> declares compute(). It is a
 * mixin (it does not derive from PARTONS): each leaf derives from its own
 * PARTONS class plus this, so the PARTONS lifecycle, the process pointer and
 * compute() come from the PARTONS side.
 *
 * Until 2026-10-16 this was a plain alias of ObservableTorch<K>, and the two
 * helpers below were repeated in all 22 leaves.
 *
 * What it cannot hold is the computeObservable() override itself: that is a
 * virtual of PARTONS::DVCSObservable, so only a class on the PARTONS side can
 * override it, and each leaf's fallback must name its own PARTONS parent.
 * Each leaf therefore keeps a three-line override -- fall back if the process
 * has no tensor interface, otherwise call computeObservableFromTensor().
 */
class DVCSObservableTorch
        : public ObservableTorch<PARTONS::DVCSObservableKinematic> {

public:

    virtual ~DVCSObservableTorch() = default;

    /**
     * Tensor twin of DVCSObservable::compute(): run the module lifecycle
     * (initModule, isModuleWellConfigured -- on the leaf's PARTONS side, so a
     * leaf's own overrides run), call the leaf's computeTensorImpl() hook, and
     * wrap the value in the result bean with the module's name -- the same
     * three steps, in the same order.
     */
    DVCSObservableResultTorch computeTensor(
            const PARTONS::DVCSObservableKinematic& kinematic) override {
        PARTONS::DVCSObservable& self = partonsObservable();
        runLifecycle(self);
        PARTONS::List<PARTONS::DVCSObservableKinematic> one;
        one.add(kinematic);
        return DVCSObservableResultTorch(computeTensorImpl(kinematic), one,
                self.getClassName());
    }

    /** Batched sibling of computeTensor(): the same steps over N points. */
    DVCSObservableResultTorch computeTensorBatch(
            const PARTONS::List<PARTONS::DVCSObservableKinematic>& kinematics)
            override {
        PARTONS::DVCSObservable& self = partonsObservable();
        runLifecycle(self);
        return DVCSObservableResultTorch(computeTensorImplBatch(kinematics),
                kinematics, self.getClassName());
    }

protected:

    /** A batch of DVCS observable kinematics as [N] float64 tensors. */
    struct KinematicsBatch {
        torch::Tensor xB, t, Q2, E, phi;
    };

    /**
     * Unpack the kinematic beans into [N] tensors. phi is always filled; a
     * moment or phi-integrated leaf simply ignores it, while a pointwise leaf
     * passes it on as [N,1] so each point is evaluated at its own phi.
     */
    static KinematicsBatch unpackKinematics(
            const PARTONS::List<PARTONS::DVCSObservableKinematic>& kinematics) {
        const size_t N = kinematics.size();
        std::vector<double> xB(N), t(N), Q2(N), E(N), phi(N);
        for (size_t i = 0; i < N; ++i) {
            const PARTONS::DVCSObservableKinematic& kin = kinematics[i];
            xB[i]  = kin.getXB().getValue();
            t[i]   = kin.getT().getValue();
            Q2[i]  = kin.getQ2().getValue();
            E[i]   = kin.getE().getValue();
            phi[i] = kin.getPhi().getValue();
        }
        const torch::TensorOptions f64 = torch::TensorOptions().dtype(torch::kFloat64);
        KinematicsBatch k;
        k.xB  = torch::tensor(xB, f64);
        k.t   = torch::tensor(t, f64);
        k.Q2  = torch::tensor(Q2, f64);
        k.E   = torch::tensor(E, f64);
        k.phi = torch::tensor(phi, f64);
        return k;
    }

    /**
     * The scalar value of this observable from the tensor chain: computeTensor()
     * under NoGradGuard, detached to a double. The unit is taken FROM the
     * tensor result rather than restated, so the two paths cannot disagree
     * about what the observable returns.
     */
    PARTONS::PhysicalType<double> computeObservableFromTensor(
            const PARTONS::DVCSObservableKinematic& kinematic) {
        torch::NoGradGuard no_grad;
        DVCSObservableResultTorch r = computeTensor(kinematic);
        return PARTONS::PhysicalType<double>(r.getTensor().item<double>(),
                r.getUnit());
    }

private:

    /** This object's PARTONS side (a cross-cast: this mixin is not a PARTONS class). */
    PARTONS::DVCSObservable& partonsObservable() {
        PARTONS::DVCSObservable* self = dynamic_cast<PARTONS::DVCSObservable*>(this);
        if (!self) {
            throw ElemUtils::CustomException("DVCSObservableTorch", __func__,
                    "A torch observable must also derive from PARTONS::DVCSObservable.");
        }
        return *self;
    }

    /** initModule() then isModuleWellConfigured(), as DVCSObservable::compute(). */
    static void runLifecycle(PARTONS::DVCSObservable& self) {
        PartonsModuleLifecycle<PARTONS::DVCSObservable>::callInitModule(self);
        PartonsModuleLifecycle<PARTONS::DVCSObservable>::callIsModuleWellConfigured(self);
    }
};

#endif /* DVCS_OBSERVABLE_TORCH_H */
