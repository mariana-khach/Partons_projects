//
// Created by Mariana Khachatryan on 6/16/26.
//

#ifndef OBSERVABLE_TORCH_H
#define OBSERVABLE_TORCH_H

#include <partons/beans/List.h>
#include <partons/utils/type/PhysicalType.h>
#include <torch/torch.h>

#include "NNFit/Theory/Beans/Obs/ObservableResultTorch.h"

/**
 * @class ObservableTorch
 *
 * @brief Channel-agnostic interface for a differentiable (libtorch) observable.
 *
 * Tensor counterpart of PARTONS' Observable<KinematicType, ResultType>. The
 * ResultType parameter collapses to ObservableResultTorch<KinematicType>
 * (there is exactly one tensor result shape), so only the KinematicType is
 * templated.
 *
 * Mirrors PARTONS' observable layering exactly:
 *   - computeTensor() / computeTensorBatch() -- public PURE-VIRTUAL entry
 *     points, as Observable<K,R>::compute() is pure virtual in PARTONS. They
 *     are implemented one level down, by the channel class (DVCSObservableTorch,
 *     as DVCSObservable implements compute()), which runs the module lifecycle
 *     and wraps the result in the bean.
 *   - computeTensorImpl() / computeTensorImplBatch() -- protected pure-virtual
 *     hooks, the siblings of Observable::computeObservable(), supplied by the
 *     leaves.
 *
 * Until 2026-10-19 the entry points were implemented here, in the generic
 * template, so the torch call stack had no channel-level step where PARTONS
 * has DVCSObservable::compute().
 */
template <typename KinematicType>
class ObservableTorch {

public:

    virtual ~ObservableTorch() = default;

    /**
     * Differentiable observable value at one kinematic point -- the tensor
     * twin of Observable::compute(). Implemented by the channel class.
     * @return Result bean carrying a 0-d unit-tagged tensor, grad-connected
     *         to the NN parameters.
     */
    virtual ObservableResultTorch<KinematicType> computeTensor(
            const KinematicType& kinematic) = 0;

    /**
     * Batched (N-point) sibling of computeTensor(). Implemented by the channel
     * class. Takes PARTONS' own List<KinematicType>, mirroring the scalar
     * chain's computeManyKinematic bean-list convention.
     * @return Result bean carrying an [N] unit-tagged tensor, grad-connected
     *         to the NN parameters, alongside the kinematics it was evaluated
     *         at. One bean for the whole batch -- the scalar chain returns
     *         List<ObservableResult>, one per point, because Result<K>'s
     *         kinematic is singular.
     */
    virtual ObservableResultTorch<KinematicType> computeTensorBatch(
            const PARTONS::List<KinematicType>& kinematics) = 0;

protected:

    /**
     * Physics hook implementing the observable, supplied by the concrete leaf —
     * the tensor sibling of Observable::computeObservable(). Returns a
     * unit-tagged value exactly as computeObservable() returns
     * PhysicalType<double>; the channel class's computeTensor() wraps it in the bean.
     */
    virtual PARTONS::PhysicalType<torch::Tensor> computeTensorImpl(
            const KinematicType& kinematic) = 0;

    /**
     * Batched (N-point) sibling of computeTensorImpl(), supplied by the
     * concrete leaf.
     */
    virtual PARTONS::PhysicalType<torch::Tensor> computeTensorImplBatch(
            const PARTONS::List<KinematicType>& kinematics) = 0;
};

#endif /* OBSERVABLE_TORCH_H */