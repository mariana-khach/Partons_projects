//
// Created by Mariana Khachatryan on 10/19/26.
//

#ifndef PARTONS_MODULE_LIFECYCLE_H
#define PARTONS_MODULE_LIFECYCLE_H

/**
 * @brief Call a PARTONS module's protected lifecycle hooks from a torch mixin.
 *
 * PARTONS' template methods (DVCSObservable::compute,
 * DVCSConvolCoeffFunctionModule::compute) run initModule() and
 * isModuleWellConfigured() before computing. The torch twins of those
 * template methods live in mixins (DVCSObservableTorch,
 * DVCSConvolCoeffFunctionModuleTorch) that do not derive from PARTONS -- so
 * they cannot call those protected hooks directly.
 *
 * This helper derives from the PARTONS class, which lets it name the
 * protected member and take its address; calling through that pointer on any
 * object of the PARTONS type is then legal C++, and dispatches virtually, so a
 * module's own override runs exactly as when PARTONS calls it. The struct is
 * never instantiated.
 */
template <class PartonsModule>
struct PartonsModuleLifecycle : PartonsModule {

    static void callInitModule(PartonsModule& module) {
        void (PartonsModule::*hook)() = &PartonsModuleLifecycle::initModule;
        (module.*hook)();
    }

    static void callIsModuleWellConfigured(PartonsModule& module) {
        void (PartonsModule::*hook)() =
                &PartonsModuleLifecycle::isModuleWellConfigured;
        (module.*hook)();
    }
};

#endif /* PARTONS_MODULE_LIFECYCLE_H */
