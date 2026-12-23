# Drives without a physics engine, and in a PhysxWorld where the build has PhysX.
if (TARGET unofficial::omniverse-physx-sdk::sdk)
    add_example(NAME "buggy" LINK_PHYSX)
    target_compile_definitions(buggy PRIVATE BUGGY_WITH_PHYSX)
else ()
    add_example(NAME "buggy")
endif ()
