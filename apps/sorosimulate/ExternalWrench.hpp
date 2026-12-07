#pragma once

#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // The mouse pull's only contact with the engine: a wrench [moment; force] (world axes) at
    // g_offset from a joint's tip frame, held until it is changed or cleared.
    inline void set_external_wrench(const Linkage& model, LinkageData& data, int joint, const Matrix4d& g_offset, const Vector6d& wrench)
    {
        data.set_external_wrench(model, joint, g_offset, wrench);
    }
    inline void clear_external_wrench(LinkageData& data)
    {
        data.clear_external_wrench();
    }
}
