#pragma once

// The Eigen names used throughout the library, and the 6-vector types.

#include <Eigen/Dense>
#include <Eigen/StdVector>

namespace sorosimpp
{
    using Eigen::VectorXd;
    using Eigen::MatrixXd;
    using Eigen::Vector3d;
    using Eigen::Vector4d;
    using Eigen::Matrix3d;
    using Eigen::Matrix4d;
    using Eigen::Matrix3Xd;
    using Eigen::Vector3f;
    using Eigen::Matrix4f;
    using Eigen::Matrix;
    using Eigen::Dynamic;
    using Eigen::Ref;
    using Eigen::LLT;
    using Eigen::LDLT;
    using Eigen::PartialPivLU;
    using Eigen::aligned_allocator;

    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using Matrix6d = Eigen::Matrix<double, 6, 6>;
    using Matrix6Xd = Eigen::Matrix<double, 6, Eigen::Dynamic>;
}
