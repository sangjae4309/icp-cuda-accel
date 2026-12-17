#include "icp.h"
#include <Eigen/Dense>

IcpStatus solveRigidUpdateCPU(const IcpStatistics* stats_h, Pose* delta_h)
{
    if (stats_h->count < 3) {
        return ICP_INSUFFICIENT_MATCHES;
    }
    Eigen::Matrix3f H;
    Eigen::Vector3f source, target;
    for (int row = 0; row < 3; ++row) {
        source[row] = stats_h->mu_source[row];
        target[row] = stats_h->mu_target[row];
        for (int col = 0; col < 3; ++col) {
            H(row, col) = stats_h->H[3 * row + col];
        }
    }
    const Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Vector3f singular = svd.singularValues();
    // Rank two permits planar non-collinear pairs; a line cannot determine a
    // unique rotation.
    if (singular[0] <= 0 || singular[1] <= 1e-12f * singular[0]) {
        return ICP_DEGENERATE;
    }
    Eigen::Matrix3f V = svd.matrixV();
    const Eigen::Matrix3f U = svd.matrixU();
    if ((V * U.transpose()).determinant() < 0) {
        V.col(2) *= -1;
    }
    const Eigen::Matrix3f rotation = V * U.transpose();
    const Eigen::Vector3f translation = target - rotation * source;
    for (int row = 0; row < 3; ++row) {
        delta_h->t[row] = translation[row];
        for (int col = 0; col < 3; ++col) {
            delta_h->R[3 * row + col] = rotation(row, col);
        }
    }
    return ICP_OK;
}
