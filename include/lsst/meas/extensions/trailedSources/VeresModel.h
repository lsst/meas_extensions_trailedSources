// -*- lsst-c++ -*-
/*
 * This file is part of meas_extensions_trailedSources.
 *
 * Developed for the LSST Data Management System.
 * This product includes software developed by the LSST Project
 * (https://www.lsst.org).
 * See the COPYRIGHT file at the top-level directory of this distribution
 * for details of code ownership.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef LSST_MEAS_EXTENSIONS_TRAILEDSOURCES_VERES_MODEL_H
#define LSST_MEAS_EXTENSIONS_TRAILEDSOURCES_VERES_MODEL_H

#include <array>
#include <tuple>
#include <utility>
#include <vector>

#include "ndarray.h"

#include "lsst/geom.h"
#include "lsst/pex/config.h"
#include "lsst/afw/image.h"
#include "lsst/afw/geom.h"

namespace lsst {
namespace meas {
namespace extensions {
namespace trailedSources {

/**
 * Implementation of an axisymmetric 2D Gaussian convolved with a line -- a model
 * for a fast-moving, trailed-source (Veres et al. 2012).
 *
 * VeresModel is designed to compute the chi-squared of the model given an
 * lsst::afw::image::Exposure.
 */
class VeresModel final {
public:
    using ImageF = afw::image::Image<float>;
    using ExposureF = afw::image::Exposure<float>;

    /**
     * Constructor for VeresModel.
     *
     * Pixels with a non-finite image or variance value or a variance that is
     * not positive are left out of every sum over pixels, as are pixels with
     * any of the badMask bits set.
     *
     * @param data Exposure passed from the measurement task.
     * @param badMask Mask bits of pixels to leave out.
     * @param widthRatio Width of the model across the trail, as a multiple of
     *     the PSF width.
     */
    explicit VeresModel(ExposureF const& data, afw::image::MaskPixel badMask = 0, double widthRatio = 1.0);

    VeresModel(VeresModel const &) = default;
    VeresModel(VeresModel &&) = default;
    VeresModel & operator=(VeresModel const &) = default;
    VeresModel & operator=(VeresModel &&) = default;
    ~VeresModel() = default;

    /**
     * Compute chi-squared of the model given the data.
     *
     * @param params Model parameters.
     *
     * @return The chi-squared of the model.
     *
     * @note The params vector contains the following model parameters:
     *     - Centroid x: X-coordinate of the centroid in given image [pixels].
     *     - Centroid y: Y-coordinate of the centroid in given image [pixels].
     *     - Flux: Total flux in the trail [count].
     *     - Length: Length of the trail [pixels].
     *     - Angle: Angle from the +x-axis [radians].
     */
    double operator()(std::vector<double> const& params) const;

    /**
     * Compute the gradient of chi-squared of the model given the data.
     *
     * @param params Model parameters.
     *
     * @return The gradient of chi-squared of the model with respect to the model
     *     parameters.
     *
     * @note The params vector contains the following model parameters:
     *     - Centroid x: X-coordinate of the centroid in given image [pixels].
     *     - Centroid y: Y-coordinate of the centroid in given image [pixels].
     *     - Flux: Total flux in the trail [count].
     *     - Length: Length of the trail [pixels].
     *     - Angle: Angle from the +x-axis [radians].
     */
    std::vector<double> gradient(std::vector<double> const& params) const;

    /**
     * Computes the flux and the gradient with respect to the other model parameters.
     *
     * We estimate the flux by solving the linear least-squares problem for the
     * Veres et al. 2012 model. By keeping the length, angle, and centroid
     * coordinates fixed, we analytically solve for the flux.
     *
     * @param params Model parameters.
     *
     * @return The flux and the gradient with respect to the model parameters.
     *
     * @note The params vector contains the following model parameters:
     *     - Centroid x: X-coordinate of the centroid in given image [pixels].
     *     - Centroid y: Y-coordinate of the centroid in given image [pixels].
     *     - Flux: Total flux in the trail [count].
     *     - Length: Length of the trail [pixels].
     *     - Angle: Angle from the +x-axis [radians].
     */
    std::tuple<double, std::vector<double>> computeFluxWithGradient(std::vector<double> const& params) const;

    /**
     * Compute chi-squared at the best-fit flux, and its gradient.
     *
     * The model is linear in flux, so for a fixed centroid, length, and angle
     * the flux that minimizes chi-squared is solved for directly. Fitting the
     * remaining four parameters with this function reaches the same minimum
     * as fitting all five with operator() and gradient().
     *
     * @param params Model parameters, without the flux.
     *
     * @return The chi-squared, its gradient with respect to params, and the
     *     best-fit flux [count].
     *
     * @note The params vector contains the following model parameters:
     *     - Centroid x: X-coordinate of the centroid in given image [pixels].
     *     - Centroid y: Y-coordinate of the centroid in given image [pixels].
     *     - Length: Length of the trail [pixels].
     *     - Angle: Angle from the +x-axis [radians].
     */
    std::tuple<double, std::vector<double>, double> computeProfiledChiSq(
            std::vector<double> const& params) const;

    /**
     * Compute the Fisher information matrix of the model parameters.
     *
     * The matrix is the sum over the pixels used in the fit of the outer
     * product of the model gradient, weighted by the inverse variance. Its
     * inverse is the covariance of the parameters for a fit that reaches the
     * chi-squared minimum, assuming independent Gaussian pixel noise.
     *
     * @param params Model parameters, in the order of operator().
     *
     * @return The 5x5 Fisher matrix, in the same parameter order.
     */
    std::array<std::array<double, 5>, 5> computeFisherMatrix(std::vector<double> const& params) const;

    /// Compute an image for a trail generated from the Veres model.
    std::shared_ptr<ImageF> computeModelImage(std::vector<double> const& params) const;

    /// Return the Gaussian sigma of the model across the trail [pixels].
    double getSigma() const noexcept { return _sigma; }

    /// Return the number of pixels used in the sums over pixels.
    int getNumGoodPixels() const noexcept { return _numGoodPixels; }

private:
    /**
     * Computes the Veres et al. 2012 model for a given pixel located at (x,y).
     *
     * @param[in] x x-coordinate of a pixel in the image [pixels].
     * @param[in] y y-coordinate of a pixel in the image [pixels].
     * @param[in] xc x-coordinate of the trail centroid [pixels].
     * @param[in] yc y-coordinate of the trail centroid [pixels].
     * @param[in] flux Total flux in the trail [count].
     * @param[in] length Length of the trail [pixels].
     * @param[in] theta Angle of the trail from the +x-axis [radians].
     *
     * @return Value of the model for the given parameters.
     */
    double _computeModel(double x, double y, double xc, double yc,
                         double flux, double length, double theta) const noexcept;

    /**
     * Computes the Veres et al. 2012 model and its gradient for a given pixel located at (x,y).
     *
     * @param[in] x x-coordinate of a pixel in the image [pixels].
     * @param[in] y y-coordinate of a pixel in the image [pixels].
     * @param[in] xc x-coordinate of the trail centroid [pixels].
     * @param[in] yc y-coordinate of the trail centroid [pixels].
     * @param[in] flux Total flux in the trail [count].
     * @param[in] length Length of the trail [pixels].
     * @param[in] theta Angle of the trail from the +x-axis [radians].
     *
     * @return Value of the model, and its gradient with respect to xc, yc,
     *     flux, length, and theta.
     */
    std::pair<double, std::array<double, 5>> _computeModelWithGradient(
            double x, double y, double xc, double yc,
            double flux, double length, double theta) const noexcept;

    double _sigma;           // Gaussian sigma of the model across the trail
    lsst::geom::Box2I _bbox; // Data bounding box
    ImageF::Array _data;     // Image array of exposure
    ndarray::Array<double, 2, 2> _weight; // Inverse variance, zero for pixels left out
    int _numGoodPixels;      // Number of pixels with non-zero weight
};

}}}} // lsst::meas::extensions::trailedSources

#endif // LSST_MEAS_EXTENSIONS_TRAILEDSOURCES_VERES_MODEL_H