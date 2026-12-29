// -*- LSST-C++ -*-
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

#include <cmath>

#include "lsst/geom.h"
#include "lsst/afw/image.h"
#include "lsst/afw/detection.h"
#include "lsst/meas/extensions/trailedSources/VeresModel.h"

namespace lsst {
namespace meas {
namespace extensions {
namespace trailedSources {

using ImageF = afw::image::Image<float>;
using ExposureF = afw::image::Exposure<float>;
using std::sin, std::cos, std::sqrt, std::exp, std::erf;

VeresModel::VeresModel(
    ExposureF const& data,
    afw::image::MaskPixel badMask,
    double widthRatio
) : _sigma(widthRatio * data.getPsf()->computeShape(data.getPsf()->getAveragePosition()).getTraceRadius()),
    _bbox(data.getBBox()),
    _data(data.getMaskedImage().getImage()->getArray()),
    _weight(ndarray::allocate(_bbox.getHeight(), _bbox.getWidth())),
    _numGoodPixels(0) {
    auto const variance = data.getMaskedImage().getVariance()->getArray();
    auto const mask = data.getMaskedImage().getMask()->getArray();
    for (int yIndex = 0; yIndex < _bbox.getHeight(); ++yIndex) {
        for (int xIndex = 0; xIndex < _bbox.getWidth(); ++xIndex) {
            double var = variance[yIndex][xIndex];
            bool isGood = std::isfinite(_data[yIndex][xIndex]) && std::isfinite(var) && var > 0.0 &&
                          (mask[yIndex][xIndex] & badMask) == 0;
            _weight[yIndex][xIndex] = isGood ? 1.0/var : 0.0;
            if (isGood) {
                ++_numGoodPixels;
            }
        }
    }
}

double VeresModel::operator()(std::vector<double> const& params) const {

    double xc = params[0];     // Centroid x
    double yc = params[1];     // Centroid y
    double flux = params[2];   // Flux
    double length = params[3]; // Trail length
    double theta = params[4];  // Angle from +x-axis

    // Compute model image and chi-squared
    double chiSq = 0.0;
    // Loop is adapted from lsst::afw::detection::Psf::computeKernelImage()
    for (int yIndex = 0, yp = _bbox.getBeginY(); yIndex < _bbox.getHeight(); ++yIndex, ++yp) {
        ImageF::Array::Reference dataRow = _data[yIndex];
        auto weightRow = _weight[yIndex];
        for (int xIndex = 0, xp = _bbox.getBeginX(); xIndex < _bbox.getWidth(); ++xIndex, ++xp) {
            double weight = weightRow[xIndex];
            if (weight == 0.0) {
                continue;
            }
            double model = _computeModel(xp,yp,xc,yc,flux,length,theta);
            double diff = dataRow[xIndex] - model;
            chiSq += diff*diff*weight;
        }
    }

    return chiSq;
}

std::vector<double> VeresModel::gradient(std::vector<double> const& params) const {

    double xc = params[0];     // Centroid x
    double yc = params[1];     // Centroid y
    double flux = params[2];   // Flux
    double length = params[3]; // Trail length
    double theta = params[4];  // Angle from +x-axis

    // Compute gradients of the model and of chi-squared
    std::vector<double> gradChiSq = {0.0,0.0,0.0,0.0,0.0};
    for (int yIndex = 0, yp = _bbox.getBeginY(); yIndex < _bbox.getHeight(); ++yIndex, ++yp) {
        ImageF::Array::Reference dataRow = _data[yIndex];
        auto weightRow = _weight[yIndex];
        for (int xIndex = 0, xp = _bbox.getBeginX(); xIndex < _bbox.getWidth(); ++xIndex, ++xp) {
            double weight = weightRow[xIndex];
            if (weight == 0.0) {
                continue;
            }
            auto [model, gradModel] = _computeModelWithGradient(xp,yp,xc,yc,flux,length,theta);
            double gradDiff = -2.0 * (dataRow[xIndex] - model) * weight;
            for (int k=0; k<5; ++k) {
                gradChiSq[k] += gradModel[k] * gradDiff;
            }
        }
    }
    return gradChiSq;
}

std::tuple<double, std::vector<double>> VeresModel::computeFluxWithGradient(std::vector<double> const& params) const {

    double xc = params[0];     // Centroid x
    double yc = params[1];     // Centroid y
    // double flux = params[2];   // Flux (in this case, always 1)
    double length = params[3]; // Trail length
    double theta = params[4];  // Angle from +x-axis

    // Compute the flux and gradient wrt the other model parameters
    double m2 = 0.0;  // sum_i model_i*model_i
    double md = 0.0;  // sum_i model_i*data_i
    std::vector<double> gradmd = {0.0, 0.0, 0.0, 0.0, 0.0};  // sum_i (gradModel_(i,k)*data_i)
    std::vector<double> gradmm = {0.0, 0.0, 0.0, 0.0, 0.0};  // sum_i (gradModel_(i,k)*model_i)
    for (int yIndex = 0, yp = _bbox.getBeginY(); yIndex < _bbox.getHeight(); ++yIndex, ++yp) {
        ImageF::Array::Reference dataRow = _data[yIndex];
        auto weightRow = _weight[yIndex];
        for (int xIndex = 0, xp = _bbox.getBeginX(); xIndex < _bbox.getWidth(); ++xIndex, ++xp) {
            // The flux is unweighted, but uses the same pixels as the fits.
            if (weightRow[xIndex] == 0.0) {
                continue;
            }
            double data = dataRow[xIndex];
            auto [model, gradModel] = _computeModelWithGradient(xp, yp, xc, yc, 1.0, length, theta);
            m2 += model*model;
            md += model*dataRow[xIndex];
            for (int k=0; k<5; ++k) {
                gradmd[k] += gradModel[k] * data;
                gradmm[k] += gradModel[k] * model;
            }
        }
    }
    double flux = md / m2;
    std::vector<double> gradFlux = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k=0; k<5; ++k) {
        gradFlux[k] = (gradmd[k] - 2.0*flux*gradmm[k]) / m2;
    }
    gradFlux[2] = 0.0;  // Make dfluxdflux = 0
    std::tuple<double, std::vector<double>> results = std::make_tuple(flux, gradFlux);
    return results;
}

std::tuple<double, std::vector<double>, double> VeresModel::computeProfiledChiSq(
        std::vector<double> const& params) const {

    double xc = params[0];     // Centroid x
    double yc = params[1];     // Centroid y
    double length = params[2]; // Trail length
    double theta = params[3];  // Angle from +x-axis

    // Positions of xc, yc, length, and theta in the five-parameter gradient
    std::array<int, 4> const FULL_INDEX = {0, 1, 3, 4};

    // Variance-weighted sums over pixels i of data d, unit-flux model u, and
    // its partial derivatives u_k.
    double dd = 0.0;  // sum_i d_i*d_i/var_i
    double ud = 0.0;  // sum_i u_i*d_i/var_i
    double uu = 0.0;  // sum_i u_i*u_i/var_i
    std::array<double, 4> gradUd = {0.0, 0.0, 0.0, 0.0};  // sum_i u_(i,k)*d_i/var_i
    std::array<double, 4> gradUu = {0.0, 0.0, 0.0, 0.0};  // sum_i u_(i,k)*u_i/var_i
    for (int yIndex = 0, yp = _bbox.getBeginY(); yIndex < _bbox.getHeight(); ++yIndex, ++yp) {
        ImageF::Array::Reference dataRow = _data[yIndex];
        auto weightRow = _weight[yIndex];
        for (int xIndex = 0, xp = _bbox.getBeginX(); xIndex < _bbox.getWidth(); ++xIndex, ++xp) {
            double weight = weightRow[xIndex];
            if (weight == 0.0) {
                continue;
            }
            double data = dataRow[xIndex];
            auto [model, gradModel] = _computeModelWithGradient(xp, yp, xc, yc, 1.0, length, theta);
            dd += data*data*weight;
            ud += model*data*weight;
            uu += model*model*weight;
            for (int k = 0; k < 4; ++k) {
                gradUd[k] += gradModel[FULL_INDEX[k]]*data*weight;
                gradUu[k] += gradModel[FULL_INDEX[k]]*model*weight;
            }
        }
    }

    // Chi-squared is stationary in flux at the best-fit flux, so its gradient
    // is the partial derivative with the flux held there.
    double flux = ud/uu;
    double chiSq = dd - flux*ud;
    std::vector<double> gradChiSq = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 4; ++k) {
        gradChiSq[k] = -2.0*flux*(gradUd[k] - flux*gradUu[k]);
    }
    return std::make_tuple(chiSq, gradChiSq, flux);
}

std::array<std::array<double, 5>, 5> VeresModel::computeFisherMatrix(
        std::vector<double> const& params) const {

    double xc = params[0];     // Centroid x
    double yc = params[1];     // Centroid y
    double flux = params[2];   // Flux
    double length = params[3]; // Trail length
    double theta = params[4];  // Angle from +x-axis

    std::array<std::array<double, 5>, 5> fisher = {};
    for (int yIndex = 0, yp = _bbox.getBeginY(); yIndex < _bbox.getHeight(); ++yIndex, ++yp) {
        auto weightRow = _weight[yIndex];
        for (int xIndex = 0, xp = _bbox.getBeginX(); xIndex < _bbox.getWidth(); ++xIndex, ++xp) {
            double weight = weightRow[xIndex];
            if (weight == 0.0) {
                continue;
            }
            std::array<double, 5> gradModel =
                _computeModelWithGradient(xp, yp, xc, yc, flux, length, theta).second;
            for (int i = 0; i < 5; ++i) {
                for (int j = i; j < 5; ++j) {
                    fisher[i][j] += weight*gradModel[i]*gradModel[j];
                }
            }
        }
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < i; ++j) {
            fisher[i][j] = fisher[j][i];
        }
    }
    return fisher;
}

std::shared_ptr<ImageF> VeresModel::computeModelImage(std::vector<double> const& params) const {
    double xc = params[0];     // Centroid x
    double yc = params[1];     // Centroid y
    double flux = params[2];   // Flux
    double length = params[3]; // Trail length
    double theta = params[4];  // Angle from +x-axis

    // Loop is adapted from lsst::afw::detection::GaussianPsf::doComputeKernelImage()
    std::shared_ptr<ImageF> image(new ImageF(_bbox));
    ImageF::Array array = image->getArray();
    for (int yIndex = 0, yp = _bbox.getBeginY(); yIndex < _bbox.getHeight(); ++yIndex, ++yp) {
        ImageF::Array::Reference row = array[yIndex];
        for (int xIndex = 0, xp = _bbox.getBeginX(); xIndex < _bbox.getWidth(); ++xIndex, ++xp) {
            row[xIndex] = _computeModel(xp,yp,xc,yc,flux,length,theta);
        }
    }
    return image;
}

double VeresModel::_computeModel(double x, double y, double xc, double yc,
                                 double flux, double length, double theta) const noexcept {
    double xp = (x-xc)*cos(theta) + (y-yc)*sin(theta);
    double yp = (x-xc)*sin(theta) - (y-yc)*cos(theta);
    double A = exp(-0.5 * yp*yp / (_sigma*_sigma));
    double B = erf((xp+length/2) / (sqrt(2.0) * _sigma));
    double C = erf((xp-length/2) / (sqrt(2.0) * _sigma));
    return flux * A * (B - C) / (length * 2 * sqrt(2.0 * geom::PI) * _sigma);
}

std::pair<double, std::array<double, 5>> VeresModel::_computeModelWithGradient(
        double x, double y, double xc, double yc,
        double flux, double length, double theta) const noexcept {
    double xp = (x-xc)*cos(theta) + (y-yc)*sin(theta);
    double yp = (x-xc)*sin(theta) - (y-yc)*cos(theta);

    // Duplicated quantities
    double flux2L = flux/(2.0*length);
    double ypSq = yp*yp;
    double sqrt2 = sqrt(2.0);
    double sqrt2Pi = sqrt(2.0*geom::PI);
    double sigmaSq = _sigma*_sigma;
    double sigmaSq8 = sigmaSq * 8.0;
    double eypSq =  exp(-ypSq/(2.0*sigmaSq));
    double lengthPlus = length+2.0*xp;
    double lengthMinus= length-2.0*xp;
    double erfPlus = erf(lengthPlus/(2.0*sqrt2*_sigma));
    double erfMinus = erf(lengthMinus/(2.0*sqrt2*_sigma));
    double expPlus = exp(-lengthPlus*lengthPlus/sigmaSq8);
    double expMinus = exp(-lengthMinus*lengthMinus/sigmaSq8);

    // Compute partials wrt the transformed coordinates
    double dfdxp = flux2L/(geom::PI*sigmaSq)*eypSq*(expPlus - expMinus);
    double dfdyp = -flux2L*yp/(sqrt2Pi*_sigma*sigmaSq)*eypSq*(erfMinus+erfPlus);

    // Use the chain rule to get partials wrt the centroid and rotation angle
    double dxpdxc = -cos(theta);
    double dxpdyc = -sin(theta);
    double dxpdTheta = -yp;
    double dypdxc = -sin(theta);
    double dypdyc = cos(theta);
    double dypdTheta = xp;
    double dfdxc = dfdxp*dxpdxc + dfdyp*dypdxc;
    double dfdyc = dfdxp*dxpdyc + dfdyp*dypdyc;
    double dfdTheta = dfdxp*dxpdTheta + dfdyp*dypdTheta;

    double dfdFlux = eypSq*(erfPlus + erfMinus)/(2.0*length*sqrt2Pi*_sigma); // dfdFlux = f / flux

    double dfdLength = flux2L/(length*sqrt2Pi*_sigma)*eypSq*(length/(sqrt2Pi*_sigma)*
        (expMinus + expPlus) - erfMinus - erfPlus);

    std::array<double, 5> gradModel = {dfdxc, dfdyc, dfdFlux, dfdLength, dfdTheta};
    return std::make_pair(flux*dfdFlux, gradModel);
}

}}}} // lsst::meas::extensions::trailedSources
