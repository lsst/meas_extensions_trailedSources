#
# This file is part of meas_extensions_trailedSources.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (http://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#

from astropy.stats import gaussian_sigma_to_fwhm
import numpy as np
import scipy.optimize as sciOpt

from lsst.geom import Point2D, degrees
from lsst.pex.config import Field, ListField

from lsst.meas.base.pluginRegistry import register
from lsst.meas.base import SingleFramePlugin, SingleFramePluginConfig
from lsst.meas.base import FlagHandler, FlagDefinitionList, SafeCentroidExtractor

from ._trailedSources import VeresModel
from .NaivePlugin import SingleFrameNaiveTrailPlugin
from .utils import (getMeasurementCutout, getBadMaskBits, getAxes, getTrailMoments,
                    getFootprintShapeFit, getEndPointFlags, getNearbyMaskFraction)

__all__ = ("SingleFrameVeresTrailConfig", "SingleFrameVeresTrailPlugin")


class SingleFrameVeresTrailConfig(SingleFramePluginConfig):
    """Config class for SingleFrameVeresTrailPlugin
    """

    optimizerMethod = Field(
        doc="Optimizer method for scipy.optimize.minimize",
        dtype=str,
        default="L-BFGS-B"
    )
    badMaskPlanes = ListField(
        doc="Mask planes of pixels to leave out of the fit.",
        dtype=str,
        default=["NO_DATA", "BAD"]
    )
    minEllipticityRatio = Field(
        doc="Only fit sources that are more elliptical than the PSF of the image.",
        dtype=float,
        default=1.0,
        check=lambda x: x >= 0,
    )
    minMajorAxisRatio = Field(
        doc="Also restrict fits to sources that are more extended along their major axis than the PSF.",
        dtype=float,
        default=1.0,
        check=lambda x: x >= 0,
    )
    minMinorAxisRatio = Field(
        doc="Before the fit, skip sources whose second moments have a minor axis below this multiple of the "
            "PSF minor axis. Not applied to sources without a Naive measurement. Skipped sources get "
            "flag_skipped.",
        dtype=float,
        default=0.75,
        check=lambda x: x >= 0,
    )
    maxMinorAxisRatio = Field(
        doc="Before the fit, skip sources whose second moments have a minor axis above this multiple of the "
            "PSF minor axis. Neighbors can widen the moments, so keep this looser than maxFitWidthRatio. "
            "Not applied to sources without a Naive measurement. Skipped sources get flag_skipped.",
        dtype=float,
        default=2.0,
        check=lambda x: x > 0,
    )
    doSkipNegativePeaks = Field(
        doc="Leave out sources with a negative peak in their footprint, such as dipoles. "
        "They will have flag_negativePeak set.",
        dtype=bool,
        default=True,
    )
    skipFlags = ListField(
        doc="Flag fields of records not to measure, such as sky sources. Those records get "
            "flag_excluded.",
        dtype=str,
        default=[],
    )
    maxLengthErrRatio = Field(
        doc="Reject fits whose length uncertainty is larger than this fraction of the length. "
            "Fits with any non-finite uncertainty, or whose fitted model fails the shape cuts, are "
            "always rejected. Rejected fits get flag_rejected.",
        dtype=float,
        default=1.0,
        check=lambda x: x > 0,
    )
    minFluxSignalToNoise = Field(
        doc="Reject fits whose flux divided by its uncertainty is not above this value. Rejected fits get "
            "flag_rejected.",
        dtype=float,
        default=10.0,
        check=lambda x: x >= 0,
    )
    minFitWidthRatio = Field(
        doc="After the fit, reject trails with a measured widthRatio below this multiple of the PSF width. "
            "Rejected fits get flag_rejected.",
        dtype=float,
        default=0.75,
        check=lambda x: x >= 0,
    )
    maxFitWidthRatio = Field(
        doc="After the fit, reject trails with a measured widthRatio above this multiple of the PSF width. "
            "Rejected fits get flag_rejected.",
        dtype=float,
        default=1.4,
        check=lambda x: x > 0,
    )
    nearbyMaskPlanes = ListField(
        doc="Mask planes of the pixels that count toward nearbyMaskFraction. Planes that are not defined "
            "are ignored.",
        dtype=str,
        default=["NO_DATA", "BAD", "INTRP"],
    )
    nearbyMaskDistance = Field(
        doc="Pixels with any of nearbyMaskPlanes set count toward nearbyMaskFraction if they are within this "
            "distance of the trail, measured perpendicular to it, or in line with the trail and within this "
            "distance of an end. In units of the PSF FWHM.",
        dtype=float,
        default=1.5,
        check=lambda x: x >= 0,
    )
    doClearRejectedFits = Field(
        doc="Clear the measured values of fits that are rejected or raise, so that only accepted fits "
            "have values. Set to False to keep them for inspection.",
        dtype=bool,
        default=True,
    )


@register("ext_trailedSources_Veres")
class SingleFrameVeresTrailPlugin(SingleFramePlugin):
    """Veres trailed source characterization plugin.

    Measures the length, angle, flux, centroid, and end points of a trailed
    source using the Veres et al. 2012 model [1]_.

    Parameters
    ----------
    config: `SingleFrameVeresTrailConfig`
        Plugin configuration.
    name: `str`
        Plugin name.
    schema: `lsst.afw.table.Schema`
        Schema for the output catalog.
    metadata: `lsst.daf.base.PropertySet`
        Metadata to be attached to output catalog.

    Notes
    -----
    This plugin is designed to refine the measurements of trail length,
    angle, and end points from `NaivePlugin`, and of flux and centroid from
    previous measurement algorithms. Vereš et al. 2012 [1]_ derive a model for
    the flux in a given image pixel by convolving an axisymmetric Gaussian with
    a line. The model is parameterized by the total flux, trail length, angle
    from the x-axis, and the centroid. The best estimates are computed using a
    chi-squared minimization. The model is linear in flux, so the flux is
    solved for at each step and only the other parameters are fit.

    The model PSF is a Gaussian with the trace radius of the image PSF, so
    the flux misses the PSF wings, like ``base_GaussianFlux`` on a point
    source. Apply aperture corrections with `lsst.meas.base.ApplyApCorrTask`,
    with ``base_GaussianFlux`` as the proxy for this plugin. That correction
    is exact for short trails and over-corrects long trails by a few percent,
    because across a trail only one dimension of the PSF wings is missed.

    A source is fit only if its footprint has no negative peak. The shape cuts
    compare the major and minor axes of second moments to those of the PSF at
    its average position: the source must be more elongated than the PSF
    (``minEllipticityRatio``) and longer (``minMajorAxisRatio``). A source with
    a Naive measurement is fit only if the adaptive moments the Naive
    measurement used pass the shape cuts and are about as wide as the PSF
    (``minMinorAxisRatio``, ``maxMinorAxisRatio``), and the fit starts from the
    Naive centroid, length, and angle. A source without one starts from the
    centroid and shape of its footprint; see
    `~lsst.meas.extensions.trailedSources.utils.getFootprintShapeFit`. The
    ``initialFit`` field records which starting point was used.

    The fit constrains the width of the model to be the PSF width. The width of
    the trail is then measured separately: ``widthRatio`` is the model width,
    as a multiple of the PSF width, that minimizes chi-squared with the fitted
    centroid, length, and angle held fixed.

    The fit leaves out the pixels in ``badMaskPlanes``, so it cannot tell a
    trail from an artifact around those pixels. ``nearbyMaskFraction`` is the
    fraction of the fitted trail with a pixel in ``nearbyMaskPlanes`` directly
    across from it, within ``nearbyMaskDistance``. Pixels in line with the
    trail and within the same distance past its ends add to it. It is close to
    0 for a long trail that crosses a masked column, and close to 1 for an
    artifact along the edge of a masked region. It is not used to reject fits.

    The uncertainties come from the inverse of the Fisher matrix of all five
    parameters at the fit, so each one includes the uncertainty of the
    others. They assume independent Gaussian pixel noise described by the
    variance plane. A converged fit is rejected if it has a non-finite
    uncertainty, a length uncertainty above ``maxLengthErrRatio`` times the
    length, a flux signal-to-noise ratio of ``minFluxSignalToNoise`` or less,
    a measured width outside ``minFitWidthRatio`` to ``maxFitWidthRatio``, or
    if the moments of the fitted model fail the shape cuts. A
    rejected fit gets ``flag_rejected`` and the general failure flag. With
    ``doClearRejectedFits`` (the default), every measured value of a fit that
    is not accepted is cleared: the floating-point fields are NaN, ``npixels``
    is 0, and the end-point flags are not set.

    References
    ----------
    .. [1] Vereš, P., et al. "Improved Asteroid Astrometry and Photometry with
       Trail Fitting" PASP, vol. 124, 2012.

    See also
    --------
    lsst.meas.base.SingleFramePlugin
    """

    ConfigClass = SingleFrameVeresTrailConfig

    @classmethod
    def getExecutionOrder(cls):
        # Needs centroids, shape, flux, and NaivePlugin measurements.
        # Make sure this always runs after NaivePlugin.
        return SingleFrameNaiveTrailPlugin.getExecutionOrder() + 0.1

    def __init__(self, config, name, schema, metadata, logName=None):
        super().__init__(config, name, schema, metadata, logName=logName)

        self.keyXC = schema.addField(
            name + "_centroid_x", type="D", doc="Trail centroid X coordinate.", units="pixel")
        self.keyYC = schema.addField(
            name + "_centroid_y", type="D", doc="Trail centroid Y coordinate.", units="pixel")
        self.keyX0 = schema.addField(name + "_x0", type="D", doc="Trail head X coordinate.", units="pixel")
        self.keyY0 = schema.addField(name + "_y0", type="D", doc="Trail head Y coordinate.", units="pixel")
        self.keyX1 = schema.addField(name + "_x1", type="D", doc="Trail tail X coordinate.", units="pixel")
        self.keyY1 = schema.addField(name + "_y1", type="D", doc="Trail tail Y coordinate.", units="pixel")
        self.keyLength = schema.addField(name + "_length", type="D", doc="Length of trail.", units="pixel")
        self.keyTheta = schema.addField(name + "_angle", type="D", doc="Angle of trail from +x-axis.")
        self.keyFlux = schema.addField(name + "_instFlux", type="D", doc="Trailed source flux.",
                                       units="count")
        self.keyRChiSq = schema.addField(name + "_rChiSq", type="D", doc="Reduced chi-squared of fit")
        self.keyChi2 = schema.addField(name + "_chi2", type="D", doc="Chi-squared of fit")
        self.keyWidthRatio = schema.addField(
            name + "_widthRatio", type="D", doc="Width across the trail, as a multiple of the PSF width.")
        self.keyNearbyMaskFraction = schema.addField(
            name + "_nearbyMaskFraction", type="D",
            doc="Fraction of the trail length that is near bad or interpolated pixels.")
        self.keyNpixels = schema.addField(name + "_npixels", type="I", doc="Number of pixels in the fit")
        self.keyXCErr = schema.addField(
            name + "_centroid_xErr", type="D", doc="Uncertainty of the trail centroid X coordinate.",
            units="pixel")
        self.keyYCErr = schema.addField(
            name + "_centroid_yErr", type="D", doc="Uncertainty of the trail centroid Y coordinate.",
            units="pixel")
        self.keyXYCov = schema.addField(
            name + "_centroid_x_y_Cov", type="D", doc="Covariance of the trail centroid X and Y coordinates.",
            units="pixel^2")
        self.keyLengthErr = schema.addField(name + "_lengthErr", type="D", doc="Uncertainty of length.",
                                            units="pixel")
        self.keyThetaErr = schema.addField(name + "_angleErr", type="D", doc="Uncertainty of angle.",
                                           units="rad")
        self.keyFluxErr = schema.addField(name + "_instFluxErr", type="D", doc="Uncertainty of flux.",
                                          units="count")
        self.keyRa = schema.addField(name + "_ra", type="D", doc="Trail centroid right ascension.",
                                     units="deg")
        self.keyDec = schema.addField(name + "_dec", type="D", doc="Trail centroid declination.", units="deg")
        self.keyRaErr = schema.addField(name + "_raErr", type="D", units="deg",
                                        doc="Trail centroid right ascension error, dRA*cos(Dec).")
        self.keyDecErr = schema.addField(name + "_decErr", type="D", doc="Trail centroid declination error.",
                                         units="deg")
        self.keyRaDecCov = schema.addField(
            name + "_ra_dec_Cov", type="D", units="deg^2",
            doc="Covariance of the trail centroid right ascension (dRA*cos(Dec)) and declination.")
        self.keyInitialFit = schema.addField(
            name + "_initialFit", type="I",
            doc="Starting point of the fit: 0 = not fit, 1 = Naive measurement, 2 = footprint shape.")
        self.keyAlgorithm = schema.addField(
            name + "_algorithmKey", type="I",
            doc="Last trail algorithm the source was evaluated with: 3 = this fit, otherwise the Naive "
                "algorithmKey (1 or 2, or 0 if no trail algorithm ran).")

        flagDefs = FlagDefinitionList()
        self.FAILURE = flagDefs.addFailureFlag("No trailed-sources measured")
        self.NON_CONVERGE = flagDefs.add("flag_nonConvergence", "Optimizer did not converge")
        self.NO_NAIVE = flagDefs.add("flag_noNaive", "Naive measurement contains NaNs; the fit starts "
                                     "from the footprint shape")
        self.SKIPPED = flagDefs.add("flag_skipped", "The source moments fail a cut against the PSF shape "
                                    "(minEllipticityRatio, minMajorAxisRatio, minMinorAxisRatio, "
                                    "maxMinorAxisRatio); not fit")
        self.NEGATIVE_PEAK = flagDefs.add("flag_negativePeak", "The footprint has a negative peak "
                                          "(doSkipNegativePeaks); not fit")
        self.EXCLUDED = flagDefs.add("flag_excluded", "A flag in skipFlags is set; not fit")
        self.REJECTED = flagDefs.add("flag_rejected", "The fit has a non-finite uncertainty, fails "
                                     "maxLengthErrRatio or minFluxSignalToNoise, its measured width is "
                                     "outside minFitWidthRatio to maxFitWidthRatio, or its model fails the "
                                     "shape cuts (minEllipticityRatio, minMajorAxisRatio)")
        self.EDGE = flagDefs.add("flag_edge", "A fitted end point is off the image or on an EDGE pixel")
        self.OFF_IMAGE = flagDefs.add("flag_off_image", "A fitted end point is off the image")
        self.ALGORITHM_FAILED = flagDefs.add("flag_algorithm", "The algorithm in algorithmKey failed, or "
                                             "its result was rejected")
        self.flagHandler = FlagHandler.addFields(schema, name, flagDefs)
        self.skipKeys = [schema.find(flag).key for flag in config.skipFlags]
        # Every floating-point field of this plugin is a measured value.
        self.valueKeys = [item.key for item in schema.extract(name + "_*").values()
                          if item.field.getTypeString() == "D"]

        self.centroidExtractor = SafeCentroidExtractor(schema, name)

    def measure(self, measRecord, exposure):
        """Run the Veres trailed source measurement plugin.

        Parameters
        ----------
        measRecord : `lsst.afw.table.SourceRecord`
            Record describing the object being measured.
        exposure : `lsst.afw.image.Exposure`
            Pixel data to be measured.

        See also
        --------
        lsst.meas.base.SingleFramePlugin.measure
        """
        # Until a fit starts, the last trail algorithm is the Naive one.
        measRecord.set(self.keyAlgorithm, measRecord.get("ext_trailedSources_Naive_algorithmKey"))
        self.flagHandler.setValue(measRecord, self.ALGORITHM_FAILED.number,
                                  measRecord.get("ext_trailedSources_Naive_flag"))
        if any(measRecord.get(key) for key in self.skipKeys):
            self.flagHandler.setValue(measRecord, self.EXCLUDED.number, True)
            self.flagHandler.setValue(measRecord, self.FAILURE.number, True)
            return
        # The fit measures its own centroid and only starts from the slot
        # centroid, so a flagged slot centroid does not flag this plugin.
        xc, yc = self.centroidExtractor(measRecord, self.flagHandler)
        self.flagHandler.setValue(measRecord, self.FAILURE.number, False)
        measRecord.set(self.keyInitialFit, 0)

        # Look at measRecord for Naive measurements
        # ASSUMES NAIVE ALREADY RAN
        flux = measRecord.get("ext_trailedSources_Naive_flux")
        length = measRecord.get("ext_trailedSources_Naive_length")
        theta = measRecord.get("ext_trailedSources_Naive_angle")
        footprint = measRecord.getFootprint()
        if self.config.doSkipNegativePeaks and any(peak.getPeakValue() < 0 for peak in footprint.getPeaks()):
            self.flagHandler.setValue(measRecord, self.NEGATIVE_PEAK.number, True)
            self.flagHandler.setValue(measRecord, self.FAILURE.number, True)
            return
        hasNaive = np.isfinite(flux) and np.isfinite(length) and np.isfinite(theta)
        if hasNaive:
            # The moments the Naive measurement used.
            if measRecord.get("ext_trailedSources_Naive_algorithmKey") == 1:
                moments = [measRecord.get(f"base_SdssShape_{m}") for m in ("xx", "yy", "xy")]
            else:
                moments = measRecord.getShape().getParameterVector()
            if not self._isTrailShape(moments, exposure.getPsf()):
                self.flagHandler.setValue(measRecord, self.SKIPPED.number, True)
                self.flagHandler.setValue(measRecord, self.FAILURE.number, True)
                return
        else:
            self.flagHandler.setValue(measRecord, self.NO_NAIVE.number, True)

        cutout = getMeasurementCutout(measRecord, exposure)
        badMask = getBadMaskBits(cutout.mask, self.config.badMaskPlanes)
        model = VeresModel(cutout, badMask)
        if hasNaive:
            params = np.array([xc, yc, length, theta])
            measRecord.set(self.keyInitialFit, 1)
        else:
            params = np.array(getFootprintShapeFit(footprint, model.sigma))
            measRecord.set(self.keyInitialFit, 2)
        # The fit counts as failed until it is accepted, so that an exception
        # from here on leaves flag_algorithm set.
        measRecord.set(self.keyAlgorithm, 3)
        self.flagHandler.setValue(measRecord, self.ALGORITHM_FAILED.number, True)

        # Do optimization with scipy. The flux is solved for at each step, so
        # only the centroid, length, and angle are fit.
        results = sciOpt.minimize(
            lambda p: model.computeProfiledChiSq(p)[:2], params, method=self.config.optimizerMethod,
            jac=True)

        # Check if optimizer converged
        if not results.success:
            self.flagHandler.setValue(measRecord, self.NON_CONVERGE.number, True)
            self.flagHandler.setValue(measRecord, self.FAILURE.number, True)
            self._clearValues(measRecord)
            return

        # Calculate end points and reduced chi-squared. The model is unchanged
        # by L -> -L and by theta -> theta + pi, so report a positive length
        # and an angle in (-pi/2, pi/2], the range NaivePlugin uses.
        xc_fit, yc_fit, length_fit, theta_fit = results.x
        flux_fit = model.computeProfiledChiSq(results.x)[2]
        length_fit = np.abs(length_fit)
        theta_fit = np.pi/2 - (np.pi/2 - theta_fit) % np.pi
        a = length_fit/2
        x0_fit = xc_fit - a * np.cos(theta_fit)
        y0_fit = yc_fit - a * np.sin(theta_fit)
        x1_fit = xc_fit + a * np.cos(theta_fit)
        y1_fit = yc_fit + a * np.sin(theta_fit)
        rChiSq = results.fun / (model.numGoodPixels - 5)
        params = [xc_fit, yc_fit, flux_fit, length_fit, theta_fit]
        cov = _invertFisher(np.array(model.computeFisherMatrix(params)))
        xcErr, ycErr, fluxErr, lengthErr, thetaErr = np.sqrt(np.diag(cov))

        # Set keys
        measRecord.set(self.keyXC, xc_fit)
        measRecord.set(self.keyYC, yc_fit)
        measRecord.set(self.keyX0, x0_fit)
        measRecord.set(self.keyY0, y0_fit)
        measRecord.set(self.keyX1, x1_fit)
        measRecord.set(self.keyY1, y1_fit)
        measRecord.set(self.keyFlux, flux_fit)
        measRecord.set(self.keyLength, length_fit)
        measRecord.set(self.keyTheta, theta_fit)
        measRecord.set(self.keyRChiSq, rChiSq)
        measRecord.set(self.keyChi2, results.fun)
        widthRatio = self._measureWidthRatio(cutout, badMask, results.x)
        measRecord.set(self.keyWidthRatio, widthRatio)
        nearbyMaskFraction = getNearbyMaskFraction(
            exposure.mask, getBadMaskBits(exposure.mask, self.config.nearbyMaskPlanes),
            x0_fit, y0_fit, x1_fit, y1_fit,
            self.config.nearbyMaskDistance*gaussian_sigma_to_fwhm*model.sigma)
        measRecord.set(self.keyNearbyMaskFraction, nearbyMaskFraction)
        measRecord.set(self.keyNpixels, model.numGoodPixels)
        measRecord.set(self.keyXCErr, xcErr)
        measRecord.set(self.keyYCErr, ycErr)
        measRecord.set(self.keyXYCov, cov[0, 1])
        measRecord.set(self.keyFluxErr, fluxErr)
        measRecord.set(self.keyLengthErr, lengthErr)
        measRecord.set(self.keyThetaErr, thetaErr)

        wcs = exposure.getWcs()
        if wcs is not None:
            center = Point2D(xc_fit, yc_fit)
            sky = wcs.pixelToSky(center)
            jacobian = wcs.linearizePixelToSky(center, degrees).getLinear().getMatrix()
            skyCov = jacobian @ cov[:2, :2] @ jacobian.T
            measRecord.set(self.keyRa, sky.getRa().asDegrees())
            measRecord.set(self.keyDec, sky.getDec().asDegrees())
            measRecord.set(self.keyRaErr, np.sqrt(skyCov[0, 0]))
            measRecord.set(self.keyDecErr, np.sqrt(skyCov[1, 1]))
            measRecord.set(self.keyRaDecCov, skyCov[0, 1])

        edge, offImage = getEndPointFlags(exposure, x0_fit, y0_fit, x1_fit, y1_fit)
        self.flagHandler.setValue(measRecord, self.EDGE.number, edge)
        self.flagHandler.setValue(measRecord, self.OFF_IMAGE.number, offImage)

        errors = [xcErr, ycErr, fluxErr, lengthErr, thetaErr]
        modelMoments = getTrailMoments(length_fit, theta_fit, model.sigma)
        if (not np.all(np.isfinite(errors)) or lengthErr > self.config.maxLengthErrRatio*length_fit
                or flux_fit <= self.config.minFluxSignalToNoise*fluxErr
                or not self.config.minFitWidthRatio <= widthRatio <= self.config.maxFitWidthRatio
                or not self._isTrailShape(modelMoments, exposure.getPsf(), checkMinorAxis=False)):
            self.flagHandler.setValue(measRecord, self.REJECTED.number, True)
            self.flagHandler.setValue(measRecord, self.FAILURE.number, True)
            if self.config.doClearRejectedFits:
                self._clearValues(measRecord)
        else:
            self.flagHandler.setValue(measRecord, self.ALGORITHM_FAILED.number, False)

    @staticmethod
    def _measureWidthRatio(cutout, badMask, params):
        """Measure the width of a fitted trail.

        Parameters
        ----------
        cutout : `lsst.afw.image.ExposureF`
            Pixels to fit.
        badMask : `int`
            Mask bits of pixels to leave out.
        params : `numpy.ndarray`
            Fitted centroid x, centroid y, length, and angle, which are held
            fixed.

        Returns
        -------
        widthRatio : `float`
            Width of the best-fit model as a multiple of the PSF width, between
            0.2 and 10.
        """
        def chiSq(logRatio):
            return VeresModel(cutout, badMask, np.exp(logRatio)).computeProfiledChiSq(params)[0]

        result = sciOpt.minimize_scalar(chiSq, bounds=(np.log(0.2), np.log(10.0)), method="bounded",
                                        options={"xatol": 0.01})
        return np.exp(result.x)

    def _clearValues(self, measRecord):
        """Clear the measured values of a fit.

        Parameters
        ----------
        measRecord : `lsst.afw.table.SourceRecord`
            Record whose values are set to NaN, with ``npixels`` 0 and the
            end-point flags not set.
        """
        for key in self.valueKeys:
            measRecord.set(key, np.nan)
        measRecord.set(self.keyNpixels, 0)
        self.flagHandler.setValue(measRecord, self.EDGE.number, False)
        self.flagHandler.setValue(measRecord, self.OFF_IMAGE.number, False)

    def _isTrailShape(self, moments, psf, checkMinorAxis=True):
        """Return whether second moments pass the shape cuts against the PSF.

        Parameters
        ----------
        moments : `list` [`float`]
            Ixx, Iyy, Ixy of the source [pixels^2].
        psf : `lsst.afw.detection.Psf`
            PSF of the exposure.
        checkMinorAxis : `bool`, optional
            Whether to apply the minor axis cuts. The fitted model always has
            the width of the PSF, so they do not apply to its moments.

        Returns
        -------
        isTrail : `bool`
            Whether the moments pass the shape cuts.
        """
        psfShape = psf.computeShape(psf.getAveragePosition())
        psfMajor, psfMinor = getAxes(psfShape.getIxx(), psfShape.getIyy(), psfShape.getIxy())
        major, minor = getAxes(*moments)
        # The ellipticity cut major/minor >= ratio*psfMajor/psfMinor is
        # multiplied out, so that a minor axis of zero passes it.
        return (major*psfMinor >= self.config.minEllipticityRatio*psfMajor*minor
                and major >= self.config.minMajorAxisRatio*psfMajor
                and (not checkMinorAxis or (self.config.minMinorAxisRatio*psfMinor <= minor
                                            <= self.config.maxMinorAxisRatio*psfMinor)))

    def fail(self, measRecord, error=None):
        """Record failure

        See also
        --------
        lsst.meas.base.SingleFramePlugin.fail
        """
        if self.config.doClearRejectedFits:
            self._clearValues(measRecord)
        if error is None:
            self.flagHandler.handleFailure(measRecord)
        else:
            self.flagHandler.handleFailure(measRecord, error.cpp)


def _invertFisher(fisher):
    """Return the covariance matrix from a Fisher matrix.

    Parameters
    ----------
    fisher : `numpy.ndarray`
        Fisher matrix.

    Returns
    -------
    covariance : `numpy.ndarray`
        Inverse of ``fisher``, or all NaN if it cannot be inverted or its
        inverse has a variance that is not positive.
    """
    nan = np.full(fisher.shape, np.nan)
    if not np.all(np.isfinite(fisher)):
        return nan
    try:
        covariance = np.linalg.inv(fisher)
    except np.linalg.LinAlgError:
        return nan
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) <= 0):
        return nan
    return covariance
