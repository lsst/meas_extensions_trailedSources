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

import numpy as np
import scipy.optimize
from scipy.special import erf
import unittest
import unittest.mock
import lsst.utils.tests
import lsst.meas.extensions.trailedSources
from scipy.optimize import check_grad
import lsst.afw.detection as afwDetection
import lsst.afw.geom as afwGeom
import lsst.afw.table as afwTable
from lsst.meas.base.tests import AlgorithmTestCase
from lsst.meas.extensions.trailedSources import SingleFrameNaiveTrailPlugin
from lsst.meas.extensions.trailedSources import VeresModel
from lsst.meas.extensions.trailedSources.utils import (getMeasurementCutout, getAxes, getEndPointFlags,
                                                       getFootprintShapeFit, getNearbyMaskFraction,
                                                       getTrailMoments)
from lsst.utils.tests import classParameters
try:
    import lsst.meas.extensions.shapeHSM  # noqa: F401
    HAS_HSM = True
except ImportError:
    HAS_HSM = False


# Trailed-source length, angle, and centroid.
rng = np.random.default_rng(432)
nTrails = 50
Ls = rng.uniform(2, 20, nTrails)
thetas = rng.uniform(0, 2*np.pi, nTrails)
xcs = rng.uniform(0, 100, nTrails)
ycs = rng.uniform(0, 100, nTrails)


class TrailedSource:
    """Holds a set of true trail parameters.
    """

    def __init__(self, instFlux, length, angle, xc, yc):
        self.instFlux = instFlux
        self.length = length
        self.angle = angle
        self.center = lsst.geom.Point2D(xc, yc)
        self.x0 = xc - length/2 * np.cos(angle)
        self.y0 = yc - length/2 * np.sin(angle)
        self.x1 = xc + length/2 * np.cos(angle)
        self.y1 = yc + length/2 * np.sin(angle)


# "Extend" meas.base.tests.TestDataset
class TrailedTestDataset(lsst.meas.base.tests.TestDataset):
    """A dataset for testing trailed source measurements.
    Given a `TrailedSource`, construct a record of the true values and an
    Exposure.
    """

    def __init__(self, bbox, threshold=10.0, exposure=None, **kwds):
        super().__init__(bbox, threshold, exposure, **kwds)

    def addTrailedSource(self, trail):
        """Add a trailed source to the simulation.
        'Re-implemented' version of
        `lsst.meas.base.tests.TestDataset.addSource`. Numerically integrates a
        Gaussian PSF over a line to obtain am image of a trailed source.
        """

        record = self.catalog.addNew()
        record.set(self.keys["centroid"], trail.center)
        rng = np.random.default_rng(32)
        covariance = rng.normal(0, 0.1, 4).reshape(2, 2)
        covariance[0, 1] = covariance[1, 0]
        record.set(self.keys["centroid_sigma"], covariance.astype(np.float32))
        record.set(self.keys["shape"], self.psfShape)
        record.set(self.keys["isStar"], False)

        # Sum the psf at each
        numIter = int(10*trail.length)
        xp = np.linspace(trail.x0, trail.x1, num=numIter)
        yp = np.linspace(trail.y0, trail.y1, num=numIter)
        for (x, y) in zip(xp, yp):
            pt = lsst.geom.Point2D(x, y)
            im = self.drawGaussian(self.exposure.getBBox(), trail.instFlux,
                                   lsst.afw.geom.Ellipse(self.psfShape, pt))
            self.exposure.getMaskedImage().getImage().getArray()[:, :] += im.getArray()

        totFlux = self.exposure.image.array.sum()
        self.exposure.image.array /= totFlux
        self.exposure.image.array *= trail.instFlux

        record.set(self.keys["instFlux"], trail.instFlux)
        self._installFootprint(record, self.exposure.getImage())

        return record, self.exposure.getImage()


@unittest.skipUnless(HAS_HSM, "lsst.meas.extensions.shapeHSM not available")
class TrailedSourcesFailuresTestCase(AlgorithmTestCase, lsst.utils.tests.TestCase):
    """Tests of various failure modes of the trailed source plugin.
    """
    def setUp(self):
        self.center = lsst.geom.Point2D(50.1, 49.8)
        self.bbox = lsst.geom.Box2I(lsst.geom.Point2I(-20, -30),
                                    lsst.geom.Extent2I(140, 160))
        self.dataset = TrailedTestDataset(self.bbox)
        self.trail = TrailedSource(100000.0, 20, .5, 40, 40)
        self.dataset.addTrailedSource(self.trail)
        # So that the tests are consistent about output field names.
        self.name = "trailedSource"

    def _setupPlugin(self, plugins=None):
        """Return a prepared trailed source plugin, catalog, and exposure for
        use with mocked failures. Runs both base_SdssShape and
        ext_shapeHSM_HsmSourceMoments, with HSM as the shape slot so the
        NaivePlugin's SDSS-to-HSM fallback path can be exercised.
        """
        hsmPlugin = "ext_shapeHSM_HsmSourceMoments"
        schema = TrailedTestDataset.makeMinimalSchema()
        dependencies = ["base_SdssCentroid", "base_SdssShape"]
        dependencies += plugins if plugins is not None else []
        config = self.makeSingleFrameMeasurementConfig(plugin=hsmPlugin,
                                                       dependencies=dependencies)
        config.slots.shape = hsmPlugin
        config.slots.centroid = "base_SdssCentroid"
        trailedPlugin = SingleFrameNaiveTrailPlugin(SingleFrameNaiveTrailPlugin.ConfigClass(),
                                                    self.name,
                                                    schema,
                                                    None)
        task = self.makeSingleFrameMeasurementTask(
            plugin=hsmPlugin,
            dependencies=dependencies,
            config=config,
            schema=schema
        )
        exposure, catalog = self.dataset.realize(10.0, task.schema, randomSeed=0)
        task.run(catalog, exposure)
        return trailedPlugin, catalog, exposure

    def testShapeFlag(self):
        """Test that the correct trailed source flags get set if both shape
        measurements fail.
        """
        trailedPlugin, catalog, exposure = self._setupPlugin()
        catalog["base_SdssShape_flag"] = True
        catalog["ext_shapeHSM_HsmSourceMoments_flag"] = True
        trailedPlugin.measure(catalog[0], exposure)
        self.assertTrue(catalog[0][f"{self.name}_flag"])
        self.assertTrue(catalog[0][f"{self.name}_flag_shape"])
        self.assertEqual(catalog[0][f"{self.name}_algorithmKey"], 0)

    def testHsmShapeFallback(self):
        """Test that NaivePlugin falls back to the shape slot (HSM) when SDSS
        shape fails but HSM succeeds.
        """
        trailedPlugin, catalog, exposure = self._setupPlugin()

        # Simulate SDSS shape failure; HSM shape slot remains valid.
        catalog["base_SdssShape_flag"] = True
        trailedPlugin.measure(catalog[0], exposure)

        # Plugin should succeed using HSM moments.
        self.assertFalse(catalog[0][f"{self.name}_flag"])
        self.assertFalse(catalog[0][f"{self.name}_flag_shape"])

        length = catalog[0].get(f"{self.name}_length")
        self.assertTrue(np.isfinite(length))
        self.assertGreater(length, 0)
        self.assertEqual(catalog[0].get(f"{self.name}_algorithmKey"), 2)

    def testBothShapesFail(self):
        """Test that NaivePlugin sets failure flags when both SDSS shape and
        the HSM shape slot fail.
        """
        trailedPlugin, catalog, exposure = self._setupPlugin()

        # Simulate failure of both shape measurements.
        catalog["base_SdssShape_flag"] = True
        catalog["ext_shapeHSM_HsmSourceMoments_flag"] = True
        trailedPlugin.measure(catalog[0], exposure)

        self.assertTrue(catalog[0][f"{self.name}_flag"])
        self.assertTrue(catalog[0][f"{self.name}_flag_shape"])
        self.assertEqual(catalog[0][f"{self.name}_algorithmKey"], 0)


# Following from meas_base/test_NaiveCentroid.py
# Taken from NaiveCentroidTestCase
@classParameters(length=Ls, theta=thetas, xc=xcs, yc=ycs)
class TrailedSourcesTestCase(AlgorithmTestCase, lsst.utils.tests.TestCase):

    def setUp(self):
        self.center = lsst.geom.Point2D(50.1, 49.8)
        self.bbox = lsst.geom.Box2I(lsst.geom.Point2I(-20, -30),
                                    lsst.geom.Extent2I(140, 160))
        self.dataset = TrailedTestDataset(self.bbox)

        self.trail = TrailedSource(100000.0, self.length, self.theta, self.xc, self.yc)
        self.dataset.addTrailedSource(self.trail)

    @staticmethod
    def transformMoments(Ixx, Iyy, Ixy):
        """Transform second-moments to semi-major and minor axis.
        """
        xmy = Ixx - Iyy
        xpy = Ixx + Iyy
        xmy2 = xmy*xmy
        xy2 = Ixy*Ixy
        a2 = 0.5 * (xpy + np.sqrt(xmy2 + 4.0*xy2))
        b2 = 0.5 * (xpy - np.sqrt(xmy2 + 4.0*xy2))
        return a2, b2

    @staticmethod
    def f_length(x):
        return SingleFrameNaiveTrailPlugin.findLength(*x)[0]

    @staticmethod
    def g_length(x):
        return SingleFrameNaiveTrailPlugin.findLength(*x)[1]

    @staticmethod
    def f_flux(x, model):
        return model.computeFluxWithGradient(x)[0]

    @staticmethod
    def g_flux(x, model):
        return model.computeFluxWithGradient(x)[1]

    @staticmethod
    def central_difference(func, x, *args, h=1e-8):
        result = np.zeros(len(x))
        for i in range(len(x)):
            xp = x.copy()
            xp[i] += h
            fp = func(xp, *args)

            xm = x.copy()
            xm[i] -= h
            fm = func(xm, *args)
            result[i] = (fp - fm) / (2*h)

        return result

    def makeTrailedSourceMeasurementTask(self, plugin=None, dependencies=(),
                                         config=None, schema=None, algMetadata=None):
        """Set up a measurement task for a trailed source plugin.
        """

        config = self.makeSingleFrameMeasurementConfig(plugin=plugin,
                                                       dependencies=dependencies)

        # Make sure the shape slot is base_SdssShape
        config.slots.shape = "base_SdssShape"
        return self.makeSingleFrameMeasurementTask(plugin=plugin,
                                                   dependencies=dependencies,
                                                   config=config, schema=schema,
                                                   algMetadata=algMetadata)

    def testNaivePlugin(self):
        """Test the NaivePlugin measurements.
        Given a `TrailedTestDataset`, run the NaivePlugin measurement and
        compare the measured parameters to the true values.
        """

        # Set up and run Naive measurement.
        task = self.makeTrailedSourceMeasurementTask(
            plugin="ext_trailedSources_Naive",
            dependencies=("base_SdssCentroid", "base_SdssShape")
        )
        exposure, catalog = self.dataset.realize(10.0, task.schema, randomSeed=0)
        task.run(catalog, exposure)
        record = catalog[0]

        # Check the RA and Dec measurements
        wcs = exposure.getWcs()
        spt = wcs.pixelToSky(self.center)
        ra_true = spt.getRa().asDegrees()
        dec_true = spt.getDec().asDegrees()
        ra_meas = record.get("ext_trailedSources_Naive_ra")
        dec_meas = record.get("ext_trailedSources_Naive_dec")
        self.assertFloatsAlmostEqual(ra_true, ra_meas, atol=None, rtol=0.01)
        self.assertFloatsAlmostEqual(dec_true, dec_meas, atol=None, rtol=0.01)

        # Check that root finder converged
        converged = record.get("ext_trailedSources_Naive_flag_noConverge")
        self.assertFalse(converged)

        # Compare true with measured length, angle, and flux.
        # Accuracy is dependent on the second-moments measurements, so the
        # rtol values are simply rough upper bounds.
        length = record.get("ext_trailedSources_Naive_length")
        theta = record.get("ext_trailedSources_Naive_angle")
        flux = record.get("ext_trailedSources_Naive_flux")
        self.assertFloatsAlmostEqual(length, self.trail.length, atol=None, rtol=0.1)
        self.assertFloatsAlmostEqual(theta % np.pi, self.trail.angle % np.pi,
                                     atol=np.arctan(1/length), rtol=None)
        self.assertFloatsAlmostEqual(flux, self.trail.instFlux, atol=None, rtol=0.1)

        # Test function gradients versus finite difference derivatives
        # Do length first
        Ixx, Iyy, Ixy = record.getShape().getParameterVector()
        a2, b2 = self.transformMoments(Ixx, Iyy, Ixy)
        self.assertLessEqual(check_grad(self.f_length, self.g_length, [a2, b2]), 1e-6)

        # Now flux gradient
        xc = record.get("base_SdssShape_x")
        yc = record.get("base_SdssShape_y")
        params = np.array([xc, yc, 1.0, length, theta])
        cutout = getMeasurementCutout(record, exposure)
        model = VeresModel(cutout)
        gradNum = self.central_difference(self.f_flux, params, model, h=9e-5)
        gradMax = np.max(np.abs(gradNum - self.g_flux(params, model)))
        self.assertLessEqual(gradMax, 1e-5)

        # Check test setup
        self.assertNotEqual(length, self.trail.length)
        self.assertNotEqual(theta, self.trail.angle)

        # Make sure measurement flag is False
        self.assertFalse(record.get("ext_trailedSources_Naive_flag"))

        # Check algorithmKey is set
        self.assertEqual(record.get("ext_trailedSources_Naive_algorithmKey"), 1)

    def testVeresPlugin(self):
        """Test the VeresPlugin measurements.
        Given a `TrailedTestDataset`, run the VeresPlugin measurement and
        compare the measured parameters to the true values.
        """

        # Set up and run Veres measurement. Fit the short trails too, which
        # the shape cuts would skip.
        config = self.makeSingleFrameMeasurementConfig(
            plugin="ext_trailedSources_Veres",
            dependencies=("base_SdssCentroid", "base_SdssShape", "ext_trailedSources_Naive"))
        config.slots.shape = "base_SdssShape"
        config.plugins["ext_trailedSources_Veres"].minEllipticityRatio = 0.0
        config.plugins["ext_trailedSources_Veres"].minMajorAxisRatio = 0.0
        task = self.makeSingleFrameMeasurementTask(config=config)
        exposure, catalog = self.dataset.realize(10.0, task.schema, randomSeed=0)
        task.run(catalog, exposure)
        record = catalog[0]

        # Make sure optmizer converged
        converged = record.get("ext_trailedSources_Veres_flag_nonConvergence")
        self.assertFalse(converged)

        # Compare measured trail length, angle, and flux to true values
        # These measurements should perform at least as well as NaivePlugin
        length = record.get("ext_trailedSources_Veres_length")
        theta = record.get("ext_trailedSources_Veres_angle")
        flux = record.get("ext_trailedSources_Veres_instFlux")
        self.assertFloatsAlmostEqual(length, self.trail.length, atol=None, rtol=0.1)
        self.assertFloatsAlmostEqual(theta % np.pi, self.trail.angle % np.pi,
                                     atol=np.arctan(1/length), rtol=None)
        self.assertFloatsAlmostEqual(flux, self.trail.instFlux, atol=None, rtol=0.1)

        xc = record.get("ext_trailedSources_Veres_centroid_x")
        yc = record.get("ext_trailedSources_Veres_centroid_y")
        params = np.array([xc, yc, flux, length, theta])
        cutout = getMeasurementCutout(record, exposure)
        model = VeresModel(cutout)
        gradNum = self.central_difference(model, params, h=1e-6)
        gradMax = np.max(np.abs(gradNum - model.gradient(params)))
        self.assertLessEqual(gradMax, 1e-5)

        # Make sure test setup is working as expected
        self.assertNotEqual(length, self.trail.length)
        self.assertNotEqual(theta, self.trail.angle)

        # Test that reduced chi-squared is reasonable
        rChiSq = record.get("ext_trailedSources_Veres_rChiSq")
        self.assertGreater(rChiSq, 0.8)
        self.assertLess(rChiSq, 1.3)

        # Make sure measurement flag is False
        self.assertFalse(record.get("ext_trailedSources_Veres_flag"))

    def testMonteCarlo(self):
        """Test the uncertainties in trail measurements from NaivePlugin
        """
        # Adapted from lsst.meas.base

        # Set up Naive measurement and dependencies.
        task = self.makeTrailedSourceMeasurementTask(
            plugin="ext_trailedSources_Naive",
            dependencies=("base_SdssCentroid", "base_SdssShape")
        )

        nSamples = 2000
        catalog = afwTable.SourceCatalog(task.schema)
        sample = 0
        seed = 0
        while sample < nSamples:
            seed += 1
            exp, cat = self.dataset.realize(100.0, task.schema, randomSeed=seed)
            rec = cat[0]
            task.run(cat, exp)

            # Accuracy of this measurement is entirely dependent on shape and
            # centroiding. Skip when shape measurement fails.
            if rec['base_SdssShape_flag']:
                continue
            catalog.append(rec)
            sample += 1

        catalog = catalog.copy(deep=True)
        nameBase = "ext_trailedSources_Naive_"

        # Currently, the errors don't include covariances, so just make sure
        # we're close or at least over estimate
        length = catalog[nameBase+"length"]
        lengthErr = catalog[nameBase+"lengthErr"]
        lengthStd = np.nanstd(length)
        lengthErrMean = np.nanmean(lengthErr)
        diff = (lengthErrMean - lengthStd) / lengthErrMean
        self.assertGreater(diff, -0.1)
        self.assertLess(diff, 0.5)

        angle = catalog[nameBase+"angle"]
        if (np.max(angle) - np.min(angle)) > np.pi/2:
            angle = angle % np.pi  # Wrap if bimodal
        angleErr = catalog[nameBase+"angleErr"]
        angleStd = np.nanstd(angle)
        angleErrMean = np.nanmean(angleErr)
        diff = (angleErrMean - angleStd) / angleErrMean
        self.assertGreater(diff, -0.1)
        self.assertLess(diff, 0.6)


class VeresTestCase(AlgorithmTestCase, lsst.utils.tests.TestCase):
    """Tests of the Veres model and plugin outside the parameterized cases.
    """

    def setUp(self):
        self.bbox = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), lsst.geom.Extent2I(140, 140))
        self.dataset = TrailedTestDataset(self.bbox)

    def _runVeres(self, trail, **veresConfig):
        """Run the Naive and Veres plugins on one trailed source, with
        optional Veres config overrides.
        """
        self.dataset.addTrailedSource(trail)
        config = self.makeSingleFrameMeasurementConfig(
            plugin="ext_trailedSources_Veres",
            dependencies=("base_SdssCentroid", "base_SdssShape", "ext_trailedSources_Naive"))
        config.slots.shape = "base_SdssShape"
        for key, value in veresConfig.items():
            setattr(config.plugins["ext_trailedSources_Veres"], key, value)
        task = self.makeSingleFrameMeasurementTask(config=config)
        exposure, catalog = self.dataset.realize(10.0, task.schema, randomSeed=0)
        task.run(catalog, exposure)
        self.plugins = task.plugins
        return task.plugins["ext_trailedSources_Veres"], catalog[0], exposure

    def testLongTrailGradient(self):
        """Test that the model gradient stays finite and accurate for a trail
        much longer than the PSF, and that a fit initialized away from the
        truth recovers the length.
        """
        trail = TrailedSource(100000.0, 80.0, 0.3, 70.0, 70.0)
        self.dataset.addTrailedSource(trail)
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        model = VeresModel(exposure)

        params = np.array([trail.center.x, trail.center.y, trail.instFlux, trail.length, trail.angle])
        gradient = model.gradient(params)
        self.assertTrue(np.all(np.isfinite(gradient)))
        h = 1e-4
        gradNum = np.array([(model(params + h*step) - model(params - h*step))/(2*h)
                            for step in np.identity(len(params))])
        self.assertFloatsAlmostEqual(gradient, gradNum, rtol=None,
                                     atol=1e-4*np.max(np.abs(gradNum)))

        start = params * np.array([1.0, 1.0, 0.9, 0.8, 1.0]) + np.array([0.5, -0.5, 0.0, 0.0, 0.02])
        result = scipy.optimize.minimize(model, start, method="L-BFGS-B", jac=model.gradient)
        self.assertTrue(result.success)
        self.assertFloatsAlmostEqual(np.abs(result.x[3]), trail.length, rtol=None, atol=1.0)

    def testProfiledChiSq(self):
        """Test that the profiled chi-squared equals the full chi-squared at
        the best-fit flux, and that its gradient is accurate.
        """
        trail = TrailedSource(100000.0, 15.0, 0.7, 70.0, 70.0)
        self.dataset.addTrailedSource(trail)
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        model = VeresModel(exposure)

        # Evaluate away from the truth so the gradient is not near zero.
        params = np.array([trail.center.x + 0.3, trail.center.y - 0.2, 0.9*trail.length, trail.angle + 0.05])
        chiSq, gradient, flux = model.computeProfiledChiSq(params)
        fullParams = np.insert(params, 2, flux)
        self.assertFloatsAlmostEqual(chiSq, model(fullParams), rtol=1e-8)

        # The flux minimizes chi-squared, so the flux partial vanishes there.
        fullGradient = np.array(model.gradient(fullParams))
        self.assertFloatsAlmostEqual(fullGradient[2], 0.0, atol=1e-8*np.max(np.abs(fullGradient)))
        self.assertFloatsAlmostEqual(np.array(gradient), np.delete(fullGradient, 2),
                                     rtol=1e-6, atol=1e-8*np.max(np.abs(fullGradient)))

        h = 1e-4
        gradNum = np.array([(model.computeProfiledChiSq(params + h*step)[0]
                             - model.computeProfiledChiSq(params - h*step)[0])/(2*h)
                            for step in np.identity(len(params))])
        self.assertFloatsAlmostEqual(np.array(gradient), gradNum, rtol=None,
                                     atol=1e-4*np.max(np.abs(gradNum)))

    def testVeresFlux(self):
        """Test that the fitted flux does not depend on the Naive flux.
        """
        trail = TrailedSource(100000.0, 15.0, 0.7, 70.0, 70.0)
        plugin, record, exposure = self._runVeres(trail)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])

        record["ext_trailedSources_Naive_flux"] = 0.8*trail.instFlux
        plugin.measure(record, exposure)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_instFlux"], trail.instFlux, rtol=0.01)
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_length"], trail.length, atol=0.3)

    def testModelMasking(self):
        """Test that the model leaves out non-finite and masked pixels.
        """
        trail = TrailedSource(100000.0, 15.0, 0.7, 70.0, 70.0)
        self.dataset.addTrailedSource(trail)
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        nPixels = exposure.image.array.size
        params = np.array([trail.center.x, trail.center.y, trail.length, trail.angle])
        _, _, flux = VeresModel(exposure).computeProfiledChiSq(params)

        # One NaN pixel and a block of BAD garbage on the trail.
        exposure.image.array[70, 70] = np.nan
        exposure.image.array[72:76, 73:78] = 1e6
        exposure.mask.array[72:76, 73:78] |= exposure.mask.getPlaneBitMask("BAD")

        model = VeresModel(exposure, badMask=exposure.mask.getPlaneBitMask("BAD"))
        self.assertEqual(model.numGoodPixels, nPixels - 21)
        chiSq, gradient, maskedFlux = model.computeProfiledChiSq(params)
        self.assertTrue(np.isfinite(chiSq))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertFloatsAlmostEqual(maskedFlux, flux, rtol=0.01)
        naiveFlux, _ = model.computeFluxWithGradient(np.insert(params, 2, 1.0))
        self.assertFloatsAlmostEqual(naiveFlux, flux, rtol=0.01)

        # Without the mask bits only the NaN pixel is left out.
        unmasked = VeresModel(exposure)
        self.assertEqual(unmasked.numGoodPixels, nPixels - 1)
        self.assertGreater(unmasked.computeProfiledChiSq(params)[2], 2*flux)

    def testMaskedPluginFlux(self):
        """Test that zeroed NO_DATA pixels on the trail do not bias the Naive
        and Veres fluxes.
        """
        trail = TrailedSource(100000.0, 15.0, 0.7, 70.0, 70.0)
        plugin, record, exposure = self._runVeres(trail)
        exposure.image.array[70:74, 71:75] = 0.0
        exposure.mask.array[70:74, 71:75] |= exposure.mask.getPlaneBitMask("NO_DATA")

        self.plugins["ext_trailedSources_Naive"].measure(record, exposure)
        plugin.measure(record, exposure)
        self.assertFalse(record["ext_trailedSources_Naive_flag"])
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Naive_flux"], trail.instFlux, rtol=0.01)
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_instFlux"], trail.instFlux, rtol=0.01)
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_length"], trail.length, atol=0.3)
        self.assertGreater(record["ext_trailedSources_Veres_rChiSq"], 0.8)
        self.assertLess(record["ext_trailedSources_Veres_rChiSq"], 1.3)

    def testLengthAngleRange(self):
        """Test that a fit initialized with a negative length and an angle off
        by pi reports a positive length and an angle in (-pi/2, pi/2].
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        record["ext_trailedSources_Naive_length"] *= -1
        record["ext_trailedSources_Naive_angle"] += np.pi
        plugin.measure(record, exposure)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_length"], 10.0, atol=0.3)
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_angle"], 0.5, atol=0.02)

    def testFlaggedCentroid(self):
        """Test that a flagged slot centroid does not flag a successful fit.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag"])

        record.set(record.getTable().getCentroidSlot().getFlagKey(), True)
        plugin.measure(record, exposure)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_length"], 10.0, atol=0.3)

    def testShapeGates(self):
        """Test that sources that fail a shape cut against the PSF are not
        fit.
        """
        # On a round PSF with sigma 2 pixels a 10 pixel trail has a major
        # axis of sqrt(2**2 + 10**2/12) = 3.51 pixels, a minor axis of 2
        # pixels, and an ellipticity of 1.76.
        _, record, _ = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_skipped"])

        for config in [dict(minEllipticityRatio=2.0),
                       dict(minMajorAxisRatio=2.0),
                       dict(minMinorAxisRatio=1.1),
                       dict(maxMinorAxisRatio=0.9)]:
            self.setUp()
            _, record, _ = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0), **config)
            self.assertFalse(record["ext_trailedSources_Naive_flag"])
            self.assertTrue(record["ext_trailedSources_Veres_flag"], msg=config)
            self.assertTrue(record["ext_trailedSources_Veres_flag_skipped"], msg=config)
            self.assertTrue(np.isnan(record["ext_trailedSources_Veres_length"]))

    def testNegativePeakGate(self):
        """Test that a source with a negative peak is not fit.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag"])

        record.getFootprint().addPeak(75, 72, -100.0)
        plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_negativePeak"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_skipped"])

    def testAxes(self):
        """Test the major and minor axes of second moments.
        """
        self.assertFloatsAlmostEqual(np.array(getAxes(4.0, 1.0, 0.0)), np.array([2.0, 1.0]), rtol=1e-12)
        self.assertFloatsAlmostEqual(np.array(getAxes(2.5, 2.5, 1.5)), np.array([2.0, 1.0]), rtol=1e-12)
        self.assertFloatsAlmostEqual(np.array(getAxes(3.0, 3.0, 0.0)), np.sqrt([3.0, 3.0]), rtol=1e-12)
        self.assertEqual(getAxes(1.0, 1.0, 1.0), (np.sqrt(2.0), 0.0))

    def testFisherMatrix(self):
        """Test the Fisher matrix against finite differences of the model.
        """
        trail = TrailedSource(100000.0, 20.0, 0.4, 70.0, 70.0)
        self.dataset.addTrailedSource(trail)
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        model = VeresModel(exposure)
        sigma = model.sigma
        y, x = np.mgrid[0:exposure.getHeight(), 0:exposure.getWidth()].astype(float)

        def modelImage(p):
            # Independent double-precision copy of the model.
            xc, yc, flux, length, theta = p
            xp = (x - xc)*np.cos(theta) + (y - yc)*np.sin(theta)
            yp = (x - xc)*np.sin(theta) - (y - yc)*np.cos(theta)
            return (flux*np.exp(-0.5*yp**2/sigma**2)
                    * (erf((xp + length/2)/(np.sqrt(2)*sigma)) - erf((xp - length/2)/(np.sqrt(2)*sigma)))
                    / (2*length*np.sqrt(2*np.pi)*sigma))

        params = np.array([70.2, 69.9, 100000.0, 20.0, 0.4])
        steps = np.array([1e-4, 1e-4, 1e-1, 1e-4, 1e-5])
        columns = []
        for k in range(5):
            step = np.zeros(5)
            step[k] = steps[k]
            columns.append(((modelImage(params + step) - modelImage(params - step))/(2*steps[k])).ravel())
        jacobian = np.array(columns).T
        weight = 1.0/exposure.variance.array.astype(float).ravel()
        expected = jacobian.T @ (jacobian*weight[:, None])
        fisher = np.array(model.computeFisherMatrix(params))
        # Compare each element to the scale set by its diagonal elements.
        scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        self.assertFloatsAlmostEqual(fisher/scale, expected/scale, rtol=None, atol=1e-6)

    def testVeresErrors(self):
        """Test that the Veres uncertainties match the scatter of repeated
        measurements, and that the sky errors follow the pixel errors.
        """
        trail = TrailedSource(20000.0, 15.0, 0.4, 70.0, 70.0)
        self.dataset.addTrailedSource(trail)
        config = self.makeSingleFrameMeasurementConfig(
            plugin="ext_trailedSources_Veres",
            dependencies=("base_SdssCentroid", "base_SdssShape", "ext_trailedSources_Naive"))
        config.slots.shape = "base_SdssShape"
        task = self.makeSingleFrameMeasurementTask(config=config)
        names = ["centroid_x", "instFlux", "length", "angle"]
        values = {name: [] for name in names}
        errors = {name: [] for name in names}
        for seed in range(150):
            exposure, catalog = self.dataset.realize(10.0, task.schema, randomSeed=seed)
            task.run(catalog, exposure)
            record = catalog[0]
            if record["ext_trailedSources_Veres_flag"]:
                continue
            for name in names:
                values[name].append(record[f"ext_trailedSources_Veres_{name}"])
                errors[name].append(record[f"ext_trailedSources_Veres_{name}Err"])
        self.assertGreater(len(values["instFlux"]), 100)
        for name in names:
            ratio = np.std(values[name])/np.median(errors[name])
            self.assertGreater(ratio, 0.75, msg=name)
            self.assertLess(ratio, 1.3, msg=name)

        scale = exposure.getWcs().getPixelScale(lsst.geom.Point2D(70.0, 70.0)).asDegrees()
        self.assertFloatsAlmostEqual(np.hypot(record["ext_trailedSources_Veres_raErr"],
                                              record["ext_trailedSources_Veres_decErr"]),
                                     scale*np.hypot(record["ext_trailedSources_Veres_centroid_xErr"],
                                                    record["ext_trailedSources_Veres_centroid_yErr"]),
                                     rtol=1e-3)
        sky = exposure.getWcs().pixelToSky(record["ext_trailedSources_Veres_centroid_x"],
                                           record["ext_trailedSources_Veres_centroid_y"])
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_ra"], sky.getRa().asDegrees(),
                                     rtol=1e-12)
        self.assertEqual(record["ext_trailedSources_Veres_npixels"], exposure.image[
            record.getFootprint().getBBox()].array.size)

    def testNaiveRaDecErrUnits(self):
        """Test that the Naive RA/Dec errors are in degrees.
        """
        _, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        scale = exposure.getWcs().getPixelScale(lsst.geom.Point2D(70.0, 70.0)).asDegrees()
        xErr = record["base_SdssCentroid_xErr"]
        yErr = record["base_SdssCentroid_yErr"]
        self.assertFloatsAlmostEqual(np.hypot(record["ext_trailedSources_Naive_raErr"],
                                              record["ext_trailedSources_Naive_decErr"]),
                                     scale*np.hypot(xErr, yErr), rtol=1e-3)

    def testNoNaiveFit(self):
        """Test that a source without a Naive measurement is fit from its
        footprint shape, without the shape cuts before the fit.
        """
        trail = TrailedSource(100000.0, 40.0, 0.3, 70.0, 70.0)
        plugin, record, exposure = self._runVeres(trail)
        record["ext_trailedSources_Naive_flux"] = np.nan
        # Neither the footprint nor the fitted model would pass this cut, which
        # applies only to the moments of a Naive measurement.
        plugin.config.maxMinorAxisRatio = 0.9
        plugin.measure(record, exposure)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_noNaive"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_skipped"])
        self.assertEqual(record["ext_trailedSources_Veres_initialFit"], 2)
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_length"], trail.length, atol=1.0)
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_angle"], trail.angle, atol=0.02)

    def testNoNaiveGates(self):
        """Test that a source without a Naive measurement is not fit if its
        footprint has a negative peak.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 40.0, 0.3, 70.0, 70.0))
        record["ext_trailedSources_Naive_flux"] = np.nan
        record.getFootprint().addPeak(60, 60, -500.0)
        plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_negativePeak"])
        self.assertEqual(record["ext_trailedSources_Veres_initialFit"], 0)

    def testRejectedModelShape(self):
        """Test that a fit whose model fails the shape cuts is rejected.
        """
        # The model of a 10 pixel trail on a round PSF with sigma 2 pixels
        # has a major axis of 3.51 pixels, below 2 times the PSF major axis.
        # The Naive moments fail the same cut; without a Naive measurement
        # nothing stops the fit.
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.3, 70.0, 70.0),
                                                  minMajorAxisRatio=2.0, doClearRejectedFits=False)
        self.assertTrue(record["ext_trailedSources_Veres_flag_skipped"])
        record["ext_trailedSources_Naive_flux"] = np.nan
        plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_rejected"])
        self.assertEqual(record["ext_trailedSources_Veres_initialFit"], 2)
        length = record["ext_trailedSources_Veres_length"]
        self.assertLess(record["ext_trailedSources_Veres_lengthErr"], length)
        moments = getTrailMoments(length, record["ext_trailedSources_Veres_angle"],
                                  VeresModel(exposure).sigma)
        self.assertFalse(plugin._isTrailShape(moments, exposure.getPsf()))

    def testWidthRatio(self):
        """Test the measured width of a trail, and that a trail much narrower
        or wider than the PSF is rejected, even without a Naive measurement to
        stop the fit.
        """
        psfShape = self.dataset.psfShape
        for widthRatio, rejected in ((0.5, True), (1.0, False), (1.3, False), (1.7, True), (3.0, True)):
            with self.subTest(widthRatio=widthRatio):
                self.setUp()
                self.dataset.psfShape = lsst.afw.geom.Quadrupole(psfShape.getParameterVector()*widthRatio**2)
                plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 30.0, 0.3, 70.0, 70.0))
                record["ext_trailedSources_Naive_flux"] = np.nan
                plugin.config.doClearRejectedFits = False
                plugin.measure(record, exposure)
                self.assertEqual(record["ext_trailedSources_Veres_initialFit"], 2)
                self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_widthRatio"], widthRatio,
                                             rtol=0.05)
                self.assertEqual(record["ext_trailedSources_Veres_flag_rejected"], rejected)
                self.assertEqual(record["ext_trailedSources_Veres_flag_algorithm"], rejected)

                plugin.config.doClearRejectedFits = True
                plugin.measure(record, exposure)
                for field in ("length", "widthRatio"):
                    self.assertEqual(np.isnan(record[f"ext_trailedSources_Veres_{field}"]), rejected)

    def testNearbyMaskFraction(self):
        """Test the fraction of a line that is near masked pixels.
        """
        # The origin is not zero, so that image and array positions differ.
        mask = lsst.afw.image.Mask(lsst.geom.Box2I(lsst.geom.Point2I(100, 200), lsst.geom.Extent2I(80, 60)))
        bit = mask.getPlaneBitMask("BAD")

        def check(expected, x0, y0, x1, y1, distance=4.75):
            for ends in ((x0, y0, x1, y1), (x1, y1, x0, y0)):
                self.assertFloatsAlmostEqual(getNearbyMaskFraction(mask, bit, *ends, distance), expected,
                                             rtol=1e-12)

        check(0.0, 120.0, 230.0, 140.0, 230.0)
        # A column across the line counts as its own width, two points.
        mask.array[:, 30] = bit
        check(2/41, 120.0, 230.0, 140.0, 230.0)
        self.assertEqual(
            getNearbyMaskFraction(mask, mask.getPlaneBitMask("CR"), 120.0, 230.0, 140.0, 230.0, 4.75), 0.0)
        # Lines beside the column.
        check(1.0, 134.0, 220.0, 134.0, 240.0)
        check(1.0, 135.0, 220.0, 135.0, 240.0)
        check(0.0, 135.5, 220.0, 135.5, 240.0)
        # Positions off the image count as masked: the last of the 21 points,
        # and the 9 past the end.
        check(10/21, 170.25, 230.0, 179.75, 230.0)
        check(1.0, 300.0, 230.0, 320.0, 230.0)
        # Only 80 of 100000 pixels along the line are on the image.
        self.assertGreater(getNearbyMaskFraction(mask, bit, -50000.0, 230.0, 50000.0, 230.0, 4.75), 0.999)

        # A single pixel counts once, on the line or beside it.
        mask.array[:, :] = 0
        mask.array[30, 30] = bit
        check(2/41, 120.0, 230.0, 140.0, 230.0)
        check(2/41, 120.0, 227.0, 140.0, 227.0)
        check(2/41, 127.0, 220.0, 127.0, 240.0)
        check(0.0, 120.0, 224.5, 140.0, 224.5)
        # A pixel past the end counts if it is in line and close enough.
        check(2/21, 116.0, 230.0, 126.0, 230.0)
        check(0.0, 116.0, 231.0, 126.0, 231.0)
        check(0.0, 114.0, 230.0, 124.0, 230.0)
        # A pixel 4.2 pixels from a diagonal line.
        self.assertLess(getNearbyMaskFraction(mask, bit, 117.0, 223.0, 137.0, 243.0, 4.75), 0.08)
        self.assertGreater(getNearbyMaskFraction(mask, bit, 117.0, 223.0, 137.0, 243.0, 4.75), 0.0)

        # A line that continues from the end of a masked column.
        mask.array[:30, 30] = bit
        mask.array[30, 30] = 0
        check(8/41, 130.0, 230.0, 130.0, 250.0)
        # The fraction is at most 1.
        mask.array[:, :] = bit
        check(1.0, 120.0, 230.0, 140.0, 230.0)

    def testNearbyMaskFractionPlugin(self):
        """Test that the plugin measures the fraction of a trail that is near
        masked pixels, and accepts the fit whatever its value.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 40.0, 0.0, 70.0, 70.0))
        self.assertEqual(record["ext_trailedSources_Veres_nearbyMaskFraction"], 0.0)
        distance = 1.5*np.sqrt(8*np.log(2))*VeresModel(exposure).sigma

        for plane in ("BAD", "INTRP"):
            with self.subTest(plane=plane):
                exposure.mask.array[:, :] = 0
                exposure.mask.array[:, 70] |= exposure.mask.getPlaneBitMask(plane)
                plugin.measure(record, exposure)
                self.assertFalse(record["ext_trailedSources_Veres_flag"])
                self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_nearbyMaskFraction"],
                                             1/40.0, rtol=None, atol=0.015)

        # A masked region along one side of the trail, inside and outside the
        # distance.
        for row, expected in ((int(70 + distance) - 1, 1.0), (int(70 + distance) + 3, 0.0)):
            with self.subTest(row=row):
                exposure.mask.array[:, :] = 0
                exposure.mask.array[row:, :] |= exposure.mask.getPlaneBitMask("BAD")
                plugin.measure(record, exposure)
                self.assertFalse(record["ext_trailedSources_Veres_flag"])
                self.assertEqual(record["ext_trailedSources_Veres_nearbyMaskFraction"], expected)

        exposure.mask.array[:, :] = 0
        plugin.config.maxFitWidthRatio = 0.76
        plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag_rejected"])
        self.assertTrue(np.isnan(record["ext_trailedSources_Veres_nearbyMaskFraction"]))

    def testModelWidth(self):
        """Test the second moment of the model across the trail.
        """
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        sigma = VeresModel(exposure).sigma
        model = VeresModel(exposure, widthRatio=2.0)
        self.assertFloatsAlmostEqual(model.sigma, 2.0*sigma, rtol=1e-12)
        image = model.computeModelImage([70.0, 70.0, 1.0, 20.0, 0.0]).array.astype(float)
        y = np.arange(image.shape[0]) - 70.0
        self.assertFloatsAlmostEqual((image.sum(axis=1)*y**2).sum()/image.sum(), 4.0*sigma**2, rtol=1e-3)

    def testTrailMoments(self):
        """Test the second moments of the trail model against its image.
        """
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        model = VeresModel(exposure)
        length, angle = 20.0, 0.4
        image = model.computeModelImage([70.0, 70.0, 1.0, length, angle]).array.astype(float)
        y, x = np.mgrid[0:image.shape[0], 0:image.shape[1]].astype(float)
        total = image.sum()
        dx, dy = x - 70.0, y - 70.0
        measured = [(image*dx*dx).sum()/total, (image*dy*dy).sum()/total, (image*dx*dy).sum()/total]
        expected = getTrailMoments(length, angle, model.sigma)
        self.assertFloatsAlmostEqual(np.array(measured), np.array(expected), atol=1e-3)

    def testFootprintShapeFitValues(self):
        """Test the footprint-shape starting point of a rectangle.
        """
        box = lsst.geom.Box2I(lsst.geom.Point2I(10, 20), lsst.geom.Extent2I(40, 4))
        footprint = afwDetection.Footprint(afwGeom.SpanSet(box))
        # Pixel positions of a 40 x 4 rectangle have variances (40**2 - 1)/12
        # and (4**2 - 1)/12.
        initialFit = getFootprintShapeFit(footprint, 2.0)
        self.assertFloatsAlmostEqual(np.array(initialFit), np.array([29.5, 21.5, np.sqrt(40**2 - 4**2), 0.0]),
                                     atol=1e-10)
        circle = afwDetection.Footprint(afwGeom.SpanSet.fromShape(8).shiftedBy(50, 50))
        self.assertFloatsAlmostEqual(getFootprintShapeFit(circle, 2.0)[2], 1.0, atol=1e-10)

    def testNonConvergenceFlags(self):
        """Test that the plugin sets its flags when the optimizer does not
        converge.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag"])

        failed = scipy.optimize.OptimizeResult(success=False)
        with unittest.mock.patch.object(scipy.optimize, "minimize", return_value=failed):
            plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_nonConvergence"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_noNaive"])

    def testSkipFlags(self):
        """Test that records with a skipFlags flag set are not measured by
        either plugin.
        """
        self.dataset.addTrailedSource(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        schema = TrailedTestDataset.makeMinimalSchema()
        schema.addField("sky_source", type="Flag", doc="Sky source.")
        config = self.makeSingleFrameMeasurementConfig(
            plugin="ext_trailedSources_Veres",
            dependencies=("base_SdssCentroid", "base_SdssShape", "ext_trailedSources_Naive"))
        config.slots.shape = "base_SdssShape"
        config.plugins["ext_trailedSources_Naive"].skipFlags = ["sky_source"]
        config.plugins["ext_trailedSources_Veres"].skipFlags = ["sky_source"]
        task = self.makeSingleFrameMeasurementTask(config=config, schema=schema)
        exposure, catalog = self.dataset.realize(10.0, task.schema, randomSeed=0)
        catalog[0]["sky_source"] = True
        task.run(catalog, exposure)
        record = catalog[0]
        for name in ("Naive", "Veres"):
            self.assertTrue(record[f"ext_trailedSources_{name}_flag"])
            self.assertTrue(record[f"ext_trailedSources_{name}_flag_excluded"])
            self.assertTrue(np.isnan(record[f"ext_trailedSources_{name}_length"]))
        self.assertEqual(record["ext_trailedSources_Naive_algorithmKey"], 0)
        self.assertEqual(record["ext_trailedSources_Veres_initialFit"], 0)
        self.assertEqual(record["ext_trailedSources_Veres_algorithmKey"], 0)
        self.assertTrue(record["ext_trailedSources_Veres_flag_algorithm"])

        config.plugins["ext_trailedSources_Veres"].skipFlags = ["not_a_field"]
        with self.assertRaises(LookupError):
            self.makeSingleFrameMeasurementTask(config=config, schema=TrailedTestDataset.makeMinimalSchema())

    def testRejectedLengthErr(self):
        """Test that a fit with a large length uncertainty is rejected, and
        that its values are cleared only if doClearRejectedFits is set.
        """
        trail = TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0)
        _, record, _ = self._runVeres(trail, maxLengthErrRatio=1e-6)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_rejected"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_nonConvergence"])
        for field in ("length", "instFlux", "centroid_x", "ra", "lengthErr", "chi2"):
            self.assertTrue(np.isnan(record[f"ext_trailedSources_Veres_{field}"]), msg=field)
        self.assertEqual(record["ext_trailedSources_Veres_npixels"], 0)

        self.setUp()
        _, record, _ = self._runVeres(trail, maxLengthErrRatio=1e-6, doClearRejectedFits=False)
        self.assertTrue(record["ext_trailedSources_Veres_flag_rejected"])
        self.assertFloatsAlmostEqual(record["ext_trailedSources_Veres_length"], 10.0, atol=0.3)
        self.assertGreater(record["ext_trailedSources_Veres_npixels"], 0)

    def testRejectedFluxSignalToNoise(self):
        """Test that a fit is accepted only if its flux signal-to-noise
        ratio is above minFluxSignalToNoise.
        """
        trail = TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0)
        _, record, _ = self._runVeres(trail)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        snr = record["ext_trailedSources_Veres_instFlux"]/record["ext_trailedSources_Veres_instFluxErr"]
        self.assertGreater(snr, 10.0)

        self.setUp()
        _, record, _ = self._runVeres(trail, minFluxSignalToNoise=0.99*snr)
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_rejected"])

        self.setUp()
        _, record, _ = self._runVeres(trail, minFluxSignalToNoise=1.01*snr)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_rejected"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_algorithm"])
        self.assertTrue(np.isnan(record["ext_trailedSources_Veres_instFlux"]))

    def testFailClearsValues(self):
        """Test that a fit that raises leaves no values.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(np.isfinite(record["ext_trailedSources_Veres_length"]))
        plugin.fail(record)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(np.isnan(record["ext_trailedSources_Veres_length"]))
        self.assertEqual(record["ext_trailedSources_Veres_npixels"], 0)

    def testRejectedNonFiniteErrors(self):
        """Test that a fit whose Fisher matrix cannot be inverted is
        rejected.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_rejected"])

        nan = np.full((5, 5), np.nan)
        with unittest.mock.patch("lsst.meas.extensions.trailedSources.VeresPlugin._invertFisher",
                                 return_value=nan):
            plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag"])
        self.assertTrue(record["ext_trailedSources_Veres_flag_rejected"])

    def testEndPointFlags(self):
        """Test the edge and off-image checks of trail end points.
        """
        exposure, _ = self.dataset.realize(10.0, self.dataset.makeMinimalSchema(), randomSeed=0)
        edgeBit = exposure.mask.getPlaneBitMask("EDGE")
        exposure.mask[lsst.geom.Point2I(100, 30)] = edgeBit
        self.assertEqual(getEndPointFlags(exposure, 40.0, 30.0, 60.0, 30.0), (False, False))
        self.assertEqual(getEndPointFlags(exposure, 40.0, 30.0, 100.3, 29.8), (True, False))
        # Pixel 0 spans -0.5 to 0.5.
        self.assertEqual(getEndPointFlags(exposure, -0.4, 30.0, 60.0, 30.0), (False, False))
        self.assertEqual(getEndPointFlags(exposure, -0.6, 30.0, 60.0, 30.0), (True, True))
        self.assertEqual(getEndPointFlags(exposure, 40.0, 30.0, 60.0, 139.6), (True, True))

    def testPluginEdgeFlag(self):
        """Test that a fitted end point on an EDGE pixel sets flag_edge
        without failing the fit.
        """
        plugin, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        self.assertFalse(record["ext_trailedSources_Veres_flag_edge"])
        end = lsst.geom.Point2I(lsst.geom.Point2D(record["ext_trailedSources_Veres_x1"],
                                                  record["ext_trailedSources_Veres_y1"]))
        exposure.mask[end] |= exposure.mask.getPlaneBitMask("EDGE")
        plugin.measure(record, exposure)
        self.assertTrue(record["ext_trailedSources_Veres_flag_edge"])
        self.assertFalse(record["ext_trailedSources_Veres_flag_off_image"])
        self.assertFalse(record["ext_trailedSources_Veres_flag"])

    def testFinalAlgorithm(self):
        """Test that algorithmKey and flag_algorithm give the fit's result for
        sources that are fit, and the Naive result otherwise.
        """
        prefix = "ext_trailedSources_Veres_"
        trail = TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0)
        plugin, record, exposure = self._runVeres(trail)
        self.assertEqual(record[prefix + "algorithmKey"], 3)
        self.assertFalse(record[prefix + "flag_algorithm"])

        # Not fit: a successful Naive measurement that fails the ellipticity
        # cut (1.76 for this trail).
        self.setUp()
        _, record, _ = self._runVeres(trail, minEllipticityRatio=2.0)
        self.assertTrue(record[prefix + "flag_skipped"])
        self.assertEqual(record[prefix + "algorithmKey"], record["ext_trailedSources_Naive_algorithmKey"])
        self.assertIn(record[prefix + "algorithmKey"], (1, 2))
        self.assertFalse(record[prefix + "flag_algorithm"])

        # A rejected fit.
        self.setUp()
        _, record, _ = self._runVeres(trail, maxLengthErrRatio=1e-6)
        self.assertEqual(record[prefix + "algorithmKey"], 3)
        self.assertTrue(record[prefix + "flag_algorithm"])

        # A fit that does not converge, and one that raises.
        self.setUp()
        plugin, record, exposure = self._runVeres(trail)
        failed = scipy.optimize.OptimizeResult(success=False)
        with unittest.mock.patch.object(scipy.optimize, "minimize", return_value=failed):
            plugin.measure(record, exposure)
        self.assertEqual(record[prefix + "algorithmKey"], 3)
        self.assertTrue(record[prefix + "flag_algorithm"])
        plugin.measure(record, exposure)
        self.assertFalse(record[prefix + "flag_algorithm"])
        with unittest.mock.patch.object(scipy.optimize, "minimize", side_effect=RuntimeError("fit")):
            with self.assertRaises(RuntimeError):
                plugin.measure(record, exposure)
        self.assertEqual(record[prefix + "algorithmKey"], 3)
        self.assertTrue(record[prefix + "flag_algorithm"])

    def testRaDecCov(self):
        """Test the sky covariance against the pixel covariance.
        """
        _, record, exposure = self._runVeres(TrailedSource(100000.0, 10.0, 0.5, 70.0, 70.0))
        prefix = "ext_trailedSources_Veres_"
        xErr, yErr = record[prefix + "centroid_xErr"], record[prefix + "centroid_yErr"]
        xyCov = record[prefix + "centroid_x_y_Cov"]
        pixelCov = np.array([[xErr**2, xyCov], [xyCov, yErr**2]])
        center = lsst.geom.Point2D(record[prefix + "centroid_x"], record[prefix + "centroid_y"])
        jacobian = exposure.getWcs().linearizePixelToSky(center, lsst.geom.degrees).getLinear().getMatrix()
        skyCov = jacobian @ pixelCov @ jacobian.T
        self.assertFloatsAlmostEqual(record[prefix + "ra_dec_Cov"], skyCov[0, 1], rtol=1e-10)
        self.assertFloatsAlmostEqual(record[prefix + "raErr"]**2, skyCov[0, 0], rtol=1e-10)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
