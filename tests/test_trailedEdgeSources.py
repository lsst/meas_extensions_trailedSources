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
import unittest
import lsst.utils.tests
import lsst.meas.extensions.trailedSources
from lsst.meas.base.tests import AlgorithmTestCase
from lsst.utils.tests import classParameters
from lsst.geom import Point2D, Box2I, Extent2I

# Trailed-source length, angle, and centroid coordinates.
trail_lengths = np.array([5, 5, 10, 4])
trail_angles = np.array([100, 0, 5, 4])
trail_x_coords = np.array([100, 20, -20, 90])
trail_y_coords = np.array([100, 20, -30, 100])


class TrailedEdgeSource:
    """Holds a set of true trail parameters.
    """

    def __init__(self, instFlux, length, angle, xc, yc):
        self.instFlux = instFlux
        self.length = length
        self.angle = angle
        self.center = Point2D(xc, yc)
        self.x0 = xc - length / 2 * np.cos(angle)
        self.y0 = yc - length / 2 * np.sin(angle)
        self.x1 = xc + length / 2 * np.cos(angle)
        self.y1 = yc + length / 2 * np.sin(angle)


class TrailedTaskSetup:

    def makeTrailedSourceMeasurementTask(self, plugin=None, dependencies=(),
                                         config=None, schema=None,
                                         algMetadata=None):
        """Set up a measurement task for a trailed source plugin.
        """
        config = self.makeSingleFrameMeasurementConfig(plugin=plugin,
                                                       dependencies=dependencies)

        # Make sure the shape slot is base_SdssShape
        config.slots.shape = "base_SdssShape"
        return self.makeSingleFrameMeasurementTask(plugin=plugin,
                                                   dependencies=dependencies,
                                                   config=config,
                                                   schema=schema,
                                                   algMetadata=algMetadata)


# "Extend" meas.base.tests.TestDataset
class TrailedTestDataset(lsst.meas.base.tests.TestDataset):
    """A dataset for testing trailed source measurements.
    Given a `TrailedSource`, construct a record of the true values and an
    Exposure.
    """

    def __init__(self, bbox, threshold=10.0, exposure=None, **kwds):

        super().__init__(bbox, threshold, exposure, **kwds)

    def addTrailedSource(self, trail, edge=True):
        """Add a trailed source to the simulation.

        Re-implemented version of
        `lsst.meas.base.tests.TestDataset.addSource`. Numerically integrates a
        Gaussian PSF over a line to obtain an image of a trailed source and
        adds edge flags to the image.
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
        numIter = int(2 * trail.length)
        xp = np.linspace(trail.x0, trail.x1, num=numIter)
        yp = np.linspace(trail.y0, trail.y1, num=numIter)
        for (x, y) in zip(xp, yp):
            pt = Point2D(x, y)
            im = self.drawGaussian(self.exposure.getBBox(), trail.instFlux,
                                   lsst.afw.geom.Ellipse(self.psfShape, pt))
            self.exposure.getMaskedImage().getImage().getArray()[:, :] += im.getArray()

        planes = self.exposure.mask.getMaskPlaneDict()
        dim = self.exposure.getBBox().getDimensions()

        # Add edge flags to the first and last 20 columns and rows.
        if edge:
            for y in range(20):
                self.exposure.mask.setMaskPlaneValues(planes['EDGE'], 0, dim[0] - 1, y)
                self.exposure.mask.setMaskPlaneValues(planes['EDGE'], 0, dim[0] - 1, y + dim[1] - 20)

            for y in range(dim[1]):
                self.exposure.mask.setMaskPlaneValues(planes['EDGE'], 0, 20, y)
                self.exposure.mask.setMaskPlaneValues(planes['EDGE'], dim[0] - 20, dim[0] - 1, y)

        totFlux = self.exposure.image.array.sum()
        self.exposure.image.array /= totFlux
        self.exposure.image.array *= trail.instFlux

        record.set(self.keys["instFlux"], trail.instFlux)
        self._installFootprint(record, self.exposure.getImage())

        return record, self.exposure.getImage()


# Following from test_trailedSources
@classParameters(length=trail_lengths, theta=trail_angles, xc=trail_x_coords, yc=trail_y_coords)
class TrailedEdgeSourcesTestCase(AlgorithmTestCase, lsst.utils.tests.TestCase):
    """Test NaivePlugin on trails near or beyond the image edge.
    """

    def setUp(self):
        self.center = Point2D(50.1, 49.8)
        self.bbox = Box2I(lsst.geom.Point2I(-20, -30), Extent2I(140, 160))
        self.dataset = TrailedTestDataset(self.bbox)

        # Trail which extends into edge pixels
        self.trail = TrailedEdgeSource(100000.0, self.length, self.theta, self.xc, self.yc)
        self.dataset.addTrailedSource(self.trail)

    def testEdgeSource(self):
        """Test that NaivePlugin measures trails that reach EDGE pixels or
        extend off the image.
        """
        task = TrailedTaskSetup.makeTrailedSourceMeasurementTask(self,
                                                                 plugin="ext_trailedSources_Naive",
                                                                 dependencies=("base_SdssCentroid",
                                                                               "base_SdssShape")
                                                                 )
        exposure, catalog = self.dataset.realize(5.0, task.schema, randomSeed=0)
        task.run(catalog, exposure)
        record = catalog[0]

        self.assertFalse(record.get("ext_trailedSources_Naive_flag"))
        self.assertEqual(record.get("ext_trailedSources_Naive_algorithmKey"), 1)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
