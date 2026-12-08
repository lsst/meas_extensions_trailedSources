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

# Common functions for trail measurements
__all__ = ("getMeasurementCutout", "getBadMaskBits", "getAxes")

import numpy as np


def getMeasurementCutout(measRecord, exposure):
    """Get a subImage cutout for a trail measurement.

    Re-implements meas::base::SdssShape::computeAdaptiveMomentsBBox
    """
    bbox = measRecord.getFootprint().getBBox()
    bbox.clip(exposure.getBBox())
    cutout = exposure.Factory(exposure, bbox)
    return cutout


def getBadMaskBits(mask, planes):
    """Return the bitmask of the named mask planes.

    Parameters
    ----------
    mask : `lsst.afw.image.Mask`
        Mask that supplies the plane bits.
    planes : `list` [`str`]
        Names of mask planes. Names that are not registered mask planes are
        ignored.

    Returns
    -------
    bits : `int`
        Bitmask with the bits of the registered planes set.
    """
    registered = mask.getMaskPlaneDict()
    return mask.getPlaneBitMask([plane for plane in planes if plane in registered])


def _axisMoments(ixx, iyy, ixy):
    """Return the second moments along the major and minor axes.
    """
    disc = np.sqrt((ixx - iyy)**2 + 4*ixy**2)
    return 0.5*(ixx + iyy + disc), 0.5*(ixx + iyy - disc)


def getAxes(ixx, iyy, ixy):
    """Return the major and minor axes of second moments.

    Parameters
    ----------
    ixx, iyy, ixy : `float`
        Second moments [pixels^2].

    Returns
    -------
    major, minor : `float`
        Square roots of the second moments along the major and minor axes
        [pixels]; the minor axis is zero if its moment is not positive.
    """
    major, minor = _axisMoments(ixx, iyy, ixy)
    return np.sqrt(major), np.sqrt(max(minor, 0.0))
