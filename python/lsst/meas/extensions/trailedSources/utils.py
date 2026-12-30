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
__all__ = ("getMeasurementCutout", "getBadMaskBits", "getAxes", "getTrailMoments",
           "getFootprintShapeFit", "getEndPointFlags", "getNearbyMaskFraction")

import numpy as np

from lsst.geom import Point2D, Point2I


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


def getEndPointFlags(exposure, x0, y0, x1, y1):
    """Return whether a trail touches the image edge.

    Parameters
    ----------
    exposure : `lsst.afw.image.Exposure`
        Exposure containing the trail.
    x0, y0, x1, y1 : `float`
        Trail end points [pixels].

    Returns
    -------
    edge : `bool`
        Whether an end point lies off the image or on an EDGE pixel.
    offImage : `bool`
        Whether an end point lies off the image.
    """
    # Point2I rounds to the pixel whose center is nearest.
    pixels = [Point2I(Point2D(x0, y0)), Point2I(Point2D(x1, y1))]
    if not all(exposure.getBBox().contains(pixel) for pixel in pixels):
        return True, True
    edgeBit = getBadMaskBits(exposure.mask, ["EDGE"])
    return any((exposure.mask[pixel] & edgeBit) != 0 for pixel in pixels), False


def getNearbyMaskFraction(mask, badMask, x0, y0, x1, y1, distance):
    """Return the fraction of a trail that has masked pixels nearby.

    Parameters
    ----------
    mask : `lsst.afw.image.Mask`
        Mask of the image containing the trail.
    badMask : `int`
        Mask bits of the pixels to include in the check. Positions off the
        image count as masked.
    x0, y0, x1, y1 : `float`
        Trail end points [pixels].
    distance : `float`
        Largest distance to a masked pixel that is nearby [pixels].

    Returns
    -------
    fraction : `float`
        Length along the line that has masked pixels nearby, as a fraction of
        the length of the trail, from 0 to 1.

    Notes
    -----
    A masked pixel beside the trail counts only at the points directly across
    from it, so a masked column that crosses the trail at a right angle counts
    as its own width. Masked pixels in line with the trail and within
    ``distance`` past either end count at their own positions, which finds
    defects that extend from the end of a masked column.
    """
    # At least two points per pixel.
    nPoints = 2*int(np.ceil(np.hypot(x1 - x0, y1 - y0))) + 1
    points = np.column_stack((np.linspace(x0, x1, nPoints), np.linspace(y0, y1, nPoints)))
    # Points off the image are nearby without a check. A badly-measured trail
    # can have a length that extends well off the image.
    bbox = mask.getBBox()
    points = points[np.all((points >= np.array(bbox.getMin()) - 0.5)
                           & (points <= np.array(bbox.getMax()) + 0.5), axis=1)]

    angle = np.arctan2(y1 - y0, x1 - x0)
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-np.sin(angle), np.cos(angle)])
    # At least two steps per pixel on each side, including the point itself
    # and the full distance.
    steps = np.linspace(-distance, distance, 2*int(np.ceil(2*distance)) + 1)
    beside = _isMasked(mask, badMask, points[:, np.newaxis] + np.outer(steps, across))
    nNearby = nPoints - np.count_nonzero(~beside.any(axis=1))
    # Two points per pixel past each end.
    pastEnd = np.outer(np.arange(1, int(2*distance) + 1)/2, along)
    nNearby += np.count_nonzero(_isMasked(mask, badMask, np.array([x0, y0]) - pastEnd))
    nNearby += np.count_nonzero(_isMasked(mask, badMask, np.array([x1, y1]) + pastEnd))
    return min(nNearby/nPoints, 1.0)


def _isMasked(mask, badMask, positions):
    """Return whether the pixels at an array of positions are masked.

    Parameters
    ----------
    mask : `lsst.afw.image.Mask`
        Mask of the image.
    badMask : `int`
        Mask bits to check.
    positions : `numpy.ndarray` [`float`], (..., 2)
        The x and y of each position [pixels].

    Returns
    -------
    masked : `numpy.ndarray` [`bool`], (...)
        Whether each position is off the image or on a pixel with any of the
        bits set.
    """
    bbox = mask.getBBox()
    pixels = np.floor(positions + 0.5).astype(int) - np.array(bbox.getMin())
    onImage = np.all((pixels >= 0) & (pixels < np.array(bbox.getDimensions())), axis=-1)
    masked = np.ones(onImage.shape, dtype=bool)
    columns, rows = pixels[onImage].T
    masked[onImage] = (mask.array[rows, columns] & badMask) != 0
    return masked


def _axisMoments(ixx, iyy, ixy):
    """Return the second moments along the major and minor axes.
    """
    disc = np.sqrt((ixx - iyy)**2 + 4*ixy**2)
    return 0.5*(ixx + iyy + disc), 0.5*(ixx + iyy - disc)


def _lengthAndAngle(ixx, iyy, ixy):
    """Return the trail length and angle for second moments.

    A line of length L convolved with a round PSF has moments L**2/12 + s**2
    along the line and s**2 across it, so the difference of the axis moments
    gives the length without the PSF size.
    """
    major, minor = _axisMoments(ixx, iyy, ixy)
    angle = 0.5*np.arctan2(2*ixy, ixx - iyy)
    return np.sqrt(12*max(major - minor, 0.0)), angle


def getTrailMoments(length, angle, sigma):
    """Return the second moments of a trail model.

    Parameters
    ----------
    length : `float`
        Trail length [pixels].
    angle : `float`
        Angle of the trail from the +x-axis [radians].
    sigma : `float`
        Width of the round Gaussian PSF of the model [pixels].

    Returns
    -------
    ixx, iyy, ixy : `float`
        Second moments [pixels^2]: ``length**2/12 + sigma**2`` along the
        trail and ``sigma**2`` across it.
    """
    along = length**2/12 + sigma**2
    across = sigma**2
    cos, sin = np.cos(angle), np.sin(angle)
    return (along*cos**2 + across*sin**2, along*sin**2 + across*cos**2, (along - across)*sin*cos)


def getFootprintShapeFit(footprint, psfSigma):
    """Return a starting point for a trail fit from the footprint shape.

    The centroid and second moments are those of the footprint pixel
    positions, without pixel values.

    Parameters
    ----------
    footprint : `lsst.afw.detection.Footprint`
        Footprint of the source.
    psfSigma : `float`
        Width of the PSF of the trail model [pixels].

    Returns
    -------
    xc, yc, length, angle : `float`
        Centroid [pixels], length [pixels], and angle from the +x-axis
        [radians]. The length is at least ``psfSigma/2``, because the trail
        model divides by the length.
    """
    centroid = footprint.getCentroid()
    shape = footprint.getShape()
    length, angle = _lengthAndAngle(shape.getIxx(), shape.getIyy(), shape.getIxy())
    return centroid.getX(), centroid.getY(), max(length, 0.5*psfSigma), angle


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
