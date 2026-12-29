"""Frozen numeric primitives used by the archived ARS019 v0.7 pipeline. Arrays z,y,x; directions x,y,z rows in LPS mm."""

import itertools

import numpy as np

from scipy import ndimage as ndi

from scipy.spatial import ConvexHull, Delaunay

CONNECTIVITY = np.ones((3,3,3), bool)

def canonical_frame(directions, origin, shape_zyx):
    d = np.asarray(directions, float)
    spacing = np.linalg.norm(d, axis=1)
    if np.any(spacing <= 0) or not np.allclose(d@d.T, np.diag(spacing**2), atol=1e-8, rtol=0):
        raise ValueError('An orthogonal, nonsingular source voxel grid is required')
    unit = d/spacing[:, None]
    perms = list(itertools.permutations(range(3)))
    scores = [sum(abs(unit[p[j], j]) for j in range(3)) for p in perms]
    # The input cases and tested oblique geometries have a unique assignment.
    # Reject an ambiguous 45-degree axis assignment instead of depending on
    # the file's arbitrary axis ordering.
    best = max(scores)
    choices = [p for p, score in zip(perms, scores) if best-score < 1e-10]
    if len(choices) != 1:
        raise ValueError('Ambiguous source-axis canonicalization; explicit geometry review required')
    perm = choices[0]
    signs = np.array([1 if unit[perm[j], j] > 0 else -1 for j in range(3)])
    axes = unit[list(perm)]*signs[:, None]
    canonical_spacing = spacing[list(perm)]
    old_shift = np.zeros(3)
    shape_xyz = np.array(shape_zyx)[::-1]
    for j, old_axis in enumerate(perm):
        if signs[j] < 0:
            old_shift[old_axis] = shape_xyz[old_axis]-1
    center_origin = np.asarray(origin)+d.T@old_shift
    corner = center_origin-axes.T@(canonical_spacing/2)
    return axes, canonical_spacing, corner

def lattice(policy, directions, origin, shape_zyx, kidney_center_lps=None, phase_xyz=(0, 0, 0)):
    axes, source_spacing, corner = canonical_frame(directions, origin, shape_zyx)
    if policy in ('native_ge250', 'kidney_center_native'):
        step = source_spacing
    elif policy == 'source_edge_iso_min':
        step = np.repeat(source_spacing.min(), 3)
    elif policy == 'source_edge_iso_05':
        step = np.repeat(0.5, 3)
    elif policy == 'source_edge_half_native':
        step = source_spacing/2
    else:
        raise ValueError('Unknown grid policy: '+policy)
    td = axes*step[:, None]
    if policy == 'kidney_center_native':
        if kidney_center_lps is None:
            raise ValueError('Kidney centroid is required for this comparator')
        anchor = np.asarray(kidney_center_lps, float)
    else:
        anchor = corner+axes.T@(step/2)
    anchor = anchor+td.T@np.asarray(phase_xyz)
    return td, anchor

def grid_covering_region(region, value, source_directions, region_origin, target_directions, anchor,
                         extra_target_pad=1):
    boxes = ndi.find_objects((region == value).astype('u1'))
    if not boxes or boxes[0] is None:
        raise ValueError('Missing anatomical kidney region; not a zero-stone result')
    bounds = boxes[0]
    # Cover physical voxel cells, not merely centre coordinates.
    corners = np.array(list(itertools.product(*[(b.start-0.5, b.stop-0.5) for b in bounds[::-1]])))
    physical = np.asarray(region_origin)[:, None]+np.asarray(source_directions).T@corners.T
    target_indices = np.linalg.solve(np.asarray(target_directions).T, physical-np.asarray(anchor)[:, None])
    start = np.floor(target_indices.min(1)).astype(int)-extra_target_pad
    stop = np.ceil(target_indices.max(1)).astype(int)+extra_target_pad+1
    target_origin = np.asarray(anchor)+np.asarray(target_directions).T@start
    return tuple(map(int, (stop-start)[::-1])), target_origin, start

def affine_pull(source, sd, so, shape, td, to, *, labels=False, integer_hu=True):
    """Linear CT or nearest-label sampling, with float64 HU computation."""
    flip = np.eye(3)[::-1]
    matrix = flip@np.linalg.solve(np.asarray(sd).T, np.asarray(td).T)@flip
    offset = np.linalg.solve(np.asarray(sd).T, np.asarray(to)-np.asarray(so))[::-1]
    # Eliminate floating representation noise of mathematically integer indices.
    for a in [matrix, offset]:
        close = np.isclose(a, np.rint(a), atol=1e-11, rtol=0)
        a[close] = np.rint(a[close])
    corners = np.array(list(itertools.product(*[(0, n-1) for n in shape]))).T
    q = matrix@corners+offset[:, None]
    if not labels and (np.any(q.min(1) < -1e-8) or np.any(q.max(1) > np.array(source.shape)-1+1e-8)):
        raise ValueError('Renal output grid reaches outside the original CT; review scan coverage')
    lo = np.maximum(0, np.floor(q.min(1)).astype(int)-1)
    hi = np.minimum(source.shape, np.ceil(q.max(1)).astype(int)+2)
    if np.any(hi <= lo):
        if labels:
            return np.zeros(shape, 'u1')
        raise ValueError('No source intersection')
    slices = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    result = ndi.affine_transform(source[slices], matrix, offset-lo, output_shape=shape,
        output=np.uint8 if labels else np.float64, order=0 if labels else 1,
        mode='constant' if labels else 'nearest', cval=0, prefilter=False)
    if labels or not integer_hu:
        return result
    np.trunc(result, out=result)
    return result.astype('i4')

def measure(image, region, value, directions, origin, *, detailed=True):
    high = image >= 250
    mask = high & (region == value)
    voxel = abs(float(np.linalg.det(directions)))
    count = int(np.count_nonzero(mask))
    summary = {'voxels':count, 'volume_mm3':count*voxel}
    if not detailed:
        return summary, None
    labels, n = ndi.label(mask, CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    order = sorted(range(1, n+1), key=lambda i:(-sizes[i], i))
    mapping = np.zeros(len(sizes), 'u2')
    for new, old in enumerate(order, 1): mapping[old] = new
    labels = mapping[labels]
    objects = []
    for number, box in enumerate(ndi.find_objects(labels), 1):
        obj = labels[box] == number
        points = np.argwhere(obj)+[b.start for b in box]
        vals = image[box][obj]
        centroid = points.mean(0)
        expanded = tuple(slice(max(0, b.start-1), min(image.shape[a], b.stop+1)) for a, b in enumerate(box))
        outside = high[expanded] & (region[expanded] != value)
        adjacent = ndi.binary_dilation(outside, CONNECTIVITY)
        edge = bool(np.any(adjacent & (labels[expanded] == number)))
        boundary = bool(np.any((points == 0) | (points == np.array(image.shape)-1)))
        objects.append({'number':number, 'voxels':int(vals.size), 'volume_mm3':float(vals.size*voxel),
            'mean_hu':float(vals.mean()), 'max_hu':int(vals.max()), 'roi_edge':edge,
            'output_boundary':boundary,
            'centroid_lps_mm':(np.asarray(origin)+np.asarray(directions).T@centroid[::-1]).tolist()})
    summary.update(number_of_candidates=n, objects=objects)
    return summary, labels

def hull_mask(mask):
    surface=mask & ~ndi.binary_erosion(mask,structure=np.ones((3,3,3)),border_value=0)
    points=np.argwhere(surface).astype(float)
    hull=ConvexHull(points)
    triangulation=Delaunay(points[hull.vertices])
    box=ndi.find_objects(mask.astype('u1'))[0]
    result=np.zeros(mask.shape,bool)
    ys=np.arange(box[1].start,box[1].stop);xs=np.arange(box[2].start,box[2].stop)
    yy,xx=np.meshgrid(ys,xs,indexing='ij')
    for z in range(box[0].start,box[0].stop):
        p=np.column_stack([np.full(yy.size,z),yy.ravel(),xx.ravel()])
        result[z,box[1],box[2]]=(triangulation.find_simplex(p,tol=1e-9)>=0).reshape(yy.shape)
    assert np.all(result[mask])
    return result,{'surface_points':len(points),'hull_vertices':len(hull.vertices),
        'kidney_voxels':int(mask.sum()),'filled_envelope_voxels':int(result.sum())}

def is_bone(name):
    return (name.startswith(('vertebra','rib_','hip_','femur','humerus','scapula','clavicula'))
            or name in ['sacrum','sternum','costal_cartilages'])

def header(shape,directions,origin):
    return {'sizes':' '.join(map(str,shape[::-1])),
        'space directions':' '.join('('+','.join(format(float(v),'.17g') for v in row)+')' for row in directions),
        'space origin':'('+','.join(format(float(v),'.17g') for v in origin)+')'}
