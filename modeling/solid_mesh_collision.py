"""Containment supplement for triangle-surface collision tests.

ODE reports intersecting surfaces. One closed solid wholly inside another
has no surface intersections, so also test a vertex from every connected
component against closed meshes. Open STL meshes have no defined interior.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _component_points(mesh):
    cached = mesh._cache["solid_component_points"]
    if cached is None:
        faces = np.asarray(mesh.faces)
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                           shape=(len(mesh.vertices), len(mesh.vertices)))
        _, labels = connected_components(graph, directed=False)
        _, indices = np.unique(labels, return_index=True)
        cached = np.asarray(mesh.vertices)[indices].copy()
        mesh._cache["solid_component_points"] = cached
    return cached


def _inside(mesh, point):
    if np.any(point < mesh.bounds[0]) or np.any(point > mesh.bounds[1]):
        return False
    # An oblique ray avoids the shared edges of ordinary box triangulations.
    direction = np.array([1.0, 0.371390676, 0.694746591])
    triangles = np.asarray(mesh.triangles)
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    cross = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, cross)
    valid = np.abs(determinant) > 1e-12
    if not np.any(valid):
        return False
    edge1, edge2, cross = edge1[valid], edge2[valid], cross[valid]
    inverse = 1.0 / determinant[valid]
    offset = point - triangles[valid, 0]
    u = inverse * np.einsum("ij,ij->i", offset, cross)
    q = np.cross(offset, edge1)
    v = inverse * q.dot(direction)
    distance = inverse * np.einsum("ij,ij->i", edge2, q)
    hits = distance[(u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
                    & (distance > 1e-9)]
    # Adjacent triangles may report the same crossing on an edge.
    hits = np.sort(hits)
    count = 0 if not len(hits) else 1 + np.count_nonzero(np.diff(hits) > 1e-8)
    return bool(count % 2)


def containment_contacts(first, second):
    """Return one contained vertex in world coordinates, or an empty list.

    Call only after surface-intersection checking. Geometry caches use the
    mesh's own invalidation mechanism, including when its scale changes.
    """
    for outer, inner in ((first, second), (second, first)):
        if not outer.objtrm.is_watertight:
            continue
        world = _component_points(inner.objtrm).dot(inner.get_rotmat().T) + inner.get_pos()
        local = (world - outer.get_pos()).dot(outer.get_rotmat())
        for index, point in enumerate(local):
            if _inside(outer.objtrm, point):
                return [world[index]]
    return []
