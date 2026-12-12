"""Export results to XDMF + HDF5 for ParaView (tissue only, time series).

The tensor-product Chebyshev grid is turned into an unstructured hexahedral
mesh that keeps only the cells inside the tissue (mean phi over the 8 corners
>= ``threshold``), so ParaView shows the geometry, not the whole box.  The
mesh is written once to HDF5 and every time step of the XDMF temporal
collection refers to it; E (and any other time-dependent field) is stored
per step.

Layout of the .h5 file::

    /mesh/points      (n, 3)  float64
    /mesh/hexahedra   (m, 8)  int64   (VTK / XDMF Hexahedron node order)
    /static/<name>    (n,) or (n, 3) or (n, 6)
    /<field>/<k>      (n,)    one dataset per step, e.g. /E/000012

Open the .xdmf file in ParaView with the "Xdmf3 Reader" (or "XDMF Reader")
and use the time slider; the fibre field works with Glyph or Stream Tracer.

Requires h5py.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

_HEX = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])


def tissue_hex_mesh(x, y, z, phi, threshold=0.5):
    """Hexahedral cells of the rectilinear grid (x, y, z) inside the tissue.

    Returns (points (n, 3), hexahedra (m, 8), node_index (n,)) where
    ``node_index`` are flat (C-order) indices into arrays of shape
    (len(x), len(y), len(z)), so a field ``u`` on the grid is
    ``u.ravel()[node_index]`` on the mesh."""
    phi = np.asarray(phi)
    shape = phi.shape
    if shape != (len(x), len(y), len(z)):
        raise ValueError("phi shape does not match the coordinates")
    nx, ny, nz = shape
    cmean = sum(phi[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k] for i, j, k in _HEX) / 8.0
    ci, cj, ck = np.nonzero(cmean >= threshold)
    if ci.size == 0:
        raise ValueError("no cell has phi >= threshold")
    corners = np.stack([np.ravel_multi_index((ci + a, cj + b, ck + c), shape)
                        for a, b, c in _HEX], axis=1)
    node_index, inverse = np.unique(corners, return_inverse=True)
    hexa = inverse.reshape(corners.shape).astype(np.int64)
    I, J, K = np.unravel_index(node_index, shape)
    points = np.stack([np.asarray(x)[I], np.asarray(y)[J], np.asarray(z)[K]], axis=1)
    return points, hexa, node_index


def principal_direction(d):
    """Eigenvector of the largest eigenvalue of tensors given as (6, n)
    components (xx, yy, zz, xy, xz, yz): the fibre direction (sign arbitrary)."""
    xx, yy, zz, xy, xz, yz = d
    m = np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1),
                  np.stack([xz, yz, zz], -1)], -2)
    _, v = np.linalg.eigh(m)
    return v[..., :, -1]


def _attr_xml(name, h5name, path, n, ncomp, center="Node"):
    atype = {1: "Scalar", 3: "Vector", 6: "Tensor6"}[ncomp]
    dims = f"{n}" if ncomp == 1 else f"{n} {ncomp}"
    return (f'      <Attribute Name={quoteattr(name)} AttributeType="{atype}" Center="{center}">\n'
            f'        <DataItem Dimensions="{dims}" NumberType="Float" Precision="4" '
            f'Format="HDF">{h5name}:{path}</DataItem>\n      </Attribute>\n')


def write_xdmf(path, x, y, z, phi, frames=None, times=None, static=None, threshold=0.5,
               transform=None, field_name="E", compression="gzip"):
    """Write the tissue mesh and a time series to ``path`` (.xdmf) and the
    matching .h5 next to it.

    x, y, z : node coordinates of the (interior) grid.
    phi : phase field on that grid, shape (len(x), len(y), len(z)).
    frames : array (n_steps, *phi.shape) of the time-dependent field (E), or None.
    times : the n_steps times (default 0, 1, ...).
    static : dict name -> array on the grid, of shape phi.shape (scalar),
        (3, *shape) (vector) or (6, *shape) (tensor in the order xx, yy, zz,
        xy, xz, yz; written as XDMF Tensor6).  phi is always included.
    threshold : cells with mean phi >= threshold are kept.
    transform : optional function (n, 3) -> (n, 3) applied to the points,
        e.g. ``Segmentation.to_world`` to overlay the scanner images.

    Returns the path of the .xdmf file.
    """
    import h5py

    path = Path(path).with_suffix(".xdmf")
    h5path = path.with_suffix(".h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    points, hexa, node = tissue_hex_mesh(x, y, z, phi, threshold)
    if transform is not None:
        points = np.asarray(transform(points), dtype=float)
    n, m = len(points), len(hexa)
    shape = np.asarray(phi).shape
    kw = dict(compression=compression) if compression else {}

    fields = {"phi": np.asarray(phi)}
    fields.update(static or {})
    static_xml = []
    with h5py.File(h5path, "w") as h5:
        h5.create_dataset("mesh/points", data=points, **kw)
        h5.create_dataset("mesh/hexahedra", data=hexa, **kw)
        for name, a in fields.items():
            a = np.asarray(a)
            if a.shape == shape:
                v = a.reshape(-1)[node]
            elif a.shape[1:] == shape and a.shape[0] in (3, 6):
                v = a.reshape(a.shape[0], -1)[:, node].T
                if a.shape[0] == 6:  # -> XDMF Tensor6 order xx, xy, xz, yy, yz, zz
                    v = v[:, [0, 3, 4, 1, 5, 2]]
            else:
                raise ValueError(f"field {name!r} has shape {a.shape}, grid is {shape}")
            h5.create_dataset(f"static/{name}", data=v.astype(np.float32), **kw)
            static_xml.append(_attr_xml(name, h5path.name, f"/static/{name}", n,
                                        1 if v.ndim == 1 else v.shape[1]))
        steps = []
        if frames is not None:
            frames = np.asarray(frames)
            if times is None:
                times = np.arange(len(frames), dtype=float)
            for k, fr in enumerate(frames):
                ds = f"{field_name}/{k:06d}"
                h5.create_dataset(ds, data=np.asarray(fr, np.float32).reshape(-1)[node], **kw)
                steps.append((float(times[k]), ds))

    geo = (f'      <Topology TopologyType="Hexahedron" NumberOfElements="{m}">\n'
           f'        <DataItem Dimensions="{m} 8" NumberType="Int" Precision="8" '
           f'Format="HDF">{h5path.name}:/mesh/hexahedra</DataItem>\n      </Topology>\n'
           f'      <Geometry GeometryType="XYZ">\n'
           f'        <DataItem Dimensions="{n} 3" NumberType="Float" Precision="8" '
           f'Format="HDF">{h5path.name}:/mesh/points</DataItem>\n      </Geometry>\n')
    out = ['<?xml version="1.0" ?>\n<Xdmf Version="3.0">\n  <Domain>\n']
    if steps:
        out.append('    <Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">\n')
        for t, ds in steps:
            out.append(f'    <Grid Name="tissue" GridType="Uniform">\n      <Time Value="{t:.10g}"/>\n')
            out.append(geo)
            out.extend(static_xml)
            out.append(_attr_xml(field_name, h5path.name, "/" + ds, n, 1))
            out.append("    </Grid>\n")
        out.append("    </Grid>\n")
    else:
        out.append('    <Grid Name="tissue" GridType="Uniform">\n')
        out.append(geo)
        out.extend(static_xml)
        out.append("    </Grid>\n")
    out.append("  </Domain>\n</Xdmf>\n")
    path.write_text("".join(out))
    return path
