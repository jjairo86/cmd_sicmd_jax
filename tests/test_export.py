import xml.etree.ElementTree as ET

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from cmdjax.export import principal_direction, tissue_hex_mesh, write_xdmf  # noqa: E402


def ball_case():
    x = np.linspace(0, 10, 11)
    y = np.linspace(0, 8, 9)
    z = np.linspace(0, 6, 7)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r = np.sqrt((X - 5) ** 2 + (Y - 4) ** 2 + (Z - 3) ** 2)
    phi = 0.5 * (1 - np.tanh((r - 2.5) / 0.5))
    return x, y, z, X, Y, Z, phi


def test_tissue_mesh_keeps_only_inside_cells():
    x, y, z, X, Y, Z, phi = ball_case()
    pts, hexa, node = tissue_hex_mesh(x, y, z, phi)
    assert 0 < len(hexa) < 10 * 8 * 6
    assert hexa.min() == 0 and hexa.max() == len(pts) - 1
    np.testing.assert_allclose(pts, np.stack([X.ravel()[node], Y.ravel()[node], Z.ravel()[node]], 1))
    # every kept cell has positive volume with the VTK corner order
    c = pts[hexa]
    vol = np.einsum("ij,ij->i", c[:, 1] - c[:, 0], np.cross(c[:, 3] - c[:, 0], c[:, 4] - c[:, 0]))
    assert (vol > 0).all()
    assert (np.linalg.norm(pts - [5, 4, 3], axis=1) < 5).all()


def test_principal_direction():
    f = np.array([1.0, 2.0, 2.0]) / 3
    D = 1.2 * np.outer(f, f) + 0.3 * (np.eye(3) - np.outer(f, f))
    comps = np.array([D[0, 0], D[1, 1], D[2, 2], D[0, 1], D[0, 2], D[1, 2]])[:, None]
    v = principal_direction(comps)[0]
    assert abs(abs(v @ f) - 1) < 1e-12


def test_write_xdmf_roundtrip(tmp_path):
    x, y, z, X, Y, Z, phi = ball_case()
    frames = np.stack([X * k for k in range(3)])
    vec = np.stack([np.ones_like(X), 0 * X, 0 * X])
    ten = np.stack([X, Y, Z, 0 * X, 0 * X, 0 * X])
    out = write_xdmf(tmp_path / "res", x, y, z, phi, frames=frames, times=[0.0, 2.0, 4.0],
                     static={"fibre": vec, "D": ten}, transform=lambda p: p + 100.0)
    assert out.suffix == ".xdmf" and out.with_suffix(".h5").exists()
    root = ET.parse(out).getroot()
    steps = root.findall("./Domain/Grid/Grid")
    assert [float(s.find("Time").get("Value")) for s in steps] == [0.0, 2.0, 4.0]
    names = {a.get("Name"): a.get("AttributeType") for a in steps[0].findall("Attribute")}
    assert names == {"phi": "Scalar", "fibre": "Vector", "D": "Tensor6", "E": "Scalar"}
    with h5py.File(out.with_suffix(".h5")) as h5:
        pts = h5["mesh/points"][()]
        e2 = h5["E/000002"][()]
        d = h5["static/D"][()]
        assert h5["mesh/hexahedra"].shape[1] == 8
    np.testing.assert_allclose(e2, 2 * (pts[:, 0] - 100.0), rtol=1e-6)
    # Tensor6 order xx, xy, xz, yy, yz, zz
    np.testing.assert_allclose(d[:, 0], pts[:, 0] - 100, rtol=1e-6)
    np.testing.assert_allclose(d[:, 3], pts[:, 1] - 100, rtol=1e-6)
    np.testing.assert_allclose(d[:, 5], pts[:, 2] - 100, rtol=1e-6)
