"""Regenerate the nut meshes from the brief's nut.stl (units mm -> m, axis -> +z, centred).

nut.stl: hex nut, 22 mm across flats, 25.4 mm across corners, 16 mm thick, axis along +x, origin on one face.
Outputs (adamu_pnp/sim/assets/):
  nut_visual.stl     full mesh incl. threaded hole (visual only)
  nut_collision.stl  exact hex prism (convex hull) used for contact. MuJoCo hulls meshes anyway, so
                     the hole would be filled regardless; we make that explicit.
"""

from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "assets"


def main() -> None:
    m = trimesh.load(ROOT / "challenge" / "nut.stl", force="mesh")
    m.apply_scale(1e-3)
    # axis x -> z (rotate about y by +90deg maps x->-z; either sign is fine, nut is symmetric)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    m.apply_translation(-m.bounds.mean(axis=0))
    # across-flats should lie along one horizontal axis; report extents
    print("extents (m):", m.extents.round(4), "volume (mm^3):", round(m.volume * 1e9, 1))
    OUT.mkdir(exist_ok=True)
    m.export(OUT / "nut_visual.stl")
    # hex prism from the outer silhouette: convex hull of the mesh (hole is interior, hull is the prism)
    hull = m.convex_hull
    hull.export(OUT / "nut_collision.stl")
    print("hull faces", len(hull.faces), "hull extents", hull.extents.round(4))


if __name__ == "__main__":
    main()
