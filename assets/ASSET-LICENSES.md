# Bundled geometry asset

`human-body.rzm` contains the triangulated and quantized surface of the **body** group of MakeHuman's base.obj. Helper joints, helper clothes, and other groups are not part of this file. It does not contain MakeHuman executable code. Real-time shape morphs and engine code are separate work.

- Source: <https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/3dobjs/base.obj>
- Project-specific license: <https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/LICENSE.md>
- Body base mesh asset license: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
- Upstream credits: Data Collection AB, Joel Palmius, Jonas Hauquier, and the MakeHuman team (as documented upstream).
- Derivative asset SHA-256: `d1bb1eb0971f2a7ae9ead1ed38f87ba916d2eea65d116e1ae7c8ed84ac5aab59`.

Reproduce: download the pinned OBJ from the source above, then run `python3 tools/prep_human.py /path/to/base.obj assets/human-body.rzm`.

## Armature and skin weights

`human-rig.rzg` derives from the MakeHuman default 163-joint skeleton and skin weights at the same revision, both explicitly marked CC0. The used body vertices keep their four strongest weights, normalized and packed. Joint centers are sampled from the upstream landmark groups; all the animation clips are synthesized by RozzModeling. No MakeHuman executable code is included.

- [Skeleton (CC0)](https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/rigs/default.mhskel)
- [Skin weights (CC0)](https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/rigs/default_weights.mhw)
- Armature derivative SHA-256: `68a5f31438458d702104fa91e6937150547d3050bdafd7c3afdffc108ab21acc`.
- Reproduce: `python3 tools/prep_rig.py base.obj default.mhskel default_weights.mhw assets/human-body.rzm assets/human-rig.rzg`.

## External showcase renders & CC0/CC-BY fetcher (NOT bundled as raw meshes)

Raw 3D scans, HDRIs, and 4K PBR textures are intentionally kept out of the Git repository (`tools/fetch_cc0_assets.py` downloads them on demand into a user folder such as `ROZZ_AI_ASSET_DIR`). Showcase PNGs in `docs/showcase/` depict:

- **Poly Haven (`marble_bust_01`, `brass_vase_02`, `brass_diya_lantern`, `antique_ceramic_vase_01`, `boulder_01`, `Lantern_01`, `fern_02`, `brown_photostudio_02`, `studio_small_09`, `kiara_1_dawn`, `brick_moss_001`, `cobblestone_01`, `mossy_stone_wall`, `old_stone_wall`, `dark_wood`)** — [CC0 1.0 Universal](https://polyhaven.com/license).
- **Lee Perry-Smith Head Scan (`LeePerrySmith.glb`, `Map-COL.jpg`, `Infinite-Level_02_Tangent_SmoothUV.jpg`, `Map-SPEC.jpg`)** — [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), credited to **Lee Perry-Smith / Infinite-Realities** (sourced via the [three.js examples repository](https://github.com/mrdoob/three.js/tree/master/examples/models/gltf/LeePerrySmith)).
- **MPFB2 / MakeHuman System Assets (`makehuman_system_assets_cc0.zip`)** — [CC0 1.0 Universal](https://static.makehumancommunity.org/assets/assetpacks.html), credited to the MakeHuman Community.

No non-commercial / restricted scans (e.g., 3D Scan Store evaluation packs) are included or redistributed.
