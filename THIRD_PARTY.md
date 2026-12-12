# Data and reference implementations

The source code and procedural fixtures in this repository are MIT licensed. Downloaded Autodesk data is **not** covered by that license. No official raw geometry, derived face arrays, or official-data-trained weights are bundled here.

- [Fusion 360 Gallery Dataset](https://github.com/AutodeskAILab/Fusion360GalleryDataset): documentation, source schema and a small local reconstruction audit sample. The [original dataset terms](third_party/Fusion360GalleryDataset.LICENSE.md) restrict use to non-commercial research and place conditions on redistribution. Use the official source to obtain the data. The download utility does not bypass those terms.
- [BRepNet](https://github.com/AutodeskAILab/BRepNet): reference for coedge topology, STEP face validation and operation-origin classification. Its [license](third_party/BRepNet.LICENSE) is retained for reference. Its implementation and pretrained weights are not included. The graph attention model here is an independent, lighter face-adjacency baseline, not a port or a reproduction of BRepNet.
- [Open Cascade / cadquery-ocp](https://github.com/CadQuery/OCP): installed as a dependency under its own LGPL-2.1 terms and exception. Consult the distribution notices for the exact terms.

References:

Willis et al. *Fusion 360 Gallery: A Dataset and Environment for Programmatic CAD Construction from Human Design Sequences.* ACM TOG, 40(4), 2021. [Paper](https://arxiv.org/abs/2010.02392).

Lambourne et al. *BRepNet: A Topological Message Passing System for Solid Models.* CVPR, 2021, pp. 12773–12782. [Paper](https://arxiv.org/abs/2104.00706).
