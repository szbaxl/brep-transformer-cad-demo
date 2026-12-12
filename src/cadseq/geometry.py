"""Open Cascade geometry, graph extraction and executable sketch/extrude subset."""

from __future__ import annotations

import math
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCP.TopAbs import (
    TopAbs_FACE,
    TopAbs_EDGE,
    TopAbs_WIRE,
    TopAbs_REVERSED,
    TopAbs_IN,
    TopAbs_SOLID,
)
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Vec, gp_Ax2, gp_Dir

LABELS = ["ExtrudeSide", "ExtrudeEnd", "CutSide", "CutEnd"]
SURFACES = [
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "bezier",
    "bspline",
    "other",
]
FACE_FIELDS = [
    *[f"surface_{s}" for s in SURFACES],
    "area",
    "cx",
    "cy",
    "cz",
    "nx",
    "ny",
    "nz",
    "dx",
    "dy",
    "dz",
    "radius",
    "cone_angle",
    "loops",
    "edges",
    "neighbors",
    "reversed",
    "xmin",
    "ymin",
    "zmin",
    "xmax",
    "ymax",
    "zmax",
]
EDGE_FIELDS = ["length", "normal_angle", "convex", "concave", "line", "circle", "other"]


def entities(shape, kind):
    table = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, table)
    cast = {TopAbs_FACE: TopoDS.Face_s, TopAbs_EDGE: TopoDS.Edge_s}.get(
        kind, lambda s: s
    )
    return [cast(table.FindKey(i)) for i in range(1, table.Extent() + 1)]


def bbox(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return np.array(box.Get(), dtype=float).reshape(2, 3)


def mass(shape, dimension=3):
    p = GProp_GProps()
    {
        1: BRepGProp.LinearProperties_s,
        2: BRepGProp.SurfaceProperties_s,
        3: BRepGProp.VolumeProperties_s,
    }[dimension](shape, p)
    return float(p.Mass()), np.array(p.CentreOfMass().Coord())


def read_step(path):
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"STEP read failed: {path}")
    if not r.TransferRoots():
        raise ValueError("STEP has no transferable roots")
    shape = r.OneShape()
    if shape.IsNull() or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("Invalid STEP topology")
    if mass(shape)[0] <= 1e-10:
        raise ValueError("A closed solid with positive volume is required")
    return shape


def write_step(shape, path):
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_RetDone:
        raise ValueError("STEP write failed")


def normal_at(face, point=None):
    surf = BRepAdaptor_Surface(face)
    u = (surf.FirstUParameter() + surf.LastUParameter()) / 2
    v = (surf.FirstVParameter() + surf.LastVParameter()) / 2
    if point is not None:
        proj = GeomAPI_ProjectPointOnSurf(gp_Pnt(*point), BRep_Tool.Surface_s(face))
        if proj.NbPoints():
            u, v = proj.LowerDistanceParameters()
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surf.D1(u, v, p, du, dv)
    n = np.cross(du.Coord(), dv.Coord())
    n /= max(np.linalg.norm(n), 1e-12)
    return -n if face.Orientation() == TopAbs_REVERSED else n


def graph_from_shape(shape):
    faces = entities(shape, TopAbs_FACE)
    box = bbox(shape)
    origin, scale = box[0], float(max(box[1] - box[0]))
    if scale <= 1e-10:
        raise ValueError("Degenerate shape")
    rows, metadata = [], []
    for face in faces:
        surf = BRepAdaptor_Surface(face)
        typ = int(surf.GetType())
        typ = typ if typ < 7 else 7
        area, center = mass(face, 2)
        b = bbox(face)
        radius = (
            surf.Cylinder().Radius()
            if typ == 1
            else surf.Cone().RefRadius() if typ == 2 else 0.0
        )
        angle = surf.Cone().SemiAngle() if typ == 2 else 0.0
        n = normal_at(face)
        loops, edges = len(entities(face, TopAbs_WIRE)), len(
            entities(face, TopAbs_EDGE)
        )
        row = [
            *np.eye(8)[typ],
            area / scale**2,
            *((center - origin) / scale),
            *n,
            *((b[1] - b[0]) / scale),
            radius / scale,
            angle,
            loops / 4,
            edges / 12,
            0.0,
            float(face.Orientation() == TopAbs_REVERSED),
            *((b[0] - origin) / scale),
            *((b[1] - origin) / scale),
        ]
        rows.append(row)
        metadata.append(
            {
                "surface": SURFACES[typ],
                "area_mm2": area,
                "center_mm": center.tolist(),
                "bbox_mm": b.tolist(),
                "normal": n.tolist(),
                "radius_mm": radius,
            }
        )
    edge_to_faces = {}
    edge_objects = {}
    for i, face in enumerate(faces):
        for edge in entities(face, TopAbs_EDGE):
            key = hash(edge)
            edge_objects[key] = edge
            edge_to_faces.setdefault(key, []).append(i)
    adjacency = np.eye(len(faces), dtype=np.float32)
    edge_features = np.zeros(
        (len(faces), len(faces), len(EDGE_FIELDS)), dtype=np.float32
    )
    for key, owners in edge_to_faces.items():
        if len(owners) != 2:
            continue
        i, j = owners
        edge = edge_objects[key]
        length, mid = mass(edge, 1)
        curve = BRepAdaptor_Curve(edge)
        mid = np.array(
            curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2).Coord()
        )
        ni, nj = normal_at(faces[i], mid), normal_at(faces[j], mid)
        angle = math.acos(float(np.clip(ni @ nj, -1, 1))) / math.pi
        bisector = ni + nj
        inside = (
            BRepClass3d_SolidClassifier(
                shape, gp_Pnt(*(mid - bisector * scale * 1e-5)), 1e-7
            ).State()
            == TopAbs_IN
        )
        curve_type = int(curve.GetType())
        values = [
            length / scale,
            angle,
            float(inside and angle > 1e-4),
            float(not inside and angle > 1e-4),
            float(curve_type == 0),
            float(curve_type == 1),
            float(curve_type not in (0, 1)),
        ]
        adjacency[i, j] = adjacency[j, i] = 1
        edge_features[i, j] += values
        edge_features[j, i] += values
    x = np.array(rows, np.float32)
    x[:, FACE_FIELDS.index("neighbors")] = (adjacency.sum(1) - 1) / 12
    return {
        "x": x,
        "adj": adjacency,
        "edge": edge_features,
        "origin": origin,
        "scale": scale,
        "faces": metadata,
    }, faces


def face_signature(face):
    area, center = mass(face, 2)
    return np.r_[area, center, bbox(face).flatten()]


def match_faces(source, target, tolerance=1e-5):
    """Bijection by geometry; rejects ambiguous matches rather than relying on order."""
    a, b = np.array([face_signature(f) for f in source]), np.array(
        [face_signature(f) for f in target]
    )
    if len(a) != len(b):
        raise ValueError("Face count changed in STEP round trip")
    d = np.max(np.abs(a[:, None] - b[None, :]), axis=-1)
    ok = d < tolerance
    if not (np.all(ok.sum(0) == 1) and np.all(ok.sum(1) == 1)):
        raise ValueError("No unique face signature bijection")
    return ok.argmax(0)


def mesh(shape, deflection=0.15):
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.15, False).Perform()
    vertices, triangles, face_ids = [], [], []
    for fi, face in enumerate(entities(shape, TopAbs_FACE)):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        offset = len(vertices)
        vertices.extend(
            [
                tri.Node(i).Transformed(loc.Transformation()).Coord()
                for i in range(1, tri.NbNodes() + 1)
            ]
        )
        for i in range(1, tri.NbTriangles() + 1):
            idx = np.array(tri.Triangle(i).Get()) - 1 + offset
            if face.Orientation() == TopAbs_REVERSED:
                idx = idx[::-1]
            triangles.append(idx)
            face_ids.append(fi)
    return np.array(vertices), np.array(triangles), np.array(face_ids)


def execute(operations, with_history=False):
    """Rectangles/circles in XY, extruded along Z; dimensions are millimetres."""
    solid, sketch, source_faces, provenance = None, None, [], []
    feature = -1
    for op in operations:
        kind, p = op["type"], op.get("params", {})
        if kind == "SKETCH_RECT":
            sketch = ("rect", p)
        elif kind == "SKETCH_CIRCLE":
            sketch = ("circle", p)
        elif kind in ("EXTRUDE_NEW", "EXTRUDE_JOIN", "EXTRUDE_CUT"):
            if sketch is None:
                raise ValueError("Extrude must reference a preceding sketch")
            profile, sp = sketch
            d = p["distance"]
            if abs(d) < 1e-5:
                raise ValueError("Zero extrusion distance")
            if profile == "rect":
                if min(sp["width"], sp["height"]) <= 0:
                    raise ValueError("Invalid rectangle")
                poly = BRepBuilderAPI_MakePolygon()
                for x, y in [
                    (0, 0),
                    (sp["width"], 0),
                    (sp["width"], sp["height"]),
                    (0, sp["height"]),
                ]:
                    poly.Add(
                        gp_Pnt(x + sp.get("x", 0), y + sp.get("y", 0), sp.get("z", 0))
                    )
                poly.Close()
                tool = BRepPrimAPI_MakePrism(
                    BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0, 0, d)
                ).Shape()
            else:
                if sp["radius"] <= 0:
                    raise ValueError("Invalid radius")
                tool = BRepPrimAPI_MakeCylinder(
                    gp_Ax2(
                        gp_Pnt(sp["x"], sp["y"], sp["z"]),
                        gp_Dir(0, 0, 1 if d > 0 else -1),
                    ),
                    sp["radius"],
                    abs(d),
                ).Shape()
            feature += 1
            tool_faces = entities(tool, TopAbs_FACE)
            tool_labels = [
                (2 if kind == "EXTRUDE_CUT" else 0) + int(abs(normal_at(f)[2]) > 0.9)
                for f in tool_faces
            ]
            if kind == "EXTRUDE_NEW":
                if solid is not None:
                    raise ValueError("Only a single initial body is supported")
                solid, source_faces = tool, tool_faces
                provenance = list(zip(tool_labels, [feature] * len(tool_faces)))
            else:
                if solid is None:
                    raise ValueError("Boolean operation has no base body")
                boolean = (
                    BRepAlgoAPI_Cut if kind == "EXTRUDE_CUT" else BRepAlgoAPI_Fuse
                )(solid, tool)
                boolean.Build()
                if not boolean.IsDone():
                    raise ValueError("Boolean failed")
                result = boolean.Shape()
                if len(entities(result, TopAbs_SOLID)) != 1:
                    raise ValueError(
                        "Boolean did not preserve a single connected solid"
                    )
                if abs(mass(result)[0] - mass(solid)[0]) < max(
                    1e-8, mass(solid)[0] * 1e-9
                ):
                    raise ValueError("Boolean operation had no measurable effect")
                current = entities(result, TopAbs_FACE)
                candidates = []
                for f, tag in list(zip(source_faces, provenance)) + list(
                    zip(tool_faces, zip(tool_labels, [feature] * len(tool_faces)))
                ):
                    candidates.append((f, tag))
                    candidates.extend(
                        (TopoDS.Face_s(m), tag) for m in boolean.Modified(f)
                    )
                    candidates.extend(
                        (TopoDS.Face_s(m), tag)
                        for m in boolean.Generated(f)
                        if m.ShapeType() == TopAbs_FACE
                    )
                tags = []
                for f in current:
                    matches = {tag for s, tag in candidates if f.IsSame(s)}
                    if len(matches) != 1:
                        raise ValueError(
                            f"Ambiguous Boolean face provenance: {matches}"
                        )
                    tags.append(matches.pop())
                solid, source_faces, provenance = result, current, tags
            sketch = None
        else:
            raise ValueError(f"Unsupported operation: {kind}")
    if solid is None or not BRepCheck_Analyzer(solid).IsValid() or mass(solid)[0] <= 0:
        raise ValueError("Program did not produce a valid positive-volume solid")
    return (solid, provenance) if with_history else solid


def solid_iou(a, b):
    # Parameter heads use float32; near-coincident faces need a scale-aware tolerance.
    scale = float(max(np.max(bbox(a)[1] - bbox(a)[0]), np.max(bbox(b)[1] - bbox(b)[0])))
    arguments, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    arguments.Append(a)
    tools.Append(b)
    common = BRepAlgoAPI_Common()
    common.SetArguments(arguments)
    common.SetTools(tools)
    common.SetFuzzyValue(max(1e-7, scale * 1e-7))
    common.Build()
    if not common.IsDone():
        raise ValueError("Intersection failed")
    v = max(0.0, mass(common.Shape())[0])
    return v / max(mass(a)[0] + mass(b)[0] - v, 1e-12)
