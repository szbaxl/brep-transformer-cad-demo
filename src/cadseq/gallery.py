"""Strict Fusion Gallery schema audit and point-to-trimmed-face correspondence."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import shutil

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.gp import gp_Pnt

from .data import dump_json
from .geometry import read_step, graph_from_shape, BRepAdaptor_Surface


def parse_history(data):
    entities = data["entities"]
    timeline = sorted(data["timeline"], key=lambda t: t["index"])
    seen = set()
    ops = []
    for item in timeline:
        key = item["entity"]
        if key in seen:
            raise ValueError("Repeated timeline entity")
        entity = entities[key]
        kind = entity["type"]
        if kind == "Sketch":
            ops.append(
                {
                    "id": key,
                    "type": "Sketch",
                    "profiles": len(entity["profiles"]),
                    "curves": dict(
                        Counter(c["type"] for c in entity["curves"].values())
                    ),
                }
            )
        elif kind == "ExtrudeFeature":
            refs = [p["sketch"] for p in entity["profiles"]]
            if any(r not in seen or entities[r]["type"] != "Sketch" for r in refs):
                raise ValueError("Invalid sketch dependency")
            for p in entity["profiles"]:
                if p["profile"] not in entities[p["sketch"]]["profiles"]:
                    raise ValueError("Profile reference missing")
            op = {
                "id": key,
                "type": kind,
                "operation": entity["operation"],
                "sketch_dependencies": refs,
                "extent_type": entity["extent_type"],
                "distance_one_mm": float(entity["extent_one"]["distance"]["value"])
                * 10.0,
                "taper_one_rad": float(entity["extent_one"]["taper_angle"]["value"]),
            }
            if "extent_two" in entity:
                op["distance_two_mm"] = (
                    float(entity["extent_two"]["distance"]["value"]) * 10.0
                )
            ops.append(op)
        else:
            raise ValueError(f"Unsupported timeline entity {kind}")
        seen.add(key)
    return ops


def match_final_faces(data, faces, scale):
    extrudes = [
        data["entities"][t["entity"]]
        for t in sorted(data["timeline"], key=lambda t: t["index"])
        if data["entities"][t["entity"]]["type"] == "ExtrudeFeature"
    ]
    final = extrudes[-1]["faces"]
    ids = list(final)
    if len(ids) != len(faces):
        raise ValueError(f"Final face count differs: JSON={len(ids)} STEP={len(faces)}")
    distances = np.zeros((len(ids), len(faces)))
    types = {
        "PlaneSurfaceType": 0,
        "CylinderSurfaceType": 1,
        "ConeSurfaceType": 2,
        "SphereSurfaceType": 3,
        "TorusSurfaceType": 4,
        "EllipticalCylinderSurfaceType": 7,
        "NurbsSurfaceType": 6,
    }
    for i, key in enumerate(ids):
        point = final[key]["point_on_face"]
        vertex = BRepBuilderAPI_MakeVertex(
            gp_Pnt(*[point[c] * 10 for c in "xyz"])
        ).Vertex()
        expected = types.get(final[key]["surface_type"])
        for j, face in enumerate(faces):
            if (
                expected is not None
                and int(BRepAdaptor_Surface(face).GetType()) != expected
            ):
                distances[i, j] = 1e10
                continue
            distance = BRepExtrema_DistShapeShape(vertex, face)
            distance.Perform()
            distances[i, j] = distance.Value() if distance.IsDone() else 1e10
    tolerance = max(1e-5, scale * 1e-6)
    candidates = distances < tolerance
    if not (np.all(candidates.sum(0) == 1) and np.all(candidates.sum(1) == 1)):
        raise ValueError(
            f"Point/surface mapping ambiguous or unmatched: unique_rows={int((candidates.sum(1)==1).sum())}/{len(ids)}"
        )
    assignment = candidates.argmax(1)
    labels = np.full(len(faces), -1, dtype=np.int64)
    instances = np.full_like(labels, -1)
    provenance = {}
    for index, e in enumerate(extrudes):
        if e["operation"] not in [
            "NewBodyFeatureOperation",
            "JoinFeatureOperation",
            "CutFeatureOperation",
        ]:
            continue
        offset = 2 if e["operation"] == "CutFeatureOperation" else 0
        for key in e.get("extrude_side_faces", []):
            provenance[key] = (offset, index)
        for key in e.get("extrude_end_faces", []) + e.get("extrude_start_faces", []):
            provenance[key] = (offset + 1, index)
    for i, key in enumerate(ids):
        if key in provenance:
            labels[assignment[i]], instances[assignment[i]] = provenance[key]
    return (
        labels,
        instances,
        {
            "method": "unique point-to-trimmed-face distance + analytic surface type, cm to mm",
            "max_distance_mm": float(distances[np.arange(len(ids)), assignment].max()),
            "tolerance_mm": tolerance,
            "permutation_json_to_step": assignment.tolist(),
            "labelled_faces": int((labels >= 0).sum()),
            "total_faces": len(faces),
            "verified": True,
            "scope": "sample-local geometric correspondence, not a stable STEP ID or proof for arbitrary files",
        },
    )


def audit(root, output):
    root = Path(root)
    rows = []
    ops = Counter()
    lengths = []
    for path in sorted(root.rglob("*.json")):
        if path.name in ["train_test.json"] or not path.with_suffix(".step").exists():
            continue
        row = {"id": path.stem, "project_group": path.stem.split("_")[0]}
        cache = Path("data/processed_gallery") / (path.stem + ".npz")
        cache.unlink(missing_ok=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            history = parse_history(data)
            # Public audit retains schema statistics; full parsed parameters stay local.
            dump_json(Path("data/raw/parsed_histories") / path.name, history)
            row["history_types"] = [item["type"] for item in history]
            row["operation_counts"] = dict(
                Counter(item.get("operation", item["type"]) for item in history)
            )
            row["sequence_length"] = len(history)
            lengths.append(len(history))
            ops.update(o.get("operation", o["type"]) for o in history)
            shape = read_step(path.with_suffix(".step"))
            graph, faces = graph_from_shape(shape)
            row["step_parsed"] = True
            row["step_faces"] = len(faces)
            labels, instances, verification = match_final_faces(
                data, faces, graph["scale"]
            )
            row["face_mapping"] = verification
            if np.all(labels >= 0):
                out = Path("data/processed_gallery")
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out / (path.stem + ".npz"),
                    x=graph["x"],
                    adj=graph["adj"],
                    edge=graph["edge"],
                    labels=labels,
                    instances=instances,
                )
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    groups = [r["project_group"] for r in rows]
    report = {
        "date": "2026-12-12",
        "platform": platform.platform(),
        "disk_free_bytes": shutil.disk_usage(".").free,
        "official_archive_bytes": 2103449157,
        "download_policy": "HTTP Range only, 128 MiB total transfer cap; 12 deterministic first designs for schema audit, not representative evaluation",
        "units": {
            "official_json": "cm and radians",
            "occt_import": "mm",
            "length_factor": 10,
        },
        "brepnet": {
            "official_environment": "Python 3.7 / pythonocc-core 7.5.1 / torch 1.7.1 / occwl 1.0.0",
            "current": "Python 3.12 / cadquery-ocp 7.8.1.1.post1 / torch CPU 2.12",
            "status": "original pipeline not executed: OCC/occwl API unavailable; independently implemented face GAT, not BRepNet reproduction",
        },
        "summary": {
            "designs": len(rows),
            "project_groups": len(set(groups)),
            "repeated_project_ids": dict(
                Counter(g for g in groups if groups.count(g) > 1)
            ),
            "step_parsed": sum(r.get("step_parsed", False) for r in rows),
            "mapping_verified": sum(
                r.get("face_mapping", {}).get("verified", False) for r in rows
            ),
            "complete_operation_labels": sum(
                r.get("face_mapping", {}).get("labelled_faces", -1)
                == r.get("face_mapping", {}).get("total_faces", 0)
                for r in rows
            ),
            "operation_counts": dict(ops),
            "sequence_lengths": lengths,
        },
        "pairing": {
            "reconstruction_json_step": "same basename is necessary; sample geometry matching additionally tested",
            "reconstruction_segmentation": "not established: segmentation archive not paired or used for training; no claims of cross-subset identity",
            "segmentation_labels": "operation-generated surface categories, not semantic features or feature instances",
        },
        "rows": rows,
    }
    dump_json(output, report)
    print(json.dumps(report["summary"], indent=2))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/raw/reconstruction")
    p.add_argument("--output", default="reports/data_audit.json")
    a = p.parse_args()
    audit(a.root, a.output)


if __name__ == "__main__":
    main()
