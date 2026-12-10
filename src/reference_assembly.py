"""Semantic assignments for assembling closed geometry from a reference."""

import re

import numpy as np

from src.reference_detail import facet_points, network_segments, relief_mesh, top_height
from src.reference_reconstruction import mask_components
from src.reference_scene import scene_masks

SHAPES = ("box", "ridge", "ellipsoid", "taper", "disc", "rod", "hull", "network", "facets", "relief")
JOINS = ("free", "above", "below", "embed", "side", "bridge")
TAPER_PROFILE = ((0., .35), (.50, .73), (1., 1.))


def candidates(evidence, graph):
    # Keep original masks inclusive. The extra components are suggestions for unlabelled
    # geometry, not mandatory parts of the scene.
    masks = {}
    labels = {}
    for row in graph["instances"]:
        key = row["id"]
        mask = evidence.masks[key] & evidence.valid
        if row["valid_fraction"] >= .45 and mask.sum() >= 48:
            masks[key] = mask
            labels[key] = row["label"]
    partition, names = scene_masks(evidence, graph)
    for key, mask in partition.items():
        if key.startswith("component_") or (key.startswith("residual_") and mask.sum() >= 500):
            masks[key] = mask
            labels[key] = names[key]
    # The depth model may isolate a full object where a mask reaches only one of its parts.
    for index, group in enumerate(sorted(mask_components(evidence.valid, 90), key=len, reverse=True)[1:9], 1):
        mask = np.zeros_like(evidence.valid)
        mask.ravel()[group] = True
        if any((mask & known).sum() / len(group) > .9 for known in masks.values()):
            continue
        key = f"foreground_{index:03d}"
        masks[key] = mask
        labels[key] = "isolated depth component"
    return masks, labels


def inventory(evidence, masks, names):
    rows = []
    for key, mask in masks.items():
        y, x = np.where(mask)
        points = evidence.points[mask]
        rows.append([key, names[key], [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
                     int(mask.sum()), np.median(evidence.rgb[mask], axis=0).astype(int).tolist(),
                     np.round(np.percentile(points, [5, 95], axis=0).T, 2).tolist()])
    return rows


def validate_plan(plan, masks):
    if not isinstance(plan, dict) or set(plan) != {"up", "parts"} or not isinstance(plan["parts"], list):
        raise ValueError("The assembly model must provide up evidence and a parts list")
    if not isinstance(plan["up"], str) or (plan["up"] and plan["up"] not in masks):
        raise ValueError("Up must name an available plane mask or be empty")
    if not 1 <= len(plan["parts"]) <= 40:
        raise ValueError("Invalid assembly part count")
    seen = {}
    roots = set()
    for row in plan["parts"]:
        if not isinstance(row, dict) or set(row) != {"id", "group", "shape", "masks", "join", "target", "end"}:
            raise ValueError("Invalid assembly part fields")
        key, group = row["id"], row["group"]
        if (not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", key) or key in seen
                or not isinstance(group, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", group)):
            raise ValueError("Parts need unique IDs and named groups")
        if (row["shape"] not in SHAPES or row["join"] not in JOINS or not isinstance(row["masks"], list)
                or len(row["masks"]) > 8 or any(not isinstance(item, str) or item not in masks for item in row["masks"])):
            raise ValueError(f"Invalid geometry evidence for {key}")
        if row["shape"] in {"network", "facets", "relief"} and not row["masks"]:
            raise ValueError(f"Detailed part {key} needs a visible mask")
        join = row["join"]
        if (not isinstance(row["target"], str) or not isinstance(row["end"], str)
                or (join == "free" and (row["target"] or not row["masks"]))
                or (join != "free" and (not row["target"] or row["target"] == key))
                or (join == "bridge" and (row["shape"] != "rod" or not row["end"]
                                           or row["end"] in {key, row["target"]}))
                or (join != "bridge" and row["end"])):
            raise ValueError(f"Invalid attachment for {key}")
        if join == "free":
            if group in roots:
                raise ValueError(f"Group {group} has more than one free root")
            roots.add(group)
        seen[key] = row
    ordered, placed = [], {""}
    pending = dict(seen)
    while pending:
        ready = [key for key, row in pending.items() if {row["target"], row["end"]} <= placed]
        if not ready:
            raise ValueError("Assembly dependencies are cyclic or refer to a missing part")
        for key in ready:
            ordered.append(pending.pop(key))
            placed.add(key)
    return {**plan, "parts": ordered}


def assembly_frame(evidence, normals, plane):
    """Estimate a common upright frame; align the horizontal axes to observed faces."""
    up = np.array([0., -1., 0.])
    if plane.any():
        points = evidence.points[plane].astype(float)
        centered = points - np.median(points, axis=0)
        for _ in range(3):
            _, axes = np.linalg.eigh(centered.T @ centered)
            up = axes[:, 0]
            residual = abs(centered @ up)
            centered = centered[residual <= np.percentile(residual, 85)]
        if up[1] > 0:
            up = -up
    right = np.array([1., 0., 0.])
    right -= (right @ up) * up
    if np.linalg.norm(right) < .1:
        right = np.cross(up, [0., 0., 1.])
    right /= np.linalg.norm(right)
    forward = np.cross(up, right)
    n = normals[evidence.valid]
    selected = n[np.isfinite(n).all(axis=1) & (abs(n @ up) < .22)]
    angles = np.arctan2(selected @ forward, selected @ right)
    if len(angles):
        moment = np.exp(4j * angles).mean()
        angle = np.angle(moment) / 4 if abs(moment) > .22 else 0.
        right = np.cos(angle) * right + np.sin(angle) * forward
    return np.column_stack((right, np.cross(up, right), up))


def resolve_bounds(plan, samples, cropped=()):
    """Fit bounds to evidence, then solve the declared interfaces in attachment order."""
    parts = plan["parts"]
    by_id = {row["id"]: row for row in parts}
    bounds = {}
    for row in parts:
        points = samples[row["id"]]
        if len(points):
            lo, hi = np.percentile(points, [.8, 99.2], axis=0)
            padding = np.maximum(.004 - (hi - lo), 0) / 2
            bounds[row["id"]] = np.array([lo - padding, hi + padding])
    observed = {key: value.copy() for key, value in bounds.items()}
    # Infer agreeing footprints before placement. The roof and terrain cover are
    # independent evidence of the cross section of the volumes beneath them.
    for row in parts:
        key, target = row["id"], row["target"]
        if key not in bounds or target not in bounds or row["join"] != "above":
            continue
        parent = by_id[target]
        if row["group"] != parent["group"]:
            continue
        child = bounds[key]
        center = child[:, :2].mean(axis=0)
        if row["shape"] == "ridge" and parent["shape"] == "box":
            span = (child[1, :2] - child[0, :2]) * .86
            bounds[target][:, :2] = center + np.array([-1, 1])[:, None] * span / 2
            wall = bounds[target]
            wall[1, 2] = float(np.clip(child[0, 2], wall[0, 2] + .025, wall[1, 2]))
        elif row["shape"] == "disc" and parent["shape"] == "taper":
            bounds[target][:, :2] = child[:, :2]
            thickness = min(child[1, 2] - child[0, 2], .085 * min(child[1, :2] - child[0, :2]))
            child[0, 2] = child[1, 2] - thickness
            bounds[target][1, 2] = child[0, 2] + .001
    for key in cropped:
        if key in bounds and by_id[key]["shape"] == "taper":
            lo, hi = bounds[key]
            # A clipped taper still needs a hidden lower cap. Use the observed footprint
            # to limit the extrapolation rather than ending it at the image edge.
            lo[2] = min(lo[2], hi[2] - .43 * min(hi[:2] - lo[:2]))
    rods, interfaces = {}, []
    for row in parts:
        key, target, join = row["id"], row["target"], row["join"]
        if join == "free":
            continue
        support = bounds[target]
        size = support[1] - support[0]
        mid = support.mean(axis=0)
        if key not in bounds:
            # Give an inferred member a provisional envelope from its known neighbor.
            bounds[key] = np.array([mid - size * [.12, .12, .30], mid + size * [.12, .12, .30]])
            if row["shape"] == "rod" and join == "above":
                children = [bounds[child["id"]] for child in parts if child["target"] == key
                            and child["join"] == "above" and child["id"] in bounds]
                if children:
                    tip = children[0]
                    profile = (tip[1, :2] - tip[0, :2]) * .11
                    bounds[key][:, :2] = tip[:, :2].mean(axis=0) + np.array([-1., 1.])[:, None] * profile
                    bounds[key][:, 2] = [support[1, 2], max(support[1, 2] + .025, tip[0, 2])]
        child = bounds[key]
        inferred_relation = False
        interface_axis = None
        # A tall observed member crossing a ridge's elevation may attach to the
        # structure beneath it. Preserve the observed vertical extent in that case.
        under = by_id[target]["target"]
        evidence_support = observed.get(target, support)
        if by_id[target]["shape"] == "network" and join in {"above", "embed", "side"}:
            # Foliage or another detail can meet a branch anywhere along a network.
            child += support.mean(axis=0) - evidence_support.mean(axis=0)
            interfaces.append({"a": key, "b": target, "kind": "branch_contact"})
            continue
        if (join == "above" and len(samples[key]) and row["shape"] in {"box", "rod"}
                and by_id[target]["shape"] == "ridge" and under in bounds
                and child[0, 2] < evidence_support[0, 2] - .12 and child[1, 2] >= evidence_support[0, 2]
                and by_id[under]["group"] == row["group"]):
            target, join, inferred_relation = under, "side", True
            support = bounds[target]
            size, mid = support[1] - support[0], support.mean(axis=0)
        if (join == "above" and row["shape"] == "hull" and by_id[target]["shape"] == "disc"
                and under in bounds and by_id[under]["shape"] == "taper"
                and child[1, 2] < support[1, 2] - .035):
            target, join, inferred_relation = under, "side", True
            support = bounds[target]
            size, mid = support[1] - support[0], support.mean(axis=0)
        if join == "bridge":
            end = bounds[row["end"]]
            upper = end.mean(axis=0)
            start = np.r_[np.clip(upper[:2], support[0, :2] + .08 * size[:2],
                                  support[1, :2] - .08 * size[:2]), support[1, 2] - .002]
            upper[2] = end[0, 2] + .17 * (end[1, 2] - end[0, 2])
            if np.linalg.norm(upper - start) < .008:
                raise ValueError(f"Bridge {key} has coincident supports")
            visible = len(samples[key])
            radius = (.25 * min(child[1, :2] - child[0, :2]) if visible
                      else .085 * min(end[1, :2] - end[0, :2]))
            radius = float(np.clip(radius, .006, .13 * np.linalg.norm(upper - start)))
            rods[key] = (start, upper, radius)
            bounds[key] = np.array([np.minimum(start, upper) - radius, np.maximum(start, upper) + radius])
            interfaces.extend([{"a": key, "b": target, "kind": "bridge_lower"},
                               {"a": key, "b": row["end"], "kind": "bridge_upper"}])
            continue
        if join in {"above", "below"}:
            if join == "below" and row["shape"] == "taper" and by_id[target]["shape"] == "disc":
                child[:, :2] = support[:, :2]
                if not len(samples[key]) or key in cropped:
                    child[0, 2] = min(child[0, 2], child[1, 2] - .43 * min(size[:2]))
            if (join == "above" and by_id[target]["shape"] == "rod" and row["shape"] == "ellipsoid"
                    and target not in rods):
                start = np.r_[mid[:2], support[0, 2]]
                head = np.r_[child.mean(axis=0)[:2], support[1, 2] + .009]
                if np.linalg.norm(head - start) >= .008:
                    rods[target] = (start, head, .5 * min(size[:2]))
            offset = child.mean(axis=0)[:2] - mid[:2]
            radial = offset / (size[:2] / 2)
            if by_id[target]["shape"] in {"disc", "taper", "ellipsoid"} and np.linalg.norm(radial) > .78:
                desired = mid[:2] + offset * (.78 / np.linalg.norm(radial))
                child[:, :2] += desired - child.mean(axis=0)[:2]
            elif not (join == "above" and target in rods) and (
                (child[0, :2] >= support[1, :2]).any() or (child[1, :2] <= support[0, :2]).any()
            ):
                child[:, :2] += np.clip(child.mean(axis=0)[:2], support[0, :2] + .1 * size[:2],
                                        support[1, :2] - .1 * size[:2]) - child.mean(axis=0)[:2]
            if join == "above":
                child[:, 2] += support[1, 2] - child[0, 2] - .001
            else:
                child[:, 2] += support[0, 2] - child[1, 2] + .001
        elif join == "embed" and by_id[target]["shape"] == "ridge":
            interface_axis = 2
            horizontal = int(np.argmin(size[:2]))
            center = child.mean(axis=0)
            for dim in (0, 1):
                length = min(child[1, dim] - child[0, dim], size[dim] * .46)
                ctr = np.clip(center[dim], support[0, dim] + length / 2, support[1, dim] - length / 2)
                child[:, dim] = (ctr - length / 2, ctr + length / 2)
            cross = abs(child.mean(axis=0)[horizontal] - mid[horizontal]) / (size[horizontal] / 2)
            roof_z = support[1, 2] - cross * size[2]
            child[:, 2] += roof_z - child.mean(axis=0)[2]
        elif join == "side" and by_id[target]["shape"] == "taper":
            ctr = child.mean(axis=0)
            height = float(np.clip((ctr[2] - support[0, 2]) / size[2], .10, .90))
            profile = np.asarray(TAPER_PROFILE)
            radius = np.interp(height, profile[:, 0], profile[:, 1]) * size[:2] / 2
            delta = ctr[:2] - mid[:2]
            normalized = np.linalg.norm(delta / radius)
            if normalized < .1:
                delta = np.r_[radius[0], 0.]
                normalized = 1.
            wall = mid[:2] + delta / normalized
            child += np.r_[wall - ctr[:2], support[0, 2] + height * size[2] - ctr[2]]
        else:
            # Use the nearest lateral support face and clamp the footprint to it.
            center = child.mean(axis=0)
            axis = int(np.argmax(abs((center[:2] - mid[:2]) / size[:2])))
            interface_axis = axis
            sign = 1 if center[axis] >= mid[axis] else -1
            face = support[1 if sign > 0 else 0, axis]
            depth = max(.005, min(child[1, axis] - child[0, axis], .10 * min(size)))
            child[:, axis] = sorted([face - sign * depth * .35, face + sign * depth * .65])
            for other in (i for i in range(3) if i != axis):
                if inferred_relation and other == 2:
                    continue
                span = min(child[1, other] - child[0, other], .94 * size[other])
                ctr = np.clip(center[other], support[0, other] + span / 2, support[1, other] - span / 2)
                child[:, other] = (ctr - span / 2, ctr + span / 2)
        interfaces.append({"a": key, "b": target, "kind": join,
                           **({"interface_axis": interface_axis} if interface_axis is not None else {}),
                           **({"resolved_from": row["join"], "original_target": row["target"]} if inferred_relation else {})})
    return bounds, rods, interfaces


def add_unclaimed_standalones(plan, masks):
    """Preserve isolated model foreground components the semantic plan omitted."""
    covered = np.logical_or.reduce([masks[key] for row in plan["parts"] for key in row["masks"]])
    added = []
    ids = {row["id"] for row in plan["parts"]}
    for key, mask in masks.items():
        if not key.startswith(("component_", "foreground_")) or (mask & covered).sum() > .17 * mask.sum():
            continue
        name = "detached_" + key
        if name in ids or len(plan["parts"]) + len(added) >= 40:
            continue
        added.append({"id": name, "group": name, "shape": "ellipsoid", "masks": [key],
                      "join": "free", "target": "", "end": ""})
        covered |= mask
    return {**plan, "parts": [*plan["parts"], *added]}, [row["id"] for row in added]


def separate_compact_members(plan, masks):
    """A compact leaf with far-apart detections should be several editable volumes."""
    referenced = {value for row in plan["parts"] for value in (row["target"], row["end"])}
    ids = {row["id"] for row in plan["parts"]}
    shapes = {row["id"]: row["shape"] for row in plan["parts"]}
    parts = []
    for row in plan["parts"]:
        keys = row["masks"]
        can_split = row["shape"] == "hull" or (row["shape"] == "facets" and shapes.get(row["target"]) == "network")
        if (not can_split or row["id"] in referenced or len(keys) < 2
                or row["join"] == "free" or len(ids) + len(keys) - 1 > 40):
            parts.append(row)
            continue
        overlap = .65 if row["shape"] == "facets" else .2
        if any((masks[k] & masks[j]).sum() >= overlap * min(masks[k].sum(), masks[j].sum())
               for i, k in enumerate(keys) for j in keys[i + 1:]):
            parts.append(row)
            continue
        parts.append({**row, "masks": [keys[0]]})
        for i, key in enumerate(keys[1:], 2):
            name = f"{row['id'][:24]}_{i:02d}"
            while name in ids:
                name += "_"
            ids.add(name)
            parts.append({**row, "id": name, "masks": [key]})
    return {**plan, "parts": parts}


def build_spec(evidence, graph, normals, plan):
    masks, _ = candidates(evidence, graph)
    plan = validate_plan(plan, masks)
    plan = separate_compact_members(plan, masks)
    plan, recovered = add_unclaimed_standalones(plan, masks)
    plane = masks[plan["up"]] if plan["up"] else np.zeros_like(evidence.valid)
    axes = assembly_frame(evidence, normals, plane)
    points = np.zeros_like(evidence.points, dtype=float)
    points[evidence.valid] = evidence.points[evidence.valid] @ axes
    used = np.logical_or.reduce([masks[key] for row in plan["parts"] for key in row["masks"]])
    lo, hi = np.percentile(points[used], [.4, 99.6], axis=0)
    center = (lo + hi) / 2
    scale = (hi - lo).max() / 2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Measured assembly has no valid scale")
    world = (points - center) / scale
    samples, colors, cropped, part_masks = {}, {}, [], {}
    for row in plan["parts"]:
        key = row["id"]
        mask = (np.logical_or.reduce([masks[k] for k in row["masks"]]) if row["masks"]
                else np.zeros_like(evidence.valid))
        samples[key] = world[mask]
        part_masks[key] = mask
        if mask[-2:].any():
            cropped.append(key)
        if row["masks"]:
            colors[key] = np.median(evidence.rgb[mask], axis=0).astype(int).tolist()
    bounds, rods, interfaces = resolve_bounds(plan, samples, cropped)
    details, inferred_links = detail_geometry(plan, evidence, part_masks, world, samples, bounds, interfaces, scale)
    h, w = evidence.valid.shape
    camera = {"origin": (-center / scale).tolist(), "rotation_cv": axes.T.tolist(),
              "intrinsics": evidence.intrinsics.tolist(), "width": w, "height": h}
    background = evidence.rgb[~evidence.valid]
    if len(background):
        camera["background_rgb"] = np.median(background, axis=0).astype(int).tolist()
    objects = []
    for row in plan["parts"]:
        key = row["id"]
        shape = row["shape"]
        # Only small parts explicitly planned as hulls use the convex fitter.
        low, high = bounds[key]
        color = colors.get(key)
        if color is None and key in rods:
            start, end, radius = rods[key]
            direction = end - start
            relative = world - start
            t = (relative @ direction) / (direction @ direction)
            line_gap = np.linalg.norm(relative - t[..., None] * direction, axis=-1)
            nearby = evidence.valid & (t >= .12) & (t <= .84) & (line_gap <= 2 * radius)
            if nearby.sum() >= 12:
                color = np.median(evidence.rgb[nearby], axis=0).astype(int).tolist()
        if color is None:
            color = colors.get(row["end"], colors.get(row["target"], [134, 132, 129]))
        part = {"id": key, "kind": "assembled_part", "shape": shape, "group": row["group"],
                "bounds": [low.tolist(), high.tolist()], "rgb": color, "evidence_masks": row["masks"]}
        part.update(details.get(key, {}))
        if shape == "taper":
            part["profile"] = TAPER_PROFILE
        if key in rods:
            start, end, radius = rods[key]
            part["rod"] = {"start": start.tolist(), "end": end.tolist(), "radius": radius}
        if shape == "hull":
            sample = samples[key]
            if len(sample):
                observed_low, observed_high = np.percentile(sample, [.8, 99.2], axis=0)
                relative = (sample[::max(1, len(sample) // 1500)] - observed_low) / np.maximum(
                    observed_high - observed_low, 1e-8)
                sample = low + np.clip(relative, 0, 1) * (high - low)
            part["points"] = sample.tolist()
        objects.append(part)
    return {"schema_version": 1, "semantic_assembly": True, "evidence": evidence.provenance,
            "fit": {"scale_cv": float(scale), "axes_cv": axes.tolist(), "center_cv": (axes @ center).tolist()},
            "camera": camera, "requested_ids": list(bounds), "objects": objects, "interfaces": interfaces,
            "skipped": {}, "assembly_plan": plan, "recovered_standalones": recovered,
            "inferred_detail_links": inferred_links}


def detail_geometry(plan, evidence, masks, world, samples, bounds, interfaces, scale):
    details = {}
    links = []
    parts = {row["id"]: row for row in plan["parts"]}
    for key, row in parts.items():
        if row["shape"] == "relief":
            vertices, faces = relief_mesh(samples[key], *bounds[key])
            details[key] = {"detail_vertices": vertices, "detail_faces": faces}
    for key, row in parts.items():
        target = row["target"]
        if row["join"] == "above" and target in details and parts[target]["shape"] == "relief":
            terrain = details[target]
            point = bounds[key].mean(axis=0)
            if row["shape"] == "network":
                lo = np.percentile(samples[key][:, 2], 8)
                lower = samples[key][samples[key][:, 2] <= lo]
                source = np.median(lower, axis=0)
                point[:2] = source[:2]
            height = top_height(terrain["detail_vertices"], terrain["detail_faces"], point[:2])
            if height is not None:
                distance = height - bounds[key][0, 2]
                major = [key]
                for other in parts.values():
                    if other["target"] in major:
                        major.append(other["id"])
                for child in major:
                    bounds[child][:, 2] += distance - .004
        if row["shape"] == "network":
            segments = network_segments(evidence, masks[key], world, scale, bounds[key])
            if row["join"] == "above" and target in details and parts[target]["shape"] == "relief":
                terrain = details[target]
                endpoints = [(point, radius) for a, b, r0, r1 in segments for point, radius in ((a, r0), (b, r1))]
                limit = np.percentile([p[2] for p, _ in endpoints], 12)
                probes = []
                for node, radius in endpoints:
                    if node[2] <= limit:
                        floor = top_height(terrain["detail_vertices"], terrain["detail_faces"], node[:2])
                        if floor is not None:
                            probes.append((abs(node[2] - floor), node, radius, floor))
                if probes:
                    distance, node, radius, floor = min(probes)
                    if .002 < distance < .20:
                        segments.append([node, [node[0], node[1], floor - .003], radius, radius * .85])
                        links.append({"part": key, "support": target, "estimated_length": distance})
            details[key] = {"segments": segments}
        if row["shape"] == "facets":
            details[key] = {"detail_points": facet_points(samples[key], *bounds[key]).tolist()}
    for link in interfaces:
        if link["kind"] != "branch_contact":
            continue
        a, b = link["a"], link["b"]
        target = bounds[a].mean(axis=0)
        segments = details[b]["segments"]
        nodes = [(point, radius) for start, end, r0, r1 in segments for point, radius in ((start, r0), (end, r1))]
        nearest, radius = min(nodes, key=lambda node: np.linalg.norm(node[0] - target))
        gap = float(np.linalg.norm(nearest - target))
        if gap <= .001:
            continue
        span = max(bounds[a][1] - bounds[a][0])
        branch_extent = max(bounds[b][1] - bounds[b][0])
        if gap > max(.38, 1.3 * span, .62 * branch_extent):
            raise ValueError(f"{a} is too far from its planned branch network {b} (gap {gap:.3f})")
        tip = target + .14 * (np.asarray(nearest) - target)
        # Use the evidence-derived branch radius and taper the inferred continuation.
        segments.append([nearest, tip.tolist(), min(radius, .025), min(.008, radius * .7)])
        links.append({"part": a, "network": b, "estimated_length": gap})
    for detail in details.values():
        if "detail_vertices" in detail:
            detail["detail_vertices"] = detail["detail_vertices"].tolist()
    return details, links
